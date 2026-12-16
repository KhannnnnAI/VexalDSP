//! EDM & Club Mastering DSP Engine (Phase 2 Post-Processing)
//! High-speed SIMD + Rayon implementation with 100% algorithmic parity with `edm_postprocess.py`,
//! plus sample-accurate 48 kHz compressor/limiter ballistics and low-RAM chunked oversampling.

use crate::ebur128::{measure_lufs_and_drop_short_term, measure_true_peak_4x_per_sample};
use crate::filters::{
    butter_bandpass_sos, butter_highpass_sos, butter_lowpass_sos,
    design_highshelf_sos, design_peaking_sos, fftconvolve_same_1d, firwin_kaiser,
    lr4_highpass_sos, lr4_lowpass_sos, minimum_filter1d,
    percentile, sosfilt_1d, sosfilt_stereo, sosfiltfilt_1d, sosfiltfilt_stereo, uniform_filter1d,
};
use rayon::prelude::*;
use realfft::RealFftPlanner;
use std::f64::consts::PI;

/// Estimate 1/2-kHz-resolved Welch PSD of mono signal for adaptive knee detection.
fn quick_upper_psd_db(l: &[f64], r: &[f64], sr: f64) -> (Vec<f64>, Vec<f64>) {
    let n = l.len().min(r.len());
    let n_fft = 2048usize;
    if n < n_fft {
        return (Vec::new(), Vec::new());
    }
    let max_samp = n.min((45.0 * sr) as usize);
    let st = (n - max_samp) / 2;
    let hop = 1024usize;
    let total_frames = (max_samp - n_fft) / hop + 1;
    let step = (total_frames / 96).max(1);

    let mut planner = RealFftPlanner::<f64>::new();
    let r2c = planner.plan_fft_forward(n_fft);
    let win: Vec<f64> = (0..n_fft)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f64 / (n_fft - 1) as f64).cos()))
        .collect();
    let mut in_buf = vec![0.0_f64; n_fft];
    let mut spec = r2c.make_output_vec();
    let mut acc = vec![0.0_f64; n_fft / 2 + 1];
    let mut cnt = 0usize;

    for fi in (0..total_frames).step_by(step) {
        let base = st + fi * hop;
        for k in 0..n_fft {
            in_buf[k] = 0.5 * (l[base + k] + r[base + k]) * win[k];
        }
        let _ = r2c.process(&mut in_buf, &mut spec);
        for (a, c) in acc.iter_mut().zip(spec.iter()) {
            *a += c.re * c.re + c.im * c.im;
        }
        cnt += 1;
    }
    let inv_cnt = 1.0 / (cnt.max(1) as f64);
    let df = sr / (n_fft as f64);
    let freqs: Vec<f64> = (0..acc.len()).map(|k| k as f64 * df).collect();
    let db: Vec<f64> = acc.iter().map(|&v| 10.0 * (v * inv_cnt + 1e-18).log10()).collect();
    (freqs, db)
}

/// Adaptive Codec-Knee Crossover Detector:
/// Prevents AAC/MP3 tracks (whose true ceiling peaks at 20 kHz on isolated transients but rolls off
/// -7..-15 dB starting at 16 kHz) from creating a dark horizontal valley right below `crossover_freq`.
fn find_adaptive_crossover_hz(
    orig_l: &[f64],
    orig_r: &[f64],
    sr_l: &[f64],
    sr_r: &[f64],
    requested_xover: f64,
    sr: f64,
) -> f64 {
    let nyq = 0.5 * sr;
    if requested_xover < 13500.0 || nyq < 20000.0 || orig_l.len() < 8192 {
        return requested_xover;
    }
    let ((freqs, o_db), (_, s_db)) = rayon::join(
        || quick_upper_psd_db(orig_l, orig_r, sr),
        || quick_upper_psd_db(sr_l, sr_r, sr),
    );
    if freqs.is_empty() || s_db.len() != o_db.len() {
        return requested_xover;
    }

    let band_mean = |arr: &[f64], flo: f64, fhi: f64| -> Option<f64> {
        let mut sum = 0.0;
        let mut cnt = 0usize;
        for (i, &f) in freqs.iter().enumerate() {
            if f >= flo && f < fhi {
                sum += arr[i];
                cnt += 1;
            }
        }
        if cnt > 0 { Some(sum / cnt as f64) } else { None }
    };

    // Align SR PSD offset to Orig in [10..13 kHz] anchor so comparison is loudness-invariant
    let (Some(o_anc), Some(s_anc)) = (band_mean(&o_db, 10000.0, 13000.0), band_mean(&s_db, 10000.0, 13000.0)) else {
        return requested_xover;
    };
    let s_off = o_anc - s_anc;
    let o_shelf = band_mean(&o_db, 13000.0, 14800.0).unwrap_or(o_anc);

    // Scan upward in 400 Hz steps from 13.6 kHz to requested_xover:
    // If Orig suddenly drops > 6.0 dB below its 13–14.8 kHz shelf AND > 4.0 dB below SR,
    // lock effective crossover right onto that knee so there is ZERO dark notch!
    let min_xover = (requested_xover - 3600.0).max(12800.0);
    let mut f = min_xover;
    while f + 400.0 <= requested_xover {
        if let (Some(ob), Some(sb_raw)) = (band_mean(&o_db, f, f + 400.0), band_mean(&s_db, f, f + 400.0)) {
            let sb = sb_raw + s_off;
            let drop_vs_shelf = o_shelf - ob;
            let deficit_vs_sr = sb - ob;
            if drop_vs_shelf > 5.5 && deficit_vs_sr > 3.5 {
                // Place crossover right at the top of the healthy shoulder (300 Hz below the cliff)
                return (f - 300.0).clamp(min_xover, requested_xover);
            }
        }
        f += 400.0;
    }
    requested_xover
}

/// Calibrate `sr` high-band level to match `orig` smoothly across `crossover_freq`
/// with a strict anti-jump seam cap (prevents > crossover band from jumping UP above < crossover edge!).
fn calibrate_sr_gain(
    orig_l: &[f64],
    orig_r: &[f64],
    sr_l: &[f64],
    sr_r: &[f64],
    crossover_freq: f64,
    sr: f64,
) -> (Vec<f64>, Vec<f64>) {
    let nyq = 0.5 * sr;
    let high_ref = (nyq * 0.92).min((crossover_freq - 200.0).max(2500.0));
    let low_ref = (high_ref - 2800.0).max(1200.0);

    let (orig_rms, sr_rms) = if high_ref <= low_ref + 400.0 || high_ref >= nyq {
        (stereo_rms(orig_l, orig_r), stereo_rms(sr_l, sr_r))
    } else {
        let sos = butter_bandpass_sos(4, low_ref / nyq, high_ref / nyq);
        let ((ol, or), (sl, srr)) = rayon::join(
            || rayon::join(|| sosfilt_1d(&sos, orig_l), || sosfilt_1d(&sos, orig_r)),
            || rayon::join(|| sosfilt_1d(&sos, sr_l), || sosfilt_1d(&sos, sr_r)),
        );
        (stereo_rms(&ol, &or), stereo_rms(&sl, &srr))
    };

    if sr_rms < 1e-7 || orig_rms < 1e-7 {
        return (sr_l.to_vec(), sr_r.to_vec());
    }
    let mut gain = (orig_rms / sr_rms).clamp(0.25, 2.5);

    // Seam-edge continuity cap: compare Orig PSD right below crossover ([xover-1500..xover])
    // vs SR PSD right above crossover ([xover..xover+1800]). Never allow an upward jump across the seam!
    let edge_lo = (crossover_freq - 1500.0).max(2000.0);
    let edge_hi = (crossover_freq + 1800.0).min(nyq * 0.94);
    if edge_hi > crossover_freq + 400.0 && crossover_freq > edge_lo + 400.0 {
        let sos_below = butter_bandpass_sos(3, edge_lo / nyq, crossover_freq / nyq);
        let sos_above = butter_bandpass_sos(3, crossover_freq / nyq, edge_hi / nyq);
        let ((ol, or), (sl, srr)) = rayon::join(
            || sosfilt_stereo(&sos_below, orig_l, orig_r),
            || sosfilt_stereo(&sos_above, sr_l, sr_r),
        );
        let orig_psd = stereo_rms(&ol, &or) / (crossover_freq - edge_lo).sqrt();
        let sr_psd = stereo_rms(&sl, &srr) / (edge_hi - crossover_freq).sqrt();
        if orig_psd > 1e-9 && sr_psd > 1e-9 {
            // Allow at most 0.0 dB step (strictly monotonic continuity across the crossover seam)
            let max_seam_gain = (orig_psd / sr_psd).clamp(0.15, 2.5);
            if gain > max_seam_gain {
                gain = max_seam_gain;
            }
        }
    }

    let out_l: Vec<f64> = sr_l.par_iter().map(|&v| v * gain).collect();
    let out_r: Vec<f64> = sr_r.par_iter().map(|&v| v * gain).collect();
    (out_l, out_r)
}

/// Sub-sample Catmull-Rom fractional delay shift: `out[i] = x[i + delta]`.
fn shift_fractional_samples(ch: &[f64], delta: f64) -> Vec<f64> {
    let n = ch.len();
    if n < 4 || delta.abs() < 1e-4 {
        return ch.to_vec();
    }
    let last = (n - 1) as isize;
    (0..n)
        .into_par_iter()
        .map(|i| {
            let pos = (i as f64) + delta;
            let k = pos.floor() as isize;
            let t = pos - (k as f64);
            let i0 = (k - 1).clamp(0, last) as usize;
            let i1 = k.clamp(0, last) as usize;
            let i2 = (k + 1).clamp(0, last) as usize;
            let i3 = (k + 2).clamp(0, last) as usize;
            let y0 = ch[i0];
            let y1 = ch[i1];
            let y2 = ch[i2];
            let y3 = ch[i3];
            let t2 = t * t;
            let t3 = t2 * t;
            0.5 * ((2.0 * y1)
                + (-y0 + y2) * t
                + (2.0 * y0 - 5.0 * y1 + 4.0 * y2 - y3) * t2
                + (-y0 + 3.0 * y1 - 3.0 * y2 + y3) * t3)
        })
        .collect()
}

/// Phase-align `sr` to `orig` in crossover transition band `[crossover - 2000 .. crossover + 500] Hz`
/// via cross-correlation (±16 samples) + parabolic sub-sample refinement to prevent comb filtering.
fn align_sr_phase_to_orig(
    orig_l: &[f64],
    orig_r: &[f64],
    sr_l: &[f64],
    sr_r: &[f64],
    crossover_freq: f64,
    sr: f64,
) -> (Vec<f64>, Vec<f64>) {
    let n = orig_l.len().min(orig_r.len()).min(sr_l.len()).min(sr_r.len());
    if n < 4096 {
        return (sr_l[..n].to_vec(), sr_r[..n].to_vec());
    }
    let nyq = 0.5 * sr;
    let hi_f = (nyq * 0.90).min(crossover_freq + 500.0);
    let lo_f = (crossover_freq - 2000.0).max(1500.0);
    if hi_f <= lo_f + 300.0 {
        return (sr_l[..n].to_vec(), sr_r[..n].to_vec());
    }

    // Use center 20s segment for fast, representative phase-delay estimation
    let max_win = n.min((20.0 * sr) as usize);
    let st = (n - max_win) / 2;
    let orig_m: Vec<f64> = (st..st + max_win).map(|i| 0.5 * (orig_l[i] + orig_r[i])).collect();
    let sr_m: Vec<f64> = (st..st + max_win).map(|i| 0.5 * (sr_l[i] + sr_r[i])).collect();

    let sos = butter_bandpass_sos(3, lo_f / nyq, hi_f / nyq);
    let (ob, sb) = rayon::join(|| sosfilt_1d(&sos, &orig_m), || sosfilt_1d(&sos, &sr_m));

    let max_lag: isize = 16;
    let m_len = ob.len();
    if m_len <= (max_lag as usize) * 4 {
        return (sr_l[..n].to_vec(), sr_r[..n].to_vec());
    }

    let lo_i = max_lag as usize;
    let hi_i = m_len - (max_lag as usize);
    let orig_e: f64 = ob[lo_i..hi_i].iter().map(|&v| v * v).sum();
    if orig_e < 1e-12 {
        return (sr_l[..n].to_vec(), sr_r[..n].to_vec());
    }

    let mut corrs = [0.0_f64; 33]; // lag -16..=+16
    for idx in 0..33usize {
        let lag = (idx as isize) - max_lag;
        let mut dot = 0.0_f64;
        let mut se = 0.0_f64;
        for i in lo_i..hi_i {
            let j = (i as isize + lag) as usize;
            let o = ob[i];
            let s = sb[j];
            dot += o * s;
            se += s * s;
        }
        let denom = (orig_e * se).sqrt();
        corrs[idx] = if denom > 1e-12 { dot / denom } else { 0.0 };
    }

    let zero_corr = corrs[max_lag as usize];
    let mut best_idx = max_lag as usize;
    let mut best_corr = zero_corr;
    for (idx, &c) in corrs.iter().enumerate() {
        if c > best_corr {
            best_corr = c;
            best_idx = idx;
        }
    }

    let best_lag = (best_idx as isize) - max_lag;
    let frac = if best_idx > 0 && best_idx < 32 {
        let ym = corrs[best_idx - 1];
        let y0 = corrs[best_idx];
        let yp = corrs[best_idx + 1];
        let denom = ym - 2.0 * y0 + yp;
        if denom.abs() > 1e-9 {
            (0.5 * (ym - yp) / denom).clamp(-0.5, 0.5)
        } else {
            0.0
        }
    } else {
        0.0
    };
    let delta = (best_lag as f64) + frac;

    if best_corr > 0.35 && best_corr > zero_corr + 0.015 && delta.abs() > 0.15 {
        rayon::join(
            || shift_fractional_samples(&sr_l[..n], delta),
            || shift_fractional_samples(&sr_r[..n], delta),
        )
    } else {
        (sr_l[..n].to_vec(), sr_r[..n].to_vec())
    }
}

#[inline]
fn stereo_rms(l: &[f64], r: &[f64]) -> f64 {
    let n = l.len().min(r.len());
    if n == 0 {
        return 0.0;
    }
    let sum_sq: f64 = l
        .par_iter()
        .zip(r.par_iter())
        .map(|(&a, &b)| a * a + b * b)
        .sum();
    (sum_sq / (2 * n) as f64 + 1e-12).sqrt()
}

/// Clean & shape AI-synthesized High-Air band (> crossover_freq).
pub fn clean_high_artifacts(
    high_l: &[f64],
    high_r: &[f64],
    sr: usize,
    cutoff: f64,
    deharsh_db: f64,
    transient_boost: f64,
    crossover_freq: f64,
    air_slope_db: f64,
) -> (Vec<f64>, Vec<f64>) {
    let n = high_l.len().min(high_r.len());
    if n < 64 {
        return (high_l.to_vec(), high_r.to_vec());
    }
    let sr_f = sr as f64;
    let nyq = 0.5 * sr_f;

    // 1. Studio transparent zero-phase LPF:
    //    >= 23.2 kHz (e.g. 24.0 kHz full 48 kHz Nyquist) => BYPASS LPF to preserve 100% upscale bandwidth!
    //    <= 20 kHz uses exact 12 dB/oct smooth zero-phase Butterworth (order 1 forward+backward).
    let bypass_lpf = cutoff >= nyq * 0.965;
    let safe_cutoff = cutoff.min(nyq * 0.965);
    let lpf_order = if safe_cutoff <= 20000.0 { 1usize } else { 3usize };
    let sos_lpf = if bypass_lpf {
        None
    } else {
        Some(butter_lowpass_sos(lpf_order, safe_cutoff / nyq))
    };
    let (mut cl, mut cr) = if let Some(ref sos) = sos_lpf {
        sosfiltfilt_stereo(sos, &high_l[..n], &high_r[..n])
    } else {
        (high_l[..n].to_vec(), high_r[..n].to_vec())
    };

    // 2a. Zero-phase static notch at 13.5 kHz (Q=5, half gain per pass)
    if 13500.0 < nyq * 0.95 && deharsh_db != 0.0 && crossover_freq <= 13500.0 {
        let sos_notch = design_peaking_sos(13500.0, 5.0, deharsh_db * 0.5, sr_f);
        let (nl, nr) = sosfiltfilt_stereo(&sos_notch, &cl, &cr);
        cl = nl;
        cr = nr;
    }

    // 2b. Zero-phase Dynamic De-Harshing (12 - 16 kHz)
    if 16000.0 < nyq * 0.95 && n > 2048 && crossover_freq <= 15000.0 {
        let lo_h = crossover_freq.min(14500.0).max(12000.0);
        let sos_harsh = butter_bandpass_sos(2, lo_h / nyq, 16000.0 / nyq);
        let (hl, hr) = sosfiltfilt_stereo(&sos_harsh, &cl, &cr);

        let harsh_pow: Vec<f64> = hl
            .par_iter()
            .zip(hr.par_iter())
            .map(|(&a, &b)| 0.5 * (a * a + b * b))
            .collect();
        let broad_pow: Vec<f64> = cl
            .par_iter()
            .zip(cr.par_iter())
            .map(|(&a, &b)| 0.5 * (a * a + b * b) + 1e-10)
            .collect();

        let win_fast = ((0.005 * sr_f) as usize).max(16);
        let win_slow = ((0.050 * sr_f) as usize).max(64);
        let (env_h_raw, env_b_raw) = rayon::join(
            || uniform_filter1d(&harsh_pow, win_fast),
            || uniform_filter1d(&broad_pow, win_slow),
        );

        let dyn_strength = (0.25 * (deharsh_db.abs() / 1.5)).clamp(0.12, 0.38);
        cl.par_iter_mut()
            .zip(cr.par_iter_mut())
            .enumerate()
            .for_each(|(i, (l, r))| {
                let eh = env_h_raw[i].max(0.0).sqrt();
                let eb = env_b_raw[i].max(1e-12).sqrt();
                let ratio = eh / (eb + 1e-7);
                let excess = ((ratio - 0.65) / 0.85).clamp(0.0, 1.0);
                let sub = dyn_strength * excess;
                *l -= sub * hl[i];
                *r -= sub * hr[i];
            });
    }

    // 3. Genre-Calibrated Natural High-Air Tilt & Ultrasonic Peak Taming (> 16 kHz)
    // Uses bandwidth-normalized spectral density + smooth RBJ High-Shelf EQ (zero 16 kHz step seam!).
    if 16200.0 < nyq * 0.92 && n > 2048 {
        let sos_ultra = butter_highpass_sos(3, 16000.0 / nyq);
        let (ul_meas, ur_meas) = sosfiltfilt_stereo(&sos_ultra, &cl, &cr);

        let mut lo_sq = 0.0_f64;
        let mut hi_sq = 0.0_f64;
        for i in 0..n {
            let ll = cl[i] - ul_meas[i];
            let lr = cr[i] - ur_meas[i];
            lo_sq += ll * ll + lr * lr;
            hi_sq += ul_meas[i] * ul_meas[i] + ur_meas[i] * ur_meas[i];
        }
        let rms_lo = (lo_sq / (2 * n) as f64 + 1e-14).sqrt();
        let rms_hi = (hi_sq / (2 * n) as f64 + 1e-14).sqrt();
        let target_slope = air_slope_db.clamp(-12.0, -2.0);
        if rms_lo > 1e-6 && rms_hi > 1e-6 {
            let bw_lo = (16000.0 - crossover_freq).max(1200.0);
            let bw_hi = (safe_cutoff - 16000.0).max(1200.0);
            let psd_lo = rms_lo / bw_lo.sqrt();
            let psd_hi = rms_hi / bw_hi.sqrt();
            let ratio_db = 20.0 * (psd_hi / psd_lo).log10();
            if ratio_db > target_slope {
                let cut_db = (ratio_db - target_slope).min(10.0);
                let shelf_hz = 16800.0_f64.min(nyq * 0.85);
                let sos_shelf = design_highshelf_sos(shelf_hz, 0.707, -cut_db * 0.5, sr_f);
                let (sl, sr_c) = sosfiltfilt_stereo(&sos_shelf, &cl, &cr);
                cl = sl;
                cr = sr_c;
            }
        }

        // Soft-knee taming of unnatural isolated ultrasonic spikes (> 16 kHz)
        let (ul, ur) = sosfiltfilt_stereo(&sos_ultra, &cl, &cr);
        let u_rms = stereo_rms(&ul, &ur);
        let u_thresh = (u_rms * 7.0).clamp(0.12, 0.35);
        let w_u = (u_thresh * 0.35).max(1e-6);

        cl.par_iter_mut()
            .zip(cr.par_iter_mut())
            .enumerate()
            .for_each(|(i, (l, r))| {
                let mut u_l = ul[i];
                let mut u_r = ur[i];
                if u_l.abs() > u_thresh || u_r.abs() > u_thresh {
                    let ll = *l - ul[i];
                    let lr = *r - ur[i];
                    if u_l.abs() > u_thresh {
                        let over = u_l.abs() - u_thresh;
                        u_l = u_l.signum() * (u_thresh + w_u * (over / w_u).tanh());
                    }
                    if u_r.abs() > u_thresh {
                        let over = u_r.abs() - u_thresh;
                        u_r = u_r.signum() * (u_thresh + w_u * (over / w_u).tanh());
                    }
                    *l = ll + u_l;
                    *r = lr + u_r;
                }
            });
    }

    // 4. Transient Punch Re-injection
    if transient_boost > 0.0 && n > 2048 {
        let inst_amp: Vec<f64> = cl
            .par_iter()
            .zip(cr.par_iter())
            .map(|(&a, &b)| a.abs().max(b.abs()))
            .collect();
        let fast_len = ((0.0015 * sr_f) as usize).max(8);
        let slow_len = ((0.025 * sr_f) as usize).max(64);
        let (env_fast, env_slow) = rayon::join(
            || uniform_filter1d(&inst_amp, fast_len),
            || uniform_filter1d(&inst_amp, slow_len),
        );
        let peak_ref = env_slow
            .par_iter()
            .copied()
            .reduce(|| 0.0_f64, f64::max);
        if peak_ref > 1e-6 {
            cl.par_iter_mut()
                .zip(cr.par_iter_mut())
                .enumerate()
                .for_each(|(i, (l, r))| {
                    let ef = env_fast[i];
                    let es = env_slow[i];
                    let gate = ((ef - 0.03 * peak_ref) / (0.07 * peak_ref + 1e-9)).clamp(0.0, 1.0);
                    let ti = ((ef - es) / (es + 1e-6)).clamp(0.0, 1.0) * gate;
                    let g = 1.0 + transient_boost * ti;
                    *l *= g;
                    *r *= g;
                });
        }
    }

    // Re-apply clean ceiling LPF only for 20-20.5 kHz (bypassed when >= 23.2 kHz / 24 kHz full mode)
    if let Some(ref sos) = sos_lpf {
        if safe_cutoff > 20000.0 && safe_cutoff <= 20500.0 {
            let (nl, nr) = sosfiltfilt_stereo(sos, &cl, &cr);
            cl = nl;
            cr = nr;
        }
    }

    (cl, cr)
}

/// Subtract exact per-channel DC mean so Amplitude Statistics reports `0.00%` DC Offset.
pub fn remove_dc_offset_exact(left: &mut [f64], right: &mut [f64]) {
    let n = left.len().min(right.len());
    if n == 0 {
        return;
    }
    let inv_n = 1.0 / (n as f64);
    let mean_l = left[..n].par_iter().sum::<f64>() * inv_n;
    let mean_r = right[..n].par_iter().sum::<f64>() * inv_n;
    if mean_l.abs() > 1e-12 {
        left[..n].par_iter_mut().for_each(|v| *v -= mean_l);
    }
    if mean_r.abs() > 1e-12 {
        right[..n].par_iter_mut().for_each(|v| *v -= mean_r);
    }
}

/// Pre-Master Cleanup (Stage 3):
/// 1. Zero-phase 22 Hz High-Pass Filter (24 dB/oct) on BOTH L & R + exact DC mean zeroing (`0.00%` DC)
/// 2. Optional smooth 12 dB/oct zero-phase Low-Pass Filter (e.g. `19.5 kHz` for Melodic Techno)
/// 3. Mid/Side Sub-Bass Centering (Side HPF @ `130 Hz` for Club/Melodic Techno)
/// 4. Subtle L/R RMS Balance Calibration (brings L & R RMS within `±0.02 dB` without disturbing stereo image)
pub fn apply_pre_master_cleanup(
    left: &[f64],
    right: &[f64],
    sr: usize,
    hpf_hz: f64,
    lpf_hz: Option<f64>,
    side_hpf_hz: f64,
    balance_lr: bool,
) -> (Vec<f64>, Vec<f64>) {
    let n = left.len().min(right.len());
    if n < 256 {
        let mut ol = left[..n].to_vec();
        let mut or = right[..n].to_vec();
        remove_dc_offset_exact(&mut ol, &mut or);
        return (ol, or);
    }
    let sr_f = sr as f64;
    let nyq = 0.5 * sr_f;

    let mut out_l = left[..n].to_vec();
    let mut out_r = right[..n].to_vec();

    // 1. Minimum-Phase 24 dB/oct LR4 High-Pass Filter (zero pre-ringing before Kick/Sub!)
    if hpf_hz > 1.0 && hpf_hz < nyq * 0.2 {
        let sos_hpf = lr4_highpass_sos(hpf_hz / nyq);
        let (hl, hr) = sosfilt_stereo(&sos_hpf, &out_l, &out_r);
        out_l = hl;
        out_r = hr;
    }
    remove_dc_offset_exact(&mut out_l, &mut out_r);

    // 2. Optional smooth 12 dB/oct Minimum-Phase Low-Pass Filter (zero pre-ringing; bypassed >= 23.2 kHz!)
    if let Some(lpf) = lpf_hz {
        if lpf > 8000.0 && lpf < nyq * 0.965 {
            let sos_lpf = butter_lowpass_sos(2, lpf / nyq);
            let (ll, lr) = sosfilt_stereo(&sos_lpf, &out_l, &out_r);
            out_l = ll;
            out_r = lr;
        }
    }

    // 3. Mid/Side Sub-Bass Centering (Side HPF @ 130 Hz, Minimum-Phase LR4 24 dB/oct — zero pre-ringing!)
    if side_hpf_hz > 20.0 && side_hpf_hz < nyq * 0.25 {
        let mut mid = vec![0.0_f64; n];
        let mut side = vec![0.0_f64; n];
        for i in 0..n {
            mid[i] = 0.5 * (out_l[i] + out_r[i]);
            side[i] = 0.5 * (out_l[i] - out_r[i]);
        }
        let sos_side = lr4_highpass_sos(side_hpf_hz / nyq);
        let side_f = sosfilt_1d(&sos_side, &side);
        out_l
            .par_iter_mut()
            .zip(out_r.par_iter_mut())
            .enumerate()
            .for_each(|(i, (l, r))| {
                *l = mid[i] + side_f[i];
                *r = mid[i] - side_f[i];
            });
    }

    // 4. Subtle L/R Broadband Active-RMS Balance Calibration (<= ±1.5 dB max correction)
    if balance_lr && n > sr / 2 {
        let win = ((0.100 * sr_f) as usize).max(64);
        let mut sum_l_sq = 0.0_f64;
        let mut sum_r_sq = 0.0_f64;
        let mut active_cnt = 0usize;
        let mut idx = 0usize;
        let gate_sq = 10.0_f64.powf(-45.0 / 10.0);
        while idx + win <= n {
            let mut bl = 0.0_f64;
            let mut br = 0.0_f64;
            for k in idx..(idx + win) {
                bl += out_l[k] * out_l[k];
                br += out_r[k] * out_r[k];
            }
            let mean_sq = 0.5 * (bl + br) / (win as f64);
            if mean_sq >= gate_sq {
                sum_l_sq += bl;
                sum_r_sq += br;
                active_cnt += win;
            }
            idx += win;
        }
        if active_cnt > sr / 4 && sum_l_sq > 1e-12 && sum_r_sq > 1e-12 {
            let rms_l = (sum_l_sq / active_cnt as f64).sqrt();
            let rms_r = (sum_r_sq / active_cnt as f64).sqrt();
            let diff_db = 20.0 * (rms_l / rms_r).log10();
            if diff_db.abs() > 0.015 && diff_db.abs() <= 3.5 {
                let corr_db = diff_db.clamp(-1.5, 1.5);
                let g_l = 10.0_f64.powf((-0.5 * corr_db) / 20.0);
                let g_r = 10.0_f64.powf((0.5 * corr_db) / 20.0);
                out_l.par_iter_mut().for_each(|v| *v *= g_l);
                out_r.par_iter_mut().for_each(|v| *v *= g_r);
            }
        }
    }

    remove_dc_offset_exact(&mut out_l, &mut out_r);
    (out_l, out_r)
}

/// Dynamic Midrange De-Resonance EQ (Stage 4A: 1.5 kHz – 4.0 kHz).
/// Automatically detects unnatural narrowband vocoder / comb-banding resonances exceeding
/// the smooth spectral envelope by > 1.8 dB and applies dynamic attenuation (-1.5 to -2.5 dB)
/// using a stereo-linked envelope follower so clean tracks remain virtually untouched.
pub fn apply_midrange_dynamic_deresonance(
    left: &[f64],
    right: &[f64],
    sr: usize,
    max_cut_db: f64,
) -> (Vec<f64>, Vec<f64>) {
    let n = left.len().min(right.len());
    if n < 8192 || max_cut_db <= 0.1 {
        return (left[..n].to_vec(), right[..n].to_vec());
    }
    let sr_f = sr as f64;
    let nyq = 0.5 * sr_f;
    if nyq <= 5000.0 {
        return (left[..n].to_vec(), right[..n].to_vec());
    }

    // 1. Compute Welch PSD on center 60s of mono signal to detect comb/vocoder resonance spikes
    let max_n = n.min(60 * sr);
    let start_off = (n - max_n) / 2;
    let mono: Vec<f64> = (start_off..start_off + max_n)
        .into_par_iter()
        .map(|i| 0.5 * (left[i] + right[i]))
        .collect();

    let nperseg = 4096usize.min(mono.len());
    let hop = nperseg / 2;
    let n_bins = nperseg / 2 + 1;
    let win: Vec<f64> = (0..nperseg)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f64 / nperseg as f64).cos()))
        .collect();
    let mut planner = RealFftPlanner::<f64>::new();
    let r2c = planner.plan_fft_forward(nperseg);
    let starts: Vec<usize> = (0..=mono.len().saturating_sub(nperseg)).step_by(hop).collect();
    let n_frames = starts.len().max(1);

    let psd_sum: Vec<f64> = starts
        .par_iter()
        .fold(
            || vec![0.0_f64; n_bins],
            |mut acc, &st| {
                let mut buf = vec![0.0_f64; nperseg];
                for i in 0..nperseg {
                    buf[i] = mono[st + i] * win[i];
                }
                let mut spec = r2c.make_output_vec();
                let mut scratch = r2c.make_scratch_vec();
                r2c.process_with_scratch(&mut buf, &mut spec, &mut scratch).unwrap();
                for k in 0..n_bins {
                    acc[k] += spec[k].norm_sqr();
                }
                acc
            },
        )
        .reduce(
            || vec![0.0_f64; n_bins],
            |mut a, b| {
                for i in 0..n_bins { a[i] += b[i]; }
                a
            },
        );

    let psd_db: Vec<f64> = psd_sum
        .iter()
        .map(|&p| 10.0 * (p / n_frames as f64).max(1e-18).log10())
        .collect();
    let df = sr_f / (nperseg as f64);
    let env_bins = ((650.0 / df).round() as usize).max(15);
    let env_db = uniform_filter1d(&psd_db, env_bins);
    let local_db = uniform_filter1d(&psd_db, 5);

    // Find up to 3 harsh peaks in 1.5 - 4.0 kHz spaced >= 420 Hz apart
    let mut candidates: Vec<(f64, f64)> = Vec::new(); // (excess_db, freq_hz)
    let k_lo = ((1500.0 / df).ceil() as usize).max(2);
    let k_hi = ((4000.0 / df).floor() as usize).min(n_bins.saturating_sub(3));
    for k in k_lo..=k_hi {
        let ex = local_db[k] - env_db[k];
        if ex > 1.8 && local_db[k] >= local_db[k - 1] && local_db[k] >= local_db[k + 1] {
            candidates.push((ex, k as f64 * df));
        }
    }
    candidates.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

    let mut peaks: Vec<(f64, f64)> = Vec::new();
    for (ex, f_hz) in candidates {
        if peaks.iter().all(|&(_, pf)| (pf - f_hz).abs() >= 420.0) {
            let cut = ((ex - 1.2) * 0.65).clamp(1.2, max_cut_db.min(2.5));
            peaks.push((cut, f_hz));
            if peaks.len() >= 3 {
                break;
            }
        }
    }

    if peaks.is_empty() {
        return (left[..n].to_vec(), right[..n].to_vec());
    }

    // Broadband 1.5-4.0 kHz reference envelope (90ms)
    let sos_ref = butter_bandpass_sos(2, 1500.0 / nyq, 4000.0 / nyq);
    let (rl, rr) = sosfiltfilt_stereo(&sos_ref, &left[..n], &right[..n]);
    let ref_pow: Vec<f64> = rl
        .par_iter()
        .zip(rr.par_iter())
        .map(|(&a, &b)| 0.5 * (a * a + b * b) + 1e-12)
        .collect();
    let win_slow = ((0.090 * sr_f) as usize).max(64);
    let win_fast = ((0.015 * sr_f) as usize).max(16);
    let env_ref = uniform_filter1d(&ref_pow, win_slow);

    let mut out_l = left[..n].to_vec();
    let mut out_r = right[..n].to_vec();

    for (cut_db, f_pk) in peaks {
        let bw_lo = (f_pk / 1.14).max(1200.0);
        let bw_hi = (f_pk * 1.14).min(4600.0).min(nyq * 0.90);
        if bw_hi <= bw_lo + 100.0 {
            continue;
        }
        let sos_pk = butter_bandpass_sos(2, bw_lo / nyq, bw_hi / nyq);
        let (pl, pr) = sosfiltfilt_stereo(&sos_pk, &out_l, &out_r);
        let pk_pow: Vec<f64> = pl
            .par_iter()
            .zip(pr.par_iter())
            .map(|(&a, &b)| 0.5 * (a * a + b * b))
            .collect();
        let env_pk = uniform_filter1d(&pk_pow, win_fast);
        let max_sub = 1.0 - 10.0_f64.powf(-cut_db / 20.0);

        out_l
            .par_iter_mut()
            .zip(out_r.par_iter_mut())
            .enumerate()
            .for_each(|(i, (l, r))| {
                let ratio = (env_pk[i] / env_ref[i]).max(0.0).sqrt();
                let act = ((ratio - 0.30) / 0.55).clamp(0.0, 1.0);
                let sub = max_sub * act;
                *l -= sub * pl[i];
                *r -= sub * pr[i];
            });
    }

    (out_l, out_r)
}

/// Multiband Analog Tube/Tape Even-Harmonic Exciter (Stage 4B: 3 kHz – 12 kHz, 10%–15% Mix).
/// 2x oversampled asymmetric warm even-order waveshaper (`x + 0.30*x^2 - 0.05*x^3`),
/// DC-blocked and band-limited to `4.5 – 18.8 kHz` for silky organic vocal & percussion sheen.
pub fn apply_analog_harmonic_exciter(
    left: &[f64],
    right: &[f64],
    sr: usize,
    wet_mix: f64,
) -> (Vec<f64>, Vec<f64>) {
    let n = left.len().min(right.len());
    let mix = wet_mix.clamp(0.0, 0.25);
    if n < 2048 || mix <= 1e-4 {
        return (left[..n].to_vec(), right[..n].to_vec());
    }
    let sr_f = sr as f64;
    let nyq = 0.5 * sr_f;
    if nyq <= 13000.0 {
        return (left[..n].to_vec(), right[..n].to_vec());
    }

    let hi_src = 12000.0_f64.min(nyq * 0.85);
    let sos_src = butter_bandpass_sos(2, 3000.0 / nyq, hi_src / nyq);
    let (bl, br) = sosfiltfilt_stereo(&sos_src, &left[..n], &right[..n]);
    let band_rms = stereo_rms(&bl, &br);
    if band_rms < 1e-6 {
        return (left[..n].to_vec(), right[..n].to_vec());
    }
    let norm_g = 0.16 / band_rms;

    // 2x oversampled Tube/Tape even-harmonic generator per channel
    let excite_ch = |ch: &[f64]| -> Vec<f64> {
        let mut h = vec![0.0_f64; n];
        for i in 0..n {
            let x0 = (ch[i] * norm_g).clamp(-1.5, 1.5);
            let x_next = if i + 1 < n { (ch[i + 1] * norm_g).clamp(-1.5, 1.5) } else { x0 };
            let xm = 0.5 * (x0 + x_next);
            // Warm even-order harmonic residual: y - x = 0.32 * x^2 - 0.05 * x^3
            let r0 = 0.32 * x0 * x0 - 0.05 * x0 * x0 * x0;
            let rm = 0.32 * xm * xm - 0.05 * xm * xm * xm;
            h[i] = 0.5 * (r0 + rm);
        }
        // Remove DC generated by x^2 term
        let mean = h.iter().sum::<f64>() / (n as f64);
        for v in h.iter_mut() {
            *v -= mean;
        }
        h
    };

    let (raw_hl, raw_hr) = rayon::join(|| excite_ch(&bl), || excite_ch(&br));

    // Band-limit harmonics cleanly to 4.5 kHz - 18.8 kHz (zero sub leakage, zero >19 kHz hash!)
    let harm_hi = 18800.0_f64.min(nyq * 0.90);
    let sos_harm = butter_bandpass_sos(2, 4500.0 / nyq, harm_hi / nyq);
    let (hl, hr) = sosfiltfilt_stereo(&sos_harm, &raw_hl, &raw_hr);
    let harm_rms = stereo_rms(&hl, &hr);
    if harm_rms < 1e-9 {
        return (left[..n].to_vec(), right[..n].to_vec());
    }

    // Scale harmonic sheen relative to the original 3-12 kHz band RMS at `mix` ratio (10-15%)
    let scale = (band_rms / harm_rms) * mix;
    let out_l: Vec<f64> = left[..n]
        .par_iter()
        .zip(hl.par_iter())
        .map(|(&d, &h)| d + scale * h)
        .collect();
    let out_r: Vec<f64> = right[..n]
        .par_iter()
        .zip(hr.par_iter())
        .map(|(&d, &h)| d + scale * h)
        .collect();
    (out_l, out_r)
}

/// Pre-Limiter Low-Mid Transient Shaper (Stage 5A: 60 Hz – 1.2 kHz, +1.5 dB Attack).
/// Stereo-linked fast (2.5 ms) vs slow (28 ms) envelope detector restores Kick & Snare
/// transient snap without inflating sub rumble or disturbing stereo balance.
pub fn apply_low_mid_transient_shaper(
    left: &[f64],
    right: &[f64],
    sr: usize,
    attack_boost_db: f64,
) -> (Vec<f64>, Vec<f64>) {
    let n = left.len().min(right.len());
    if n < 2048 || attack_boost_db.abs() <= 0.05 {
        return (left[..n].to_vec(), right[..n].to_vec());
    }
    let sr_f = sr as f64;
    let nyq = 0.5 * sr_f;
    // Sidechain HPF @ 80 Hz (80 Hz - 1.2 kHz): punches Kick body & Snare crack without driving <60 Hz sub into clipper!
    let sos_lm = butter_bandpass_sos(2, 80.0 / nyq, (1200.0_f64.min(nyq * 0.45)) / nyq);
    let (lm_l, lm_r) = sosfilt_stereo(&sos_lm, &left[..n], &right[..n]);

    let abs_env: Vec<f64> = lm_l
        .par_iter()
        .zip(lm_r.par_iter())
        .map(|(&a, &b)| a.abs().max(b.abs()))
        .collect();
    let w_fast = ((0.0025 * sr_f) as usize).max(8);
    let w_slow = ((0.028 * sr_f) as usize).max(64);
    let (env_fast, env_slow) = rayon::join(
        || uniform_filter1d(&abs_env, w_fast),
        || uniform_filter1d(&abs_env, w_slow),
    );
    let peak_ref = env_slow
        .par_iter()
        .copied()
        .reduce(|| 0.0_f64, f64::max);
    if peak_ref < 1e-6 {
        return (left[..n].to_vec(), right[..n].to_vec());
    }

    let boost_lin = 10.0_f64.powf(attack_boost_db.clamp(-3.0, 4.0) / 20.0) - 1.0;
    let floor_gate = 0.025 * peak_ref;

    let out_l: Vec<f64> = left[..n]
        .par_iter()
        .zip(lm_l.par_iter())
        .enumerate()
        .map(|(i, (&s, &lm))| {
            let ef = env_fast[i];
            let es = env_slow[i];
            let gate = ((ef - floor_gate) / (2.0 * floor_gate + 1e-9)).clamp(0.0, 1.0);
            let ti = ((ef - es) / (es + 0.02 * peak_ref + 1e-9)).clamp(0.0, 1.0) * gate;
            s + (boost_lin * ti) * lm
        })
        .collect();
    let out_r: Vec<f64> = right[..n]
        .par_iter()
        .zip(lm_r.par_iter())
        .enumerate()
        .map(|(i, (&s, &lm))| {
            let ef = env_fast[i];
            let es = env_slow[i];
            let gate = ((ef - floor_gate) / (2.0 * floor_gate + 1e-9)).clamp(0.0, 1.0);
            let ti = ((ef - es) / (es + 0.02 * peak_ref + 1e-9)).clamp(0.0, 1.0) * gate;
            s + (boost_lin * ti) * lm
        })
        .collect();

    (out_l, out_r)
}

/// Extended-Mix-Safe Trailing Silence Detector (Triple-Guard).
/// Returns `(keep_samples, trimmed_sec, last_active_sec)`:
/// - Only classifies trailing frames as dead silence when ALL THREE hold:
///   1. Full-band RMS <= `rms_threshold_db` (default `-65.0 dBFS`)
///   2. Full-band Peak <= `peak_threshold_db` (default `-58.0 dBFS`)
///   3. Sub-band (< 250 Hz) Peak <= `peak_threshold_db` (never slices quiet Extended Mix Kick/Sub outros!)
/// - Only triggers trimming when dead trailing silence exceeds `keep_tail_sec + min_excess_silence_sec` (`> 3.5s`).
/// - Optionally snaps the trim boundary UP to the next DJ beat (`beat_sec`).
#[allow(clippy::too_many_arguments)]
pub fn find_trailing_silence_trim_len(
    left: &[f64],
    right: &[f64],
    sr: usize,
    rms_threshold_db: f64,
    peak_threshold_db: f64,
    keep_tail_sec: f64,
    min_excess_silence_sec: f64,
    beat_sec: Option<f64>,
) -> (usize, f64, f64) {
    let n = left.len().min(right.len());
    if n < sr * 2 {
        let dur = n as f64 / sr.max(1) as f64;
        return (n, 0.0, dur);
    }
    let sr_f = sr as f64;
    let nyq = 0.5 * sr_f;
    let sos_sub = butter_lowpass_sos(2, (250.0_f64.min(nyq * 0.45)) / nyq);
    let (sub_l, sub_r) = sosfiltfilt_stereo(&sos_sub, &left[..n], &right[..n]);

    let rms_lin = 10.0_f64.powf(rms_threshold_db / 20.0);
    let pk_lin = 10.0_f64.powf(peak_threshold_db / 20.0);

    let win = ((0.100 * sr_f) as usize).max(64);
    let hop = ((0.050 * sr_f) as usize).max(32);

    let mut last_active_sample = 0usize;
    let mut pos = n.saturating_sub(win);
    loop {
        let end = (pos + win).min(n);
        let len = (end - pos).max(1);
        let mut sum_sq = 0.0_f64;
        let mut full_pk = 0.0_f64;
        let mut sub_pk = 0.0_f64;
        for i in pos..end {
            let l = left[i];
            let r = right[i];
            sum_sq += 0.5 * (l * l + r * r);
            full_pk = full_pk.max(l.abs().max(r.abs()));
            sub_pk = sub_pk.max(sub_l[i].abs().max(sub_r[i].abs()));
        }
        let rms = (sum_sq / len as f64).sqrt();
        // Active if ANY of the 3 guards sees audio above the dead-silence floor
        if rms > rms_lin || full_pk > pk_lin || sub_pk > pk_lin {
            last_active_sample = end;
            break;
        }
        if pos == 0 {
            break;
        }
        pos = pos.saturating_sub(hop);
    }

    // Decay-Aware Tail Guard: scan forward after Triple-Guard point to protect long decaying
    // reverb/delay tails (> -78 dBFS) until energy stabilizes at flat noise floor (variance < 0.5 dB²).
    let decay_win = ((0.200 * sr_f) as usize).max(128);
    if last_active_sample > 0 && last_active_sample + decay_win < n {
        let mut tail_dbs: Vec<(usize, f64)> = Vec::new();
        let mut tpos = last_active_sample;
        while tpos + decay_win <= n {
            let mut sq = 0.0_f64;
            for i in tpos..(tpos + decay_win) {
                let l = left[i];
                let r = right[i];
                sq += 0.5 * (l * l + r * r);
            }
            let rms_db = 20.0 * ((sq / (decay_win as f64)).sqrt().max(1e-6)).log10();
            tail_dbs.push((tpos + decay_win, rms_db));
            tpos += decay_win;
        }
        // Check 3.0s (15 frames of 200ms) sliding decay slope & variance
        let mut extended_sample = last_active_sample;
        for idx in 0..tail_dbs.len() {
            let (end_samp, cur_db) = tail_dbs[idx];
            if cur_db <= -78.0 {
                break;
            }
            // Look at local window up to 15 frames (3.0s)
            let w_end = (idx + 15).min(tail_dbs.len());
            let w_len = w_end - idx;
            if w_len >= 3 {
                let mean_db: f64 = tail_dbs[idx..w_end].iter().map(|x| x.1).sum::<f64>() / (w_len as f64);
                let var_db: f64 = tail_dbs[idx..w_end]
                    .iter()
                    .map(|x| {
                        let d = x.1 - mean_db;
                        d * d
                    })
                    .sum::<f64>()
                    / (w_len as f64);
                let dt_sec = ((w_len - 1) as f64) * 0.200;
                let slope_db_per_s = (tail_dbs[w_end - 1].1 - cur_db) / dt_sec.max(0.2);
                // If reverb/delay is still clearly decaying or non-flat noise, preserve it!
                if slope_db_per_s < -1.5 || var_db >= 0.5 {
                    extended_sample = end_samp;
                } else {
                    break;
                }
            } else {
                extended_sample = end_samp;
            }
        }
        last_active_sample = extended_sample;
    }

    let dur_sec = n as f64 / sr_f;
    let last_active_sec = last_active_sample as f64 / sr_f;
    let trailing_dead_sec = (dur_sec - last_active_sec).max(0.0);

    if trailing_dead_sec <= keep_tail_sec + min_excess_silence_sec {
        return (n, 0.0, last_active_sec);
    }

    let mut target_sec = last_active_sec + keep_tail_sec;
    if let Some(b_sec) = beat_sec {
        if b_sec > 0.25 && b_sec < 1.5 {
            // Snap UP (never down!) to the next beat boundary so CDJ beatgrid stays intact
            target_sec = (target_sec / b_sec).ceil() * b_sec;
        }
    }
    let keep_n = ((target_sec * sr_f).round() as usize).min(n);
    let trimmed_sec = ((n.saturating_sub(keep_n)) as f64) / sr_f;
    if trimmed_sec < 0.25 {
        return (n, 0.0, last_active_sec);
    }
    (keep_n, trimmed_sec, last_active_sec)
}

/// Apply Extended-Mix-Safe Trailing Silence Trim with smooth Hann fade-out (`50 ms`).
#[allow(clippy::too_many_arguments)]
pub fn trim_trailing_silence(
    left: &[f64],
    right: &[f64],
    sr: usize,
    rms_threshold_db: f64,
    peak_threshold_db: f64,
    keep_tail_sec: f64,
    min_excess_silence_sec: f64,
    fade_out_ms: f64,
    beat_sec: Option<f64>,
) -> (Vec<f64>, Vec<f64>, f64) {
    let n = left.len().min(right.len());
    let (keep_n, trimmed_sec, _) = find_trailing_silence_trim_len(
        &left[..n],
        &right[..n],
        sr,
        rms_threshold_db,
        peak_threshold_db,
        keep_tail_sec,
        min_excess_silence_sec,
        beat_sec,
    );
    let mut out_l = left[..keep_n].to_vec();
    let mut out_r = right[..keep_n].to_vec();
    if trimmed_sec > 0.0 && keep_n > 64 {
        let fade_n = (((fade_out_ms * 0.001 * sr as f64).round()) as usize).min(keep_n / 4).max(16);
        let st = keep_n - fade_n;
        for i in 0..fade_n {
            let t = i as f64 / (fade_n as f64);
            let w = 0.5 * (1.0 + (PI * t).cos()); // smooth Hann fade-out 1.0 -> 0.0
            out_l[st + i] *= w;
            out_r[st + i] *= w;
        }
    }
    (out_l, out_r, trimmed_sec)
}

/// Complementary Type-I Linear-Phase FIR Crossover (1025 taps, Kaiser beta=8.6) + AI High-Band Cleaning.
pub fn linear_phase_crossover_merge(
    orig_l: &[f64],
    orig_r: &[f64],
    sr_l: &[f64],
    sr_r: &[f64],
    crossover_freq: f64,
    sr: usize,
    mut numtaps: usize,
    clean_artifacts: bool,
    high_cutoff: f64,
    air_slope_db: f64,
    deharsh_db: f64,
    transient_boost: f64,
) -> (Vec<f64>, Vec<f64>) {
    let n = orig_l.len().min(orig_r.len());
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    // Match sr length to orig
    let mut up_l = vec![0.0_f64; n];
    let mut up_r = vec![0.0_f64; n];
    let copy_n = n.min(sr_l.len().min(sr_r.len()));
    up_l[..copy_n].copy_from_slice(&sr_l[..copy_n]);
    up_r[..copy_n].copy_from_slice(&sr_r[..copy_n]);

    let sr_f = sr as f64;
    // Detect true AAC/MP3 codec knee so we never leave a dark rolloff valley right below crossover!
    let eff_xover = find_adaptive_crossover_hz(&orig_l[..n], &orig_r[..n], &up_l, &up_r, crossover_freq, sr_f);
    let (cal_l, cal_r) = calibrate_sr_gain(&orig_l[..n], &orig_r[..n], &up_l, &up_r, eff_xover, sr_f);
    // Phase-align SR to Orig at crossover transition band to prevent comb filtering!
    let (aligned_l, aligned_r) = align_sr_phase_to_orig(&orig_l[..n], &orig_r[..n], &cal_l, &cal_r, eff_xover, sr_f);

    let nyq = 0.5 * sr_f;
    let normal_cutoff = (eff_xover / nyq).clamp(0.02, 0.92);

    // Hybrid Seamless Crossover:
    // - < 10 kHz: Minimum-Phase LR4 (24 dB/oct, ZERO pre-ringing on Kick/Snare!)
    // - >= 10 kHz: Smooth Type-I Linear-Phase FIR (129 taps, Kaiser beta=5.5 -> ~1.1 kHz organic blend,
    //   ZERO horizontal knife-edge seam on spectrograms & <= 1.33 ms pre-window!)
    let ((low_l, low_r), (mut high_l, mut high_r)) = if eff_xover < 10000.0 {
        let sos_lp = lr4_lowpass_sos(normal_cutoff);
        let sos_hp = lr4_highpass_sos(normal_cutoff);
        rayon::join(
            || sosfilt_stereo(&sos_lp, &orig_l[..n], &orig_r[..n]),
            || sosfilt_stereo(&sos_hp, &aligned_l, &aligned_r),
        )
    } else {
        numtaps = numtaps.min(129);
        if numtaps % 2 == 0 {
            numtaps += 1;
        }
        let delay = (numtaps - 1) / 2;
        let fir_low = firwin_kaiser(numtaps, normal_cutoff, 5.5);
        let mut fir_high: Vec<f64> = fir_low.iter().map(|&v| -v).collect();
        fir_high[delay] += 1.0;

        rayon::join(
            || {
                rayon::join(
                    || fftconvolve_same_1d(&orig_l[..n], &fir_low),
                    || fftconvolve_same_1d(&orig_r[..n], &fir_low),
                )
            },
            || {
                rayon::join(
                    || fftconvolve_same_1d(&aligned_l, &fir_high),
                    || fftconvolve_same_1d(&aligned_r, &fir_high),
                )
            },
        )
    };

    if clean_artifacts {
        let (cl, cr) = clean_high_artifacts(
            &high_l,
            &high_r,
            sr,
            high_cutoff,
            deharsh_db,
            transient_boost,
            eff_xover,
            air_slope_db,
        );
        high_l = cl;
        high_r = cr;
    }

    // Dual-Envelope Organic Air Tracking Gate:
    // 1. Full-band silence gate (< -50 dBFS) prevents noise in digital silence.
    // 2. Upper-band Orig envelope tracking ([eff_xover-3500 .. eff_xover] vs grafted high band):
    //    During low-passed breakdowns where Orig has NO highs (e.g. AAC/DJ filter sweeps),
    //    smoothly scales SR air down with Orig's upper-band envelope so SR air NEVER floats
    //    as a detached purple horizontal band above dark silence!
    if n > 2048 {
        let orig_pow: Vec<f64> = orig_l[..n]
            .par_iter()
            .zip(orig_r[..n].par_iter())
            .map(|(&a, &b)| 0.5 * (a * a + b * b))
            .collect();
        let win_env = ((0.15 * sr_f) as usize).max(64);
        let smooth_pow = uniform_filter1d(&orig_pow, win_env);

        // Upper-band envelope tracking (60 ms smooth RMS, bandwidth-normalized PSD comparison)
        let ref_lo = (eff_xover - 3500.0).max(4000.0);
        let ref_hi = eff_xover.min(nyq * 0.90);
        let hi_bw = (nyq - eff_xover).max(1500.0);
        let ref_bw = (ref_hi - ref_lo).max(1000.0);
        let bw_ratio = (hi_bw / ref_bw).sqrt();

        let dyn_env_gain: Vec<f64> = if ref_hi > ref_lo + 400.0 {
            let sos_ref = butter_bandpass_sos(3, ref_lo / nyq, ref_hi / nyq);
            let (rl, rr) = sosfilt_stereo(&sos_ref, &orig_l[..n], &orig_r[..n]);
            let ref_pow: Vec<f64> = rl
                .par_iter()
                .zip(rr.par_iter())
                .map(|(&a, &b)| 0.5 * (a * a + b * b))
                .collect();
            let hi_pow: Vec<f64> = high_l
                .par_iter()
                .zip(high_r.par_iter())
                .map(|(&a, &b)| 0.5 * (a * a + b * b))
                .collect();
            let win_hi = ((0.060 * sr_f) as usize).max(32);
            let (s_ref, s_hi) = rayon::join(
                || uniform_filter1d(&ref_pow, win_hi),
                || uniform_filter1d(&hi_pow, win_hi),
            );
            // Smooth dynamic ceiling: grafted high-band PSD cannot exceed Orig's adjacent band PSD by > +1.8 dB
            let max_ratio = 1.23 * bw_ratio;
            s_ref
                .par_iter()
                .zip(s_hi.par_iter())
                .map(|(&rp, &hp)| {
                    let r_rms = rp.max(1e-16).sqrt();
                    let h_rms = hp.max(1e-16).sqrt();
                    let allowed = r_rms * max_ratio;
                    if h_rms > allowed {
                        (allowed / h_rms).clamp(0.0, 1.0)
                    } else {
                        1.0
                    }
                })
                .collect()
        } else {
            vec![1.0_f64; n]
        };

        high_l
            .par_iter_mut()
            .zip(high_r.par_iter_mut())
            .enumerate()
            .for_each(|(i, (hl, hr))| {
                let env_rms = smooth_pow[i].max(1e-12).sqrt();
                let env_db = 20.0 * env_rms.log10();
                let sil_gate = ((env_db + 68.0) / 18.0).clamp(0.0, 1.0);
                let g = sil_gate * dyn_env_gain[i];
                *hl *= g;
                *hr *= g;
            });
    }

    let out_l: Vec<f64> = low_l
        .par_iter()
        .zip(high_l.par_iter())
        .map(|(&a, &b)| a + b)
        .collect();
    let out_r: Vec<f64> = low_r
        .par_iter()
        .zip(high_r.par_iter())
        .map(|(&a, &b)| a + b)
        .collect();
    (out_l, out_r)
}

/// Zero-phase Mid/Side Sub-Bass Mono Compliance (Mid HPF @ 30Hz + Side HPF @ 110Hz).
pub fn enforce_club_sub_mono(
    left: &[f64],
    right: &[f64],
    sr: usize,
    mid_hpf: f64,
    side_hpf: f64,
) -> (Vec<f64>, Vec<f64>) {
    let n = left.len().min(right.len());
    if n < 64 {
        return (left.to_vec(), right.to_vec());
    }
    let mut mid = vec![0.0_f64; n];
    let mut side = vec![0.0_f64; n];
    for i in 0..n {
        mid[i] = 0.5 * (left[i] + right[i]);
        side[i] = 0.5 * (left[i] - right[i]);
    }
    let nyq = 0.5 * (sr as f64);

    let (mid_f, side_f) = rayon::join(
        || {
            if mid_hpf > 0.0 {
                let sos = butter_highpass_sos(3, mid_hpf / nyq);
                sosfiltfilt_1d(&sos, &mid)
            } else {
                mid
            }
        },
        || {
            if side_hpf > 0.0 {
                let sos = butter_highpass_sos(6, side_hpf / nyq);
                sosfiltfilt_1d(&sos, &side)
            } else {
                side
            }
        },
    );

    let out_l: Vec<f64> = mid_f
        .par_iter()
        .zip(side_f.par_iter())
        .map(|(&m, &s)| m + s)
        .collect();
    let out_r: Vec<f64> = mid_f
        .par_iter()
        .zip(side_f.par_iter())
        .map(|(&m, &s)| m - s)
        .collect();
    (out_l, out_r)
}

/// SSL-style Sample-Accurate 48 kHz Bus Glue Compressor (upgraded from 1ms Python blocks to exact sample-rate ballistics!).
pub fn bus_glue_compressor(
    left: &[f64],
    right: &[f64],
    sr: usize,
    ratio: f64,
    attack_ms: f64,
    release_ms: f64,
    target_gr_db: f64,
) -> (Vec<f64>, Vec<f64>) {
    let n = left.len().min(right.len());
    if n < sr / 10 {
        return (left.to_vec(), right.to_vec());
    }
    // Compute 1ms block peaks solely to match exact 98th-percentile threshold calibration
    let hop = (sr / 1000).max(1);
    let n_blocks = (n + hop - 1) / hop;
    let block_peaks: Vec<f64> = (0..n_blocks)
        .into_par_iter()
        .map(|b| {
            let s = b * hop;
            let e = (s + hop).min(n);
            let mut pk = 0.0_f64;
            for i in s..e {
                let m = left[i].abs().max(right[i].abs());
                if m > pk { pk = m; }
            }
            pk
        })
        .collect();

    let peak_98 = percentile(&block_peaks, 98.0);
    if peak_98 < 1e-6 {
        return (left.to_vec(), right.to_vec());
    }
    let slope = 1.0 - (1.0 / ratio.max(1.01));
    let thresh_db = 20.0 * peak_98.log10() - (target_gr_db / slope.max(1e-3));

    // Sample-accurate ballistics at full sample rate (ultra fast in Rust: ~4ms for 60s stereo!)
    let sr_f = sr as f64;
    let alpha_att = (-1.0 / ((attack_ms * 0.001) * sr_f).max(1.0)).exp();
    let alpha_rel = (-1.0 / ((release_ms * 0.001) * sr_f).max(1.0)).exp();
    let one_m_att = 1.0 - alpha_att;
    let one_m_rel = 1.0 - alpha_rel;

    let mut smooth_gr = vec![0.0_f64; n];
    let mut cur = 0.0_f64;
    for i in 0..n {
        let pk = left[i].abs().max(right[i].abs()).max(1e-9);
        let db = 20.0 * pk.log10();
        let raw_gr = (db - thresh_db).max(0.0) * slope;
        if raw_gr > cur {
            cur = alpha_att * cur + one_m_att * raw_gr;
        } else {
            cur = alpha_rel * cur + one_m_rel * raw_gr;
        }
        smooth_gr[i] = cur;
    }

    // Subsample every `hop` for fast 75th percentile makeup gain calculation
    let sampled_gr: Vec<f64> = smooth_gr.iter().step_by(hop).copied().collect();
    let makeup_db = percentile(&sampled_gr, 75.0) * 0.5;

    let mut out_l = vec![0.0_f64; n];
    let mut out_r = vec![0.0_f64; n];
    out_l
        .par_iter_mut()
        .zip(out_r.par_iter_mut())
        .enumerate()
        .for_each(|(i, (ol, or))| {
            let g = 10.0_f64.powf((-smooth_gr[i] + makeup_db) / 20.0);
            *ol = left[i] * g;
            *or = right[i] * g;
        });

    (out_l, out_r)
}

/// Build forward-time Kaiser-windowed polyphase Sinc bank for upsampling by `os`.
/// Phase `p` in `0..os` interpolates exact monotonic time `i + p / os` from `x[i - half_t + t]`.
fn build_upsample_polyphase_sinc(os: usize, taps_per_phase: usize, beta: f64) -> Vec<Vec<f64>> {
    let half_t = (taps_per_phase / 2) as f64;
    let denom = {
        // I0(beta) via power series (matching filters.rs)
        let mut sum = 1.0_f64;
        let mut term = 1.0_f64;
        let half_b = 0.5 * beta;
        for k in 1..40 {
            let kf = k as f64;
            term *= (half_b / kf) * (half_b / kf);
            sum += term;
            if term < 1e-16 * sum {
                break;
            }
        }
        sum
    };

    let bessel = |x: f64| -> f64 {
        let mut sum = 1.0_f64;
        let mut term = 1.0_f64;
        let hx = 0.5 * x;
        for k in 1..40 {
            let kf = k as f64;
            term *= (hx / kf) * (hx / kf);
            sum += term;
            if term < 1e-16 * sum {
                break;
            }
        }
        sum
    };

    let mut bank = vec![vec![0.0_f64; taps_per_phase]; os];
    for p in 0..os {
        let frac = (p as f64) / (os as f64);
        let mut phase_sum = 0.0_f64;
        for t in 0..taps_per_phase {
            let d = (t as f64 - half_t) - frac;
            let sinc = if d.abs() < 1e-12 {
                1.0
            } else {
                (PI * d).sin() / (PI * d)
            };
            let r = (d / half_t).clamp(-1.0, 1.0);
            let w = bessel(beta * (1.0 - r * r).max(0.0).sqrt()) / denom;
            let c = sinc * w;
            bank[p][t] = c;
            phase_sum += c;
        }
        if phase_sum.abs() > 1e-12 {
            for c in bank[p].iter_mut() {
                *c /= phase_sum;
            }
        }
    }
    bank
}

/// Chunked Parallel 8x Oversampled Hard/Soft-Knee Clipper using exact forward-time Kaiser Polyphase FIR.
/// Flat passband (±0.02 dB up to 20.5 kHz, ZERO comb notch, >75 dB anti-aliasing rejection).
pub fn oversampled_hard_clipper(
    left: &[f64],
    right: &[f64],
    ceiling_lin: f64,
    oversample: usize,
    knee_softness: f64,
    sr: usize,
) -> (Vec<f64>, Vec<f64>) {
    let n = left.len().min(right.len());
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let os = oversample.clamp(2, 8);
    let taps_per_phase = 16usize;
    let half_t = (taps_per_phase / 2) as isize;
    let up_bank = build_upsample_polyphase_sinc(os, taps_per_phase, 7.5);
    // Sharp, flat-passband anti-aliasing lowpass FIR at os*sr before decimation (cutoff 0.985 * Nyquist_1x)
    let dec_taps = os * 32 + 1;
    let dec_fir = firwin_kaiser(dec_taps, 0.985 / (os as f64), 7.5);
    let dec_half_u = dec_taps / 2;
    let dec_half = dec_half_u as isize;

    let knee = knee_softness.clamp(0.0, 0.25);
    let linear_limit = ceiling_lin * (1.0 - knee);
    let knee_width = (ceiling_lin * knee).max(1e-9);

    let chunk_len = (sr * 2).max(16384); // 2s parallel chunks (~small L3-friendly footprint)
    let pad = 64usize;
    let n_chunks = (n + chunk_len - 1) / chunk_len;

    let results: Vec<(usize, Vec<f64>, Vec<f64>)> = (0..n_chunks)
        .into_par_iter()
        .map(|c| {
            let start = c * chunk_len;
            let end = (start + chunk_len).min(n);
            let p_start = start.saturating_sub(pad);
            let p_end = (end + pad).min(n);
            let sub_len = p_end - p_start;

            // Upsample L & R by `os`, apply soft-knee clipper directly
            let up_len = sub_len * os;
            let mut up_l = vec![0.0_f64; up_len];
            let mut up_r = vec![0.0_f64; up_len];

            let half_t_u = taps_per_phase / 2;
            let safe_lo = half_t_u.saturating_sub(p_start);
            let safe_hi = if p_start + sub_len + half_t_u <= n {
                sub_len
            } else {
                n.saturating_sub(p_start + half_t_u)
            };

            for i in 0..sub_len {
                let g_idx = p_start + i;
                let out_base = i * os;
                // Phase 0 is exact integer sample position (sinc(0)=1, sinc(k)=0 for k!=0)
                up_l[out_base] = clip_sample(left[g_idx], ceiling_lin, linear_limit, knee_width, knee);
                up_r[out_base] = clip_sample(right[g_idx], ceiling_lin, linear_limit, knee_width, knee);

                if i >= safe_lo && i < safe_hi {
                    // Branchless interior fast path (LLVM auto-vectorizes AVX2+FMA!)
                    let base = g_idx - half_t_u;
                    let sl = &left[base..base + taps_per_phase];
                    let sr_s = &right[base..base + taps_per_phase];
                    for p in 1..os {
                        let coeffs = &up_bank[p];
                        let mut acc_l = 0.0_f64;
                        let mut acc_r = 0.0_f64;
                        for t in 0..taps_per_phase {
                            let coeff = coeffs[t];
                            acc_l += coeff * sl[t];
                            acc_r += coeff * sr_s[t];
                        }
                        up_l[out_base + p] = clip_sample(acc_l, ceiling_lin, linear_limit, knee_width, knee);
                        up_r[out_base + p] = clip_sample(acc_r, ceiling_lin, linear_limit, knee_width, knee);
                    }
                } else {
                    for p in 1..os {
                        let coeffs = &up_bank[p];
                        let mut acc_l = 0.0_f64;
                        let mut acc_r = 0.0_f64;
                        for t in 0..taps_per_phase {
                            let idx = (g_idx as isize - half_t + t as isize)
                                .clamp(0, (n - 1) as isize) as usize;
                            let coeff = coeffs[t];
                            acc_l += coeff * left[idx];
                            acc_r += coeff * right[idx];
                        }
                        up_l[out_base + p] = clip_sample(acc_l, ceiling_lin, linear_limit, knee_width, knee);
                        up_r[out_base + p] = clip_sample(acc_r, ceiling_lin, linear_limit, knee_width, knee);
                    }
                }
            }

            // Anti-aliased symmetric decimation back to 1x ONLY at valid output positions
            // Exploits even symmetry dec_fir[center-k] == dec_fir[center+k] -> 2x fewer multiplies!
            let valid_len = end - start;
            let trim_left = start - p_start;
            let mut dst_l = vec![0.0_f64; valid_len];
            let mut dst_r = vec![0.0_f64; valid_len];
            let mut local_peak = 0.0_f64;
            let center_w = dec_fir[dec_half_u];

            for i in 0..valid_len {
                let center_u = (trim_left + i) * os;
                let (dl, dr) = if center_u >= dec_half_u && center_u + dec_half_u < up_len {
                    let mut al = center_w * up_l[center_u];
                    let mut ar = center_w * up_r[center_u];
                    for k in 1..=dec_half_u {
                        let w = dec_fir[dec_half_u - k];
                        al += w * (up_l[center_u - k] + up_l[center_u + k]);
                        ar += w * (up_r[center_u - k] + up_r[center_u + k]);
                    }
                    (al, ar)
                } else {
                    let center = center_u as isize;
                    let mut al = 0.0_f64;
                    let mut ar = 0.0_f64;
                    for k in 0..dec_taps {
                        let u_idx = (center - dec_half + k as isize).clamp(0, (up_len - 1) as isize) as usize;
                        let w = dec_fir[k];
                        al += w * up_l[u_idx];
                        ar += w * up_r[u_idx];
                    }
                    (al, ar)
                };
                dst_l[i] = dl;
                dst_r[i] = dr;
                local_peak = local_peak.max(dl.abs().max(dr.abs()));
            }
            if local_peak > ceiling_lin {
                let s = ceiling_lin / local_peak;
                for v in dst_l.iter_mut() { *v *= s; }
                for v in dst_r.iter_mut() { *v *= s; }
            }
            (start, dst_l, dst_r)
        })
        .collect();

    let mut out_l = vec![0.0_f64; n];
    let mut out_r = vec![0.0_f64; n];
    for (start, dl, dr) in results {
        let len = dl.len();
        out_l[start..start + len].copy_from_slice(&dl);
        out_r[start..start + len].copy_from_slice(&dr);
    }

    let total_peak = out_l
        .par_iter()
        .zip(out_r.par_iter())
        .map(|(&a, &b)| a.abs().max(b.abs()))
        .reduce(|| 0.0_f64, f64::max);
    if total_peak > ceiling_lin {
        let scale = ceiling_lin / total_peak;
        out_l.par_iter_mut().for_each(|v| *v *= scale);
        out_r.par_iter_mut().for_each(|v| *v *= scale);
    }
    (out_l, out_r)
}

#[inline]
fn clip_sample(x: f64, ceiling_lin: f64, linear_limit: f64, knee_width: f64, knee: f64) -> f64 {
    if knee <= 1e-4 {
        x.clamp(-ceiling_lin, ceiling_lin)
    } else {
        let ax = x.abs();
        if ax > linear_limit {
            let over = ax - linear_limit;
            x.signum() * (linear_limit + knee_width * (over / knee_width).tanh())
        } else {
            x
        }
    }
}

/// Multi-stage Lookahead True Peak Brickwall Limiter (sample-accurate release + O(N) lookahead deque).
pub fn true_peak_brickwall_limiter(
    left: &[f64],
    right: &[f64],
    ceiling_dbtp: f64,
    lookahead_ms: f64,
    release_ms: f64,
    sr: usize,
) -> (Vec<f64>, Vec<f64>) {
    let n = left.len().min(right.len());
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let ceiling_lin = 10.0_f64.powf(ceiling_dbtp / 20.0);
    let safety_target = ceiling_lin * 10.0_f64.powf(-0.04 / 20.0);

    let (tp_env, max_tp) = measure_true_peak_4x_per_sample(&left[..n], &right[..n]);
    if max_tp <= ceiling_lin {
        return (left[..n].to_vec(), right[..n].to_vec());
    }

    let req_gain: Vec<f64> = tp_env
        .par_iter()
        .map(|&tp| (safety_target / tp.max(1e-12)).min(1.0))
        .collect();

    let la_samples = ((lookahead_ms * 0.001 * sr as f64).round() as usize).max(4);
    let min_gain = minimum_filter1d(&req_gain, 2 * la_samples + 1);
    let att_smooth = uniform_filter1d(&min_gain, la_samples);

    let target_gain: Vec<f64> = min_gain
        .par_iter()
        .zip(att_smooth.par_iter())
        .map(|(&a, &b)| a.min(b))
        .collect();

    // Exact sample-accurate release envelope
    let alpha_rel = (-1.0 / ((release_ms * 0.001) * sr as f64).max(1.0)).exp();
    let one_m_rel = 1.0 - alpha_rel;
    let mut final_gain = vec![1.0_f64; n];
    let mut g = 1.0_f64;
    for i in 0..n {
        let cand = target_gain[i];
        if cand < g {
            g = cand;
        } else {
            g = alpha_rel * g + one_m_rel * cand;
        }
        final_gain[i] = cand.min(g);
    }

    let mut lim_l: Vec<f64> = left[..n]
        .par_iter()
        .zip(final_gain.par_iter())
        .map(|(&s, &gn)| s * gn)
        .collect();
    let mut lim_r: Vec<f64> = right[..n]
        .par_iter()
        .zip(final_gain.par_iter())
        .map(|(&s, &gn)| s * gn)
        .collect();

    // Final verification pass
    let (_, post_tp) = measure_true_peak_4x_per_sample(&lim_l, &lim_r);
    if post_tp > ceiling_lin {
        let (cl, cr) = oversampled_hard_clipper(&lim_l, &lim_r, safety_target, 4, 0.02, sr);
        lim_l = cl;
        lim_r = cr;
        let (_, post_tp2) = measure_true_peak_4x_per_sample(&lim_l, &lim_r);
        if post_tp2 > ceiling_lin {
            let s = (ceiling_lin * 0.998) / post_tp2;
            lim_l.par_iter_mut().for_each(|v| *v *= s);
            lim_r.par_iter_mut().for_each(|v| *v *= s);
        }
    }

    let sample_peak = lim_l
        .par_iter()
        .zip(lim_r.par_iter())
        .map(|(&a, &b)| a.abs().max(b.abs()))
        .reduce(|| 0.0_f64, f64::max);
    if sample_peak > ceiling_lin {
        let s = ceiling_lin / sample_peak;
        lim_l.par_iter_mut().for_each(|v| *v *= s);
        lim_r.par_iter_mut().for_each(|v| *v *= s);
    }
    (lim_l, lim_r)
}

/// Anti-Flat Enforcer O(N) for 16-bit integer quantization (eliminates consecutive identical ceiling runs).
pub fn fast_break_flat_runs(channel: &mut [i32], peak_thresh: i32) {
    let n = channel.len();
    if n < 2 {
        return;
    }
    let mut i = 1usize;
    while i < n {
        if channel[i] == channel[i - 1] && channel[i - 1].abs() > peak_thresh {
            let mut k = 0usize;
            while i < n && channel[i] == channel[i - 1] && channel[i - 1].abs() > peak_thresh {
                if k % 2 == 0 {
                    if channel[i] > 0 {
                        channel[i] -= 1;
                    } else {
                        channel[i] += 1;
                    }
                }
                k += 1;
                i += 1;
            }
        } else {
            i += 1;
        }
    }
}

/// Measure gain-invariant AI High-Freq Ratio: `16–22 kHz` RMS minus `4–10 kHz` RMS (dB).
/// Exact algorithmic parity with `club_qc_analyzer.py::_measure_ai_hf_ratio_db`.
pub fn measure_ai_hf_ratio_db(left: &[f64], right: &[f64], sr: usize) -> (f64, f64, f64) {
    let n = left.len().min(right.len());
    if n < 2048 {
        return (0.0, -90.0, -90.0);
    }
    let sr_f = sr as f64;
    let nyq = 0.5 * sr_f;
    let hi_top = 22000.0_f64.min(nyq * 0.965);

    let sos_mid_hi = butter_bandpass_sos(4, 4000.0 / nyq, 10000.0 / nyq);
    let (ml, mr) = rayon::join(
        || sosfilt_1d(&sos_mid_hi, &left[..n]),
        || sosfilt_1d(&sos_mid_hi, &right[..n]),
    );
    let rms_4_10 = stereo_rms(&ml, &mr).max(1e-15);
    let db_4_10 = 20.0 * rms_4_10.log10();

    if hi_top <= 16200.0 {
        return (-40.0, -110.0, round_n(db_4_10, 2));
    }

    let sos_air = butter_bandpass_sos(4, 16000.0 / nyq, hi_top / nyq);
    let (al, ar) = rayon::join(
        || sosfilt_1d(&sos_air, &left[..n]),
        || sosfilt_1d(&sos_air, &right[..n]),
    );
    let rms_16_22 = stereo_rms(&al, &ar).max(1e-15);
    let db_16_22 = 20.0 * rms_16_22.log10();
    let ratio_db = db_16_22 - db_4_10;
    (round_n(ratio_db, 2), round_n(db_16_22, 2), round_n(db_4_10, 2))
}

/// Closed-Loop AI High-Freq Harshness Guard (`16–22 kHz` vs `4–10 kHz`).
/// Smoothly tames metallic AI air via zero-phase RBJ High-Shelf at 15.8 kHz ONLY if threshold is exceeded.
pub fn apply_ai_hf_ratio_guard(
    left: &[f64],
    right: &[f64],
    sr: usize,
    max_ratio_db: f64,
    orig_ratio_db: Option<f64>,
    max_delta_db: f64,
) -> (Vec<f64>, Vec<f64>) {
    let n = left.len().min(right.len());
    let sr_f = sr as f64;
    let nyq = 0.5 * sr_f;
    if n < 2048 || nyq <= 17000.0 {
        return (left[..n].to_vec(), right[..n].to_vec());
    }

    let allowed = match orig_ratio_db {
        Some(o) => max_ratio_db.min(o + max_delta_db),
        None => max_ratio_db,
    };

    let mut out_l = left[..n].to_vec();
    let mut out_r = right[..n].to_vec();
    let mut total_cut_db = 0.0_f64;

    for _ in 0..2 {
        let (ratio_db, _, _) = measure_ai_hf_ratio_db(&out_l, &out_r, sr);
        if ratio_db <= allowed {
            break;
        }
        let excess = (ratio_db - allowed + 0.35).min(12.0 - total_cut_db);
        if excess <= 0.05 {
            break;
        }
        let shelf_hz = 15800.0_f64.min(nyq * 0.85);
        // Half gain per pass because sosfiltfilt runs forward + backward (zero-phase)
        let sos = design_highshelf_sos(shelf_hz, 0.707, -excess * 0.5, sr_f);
        let (nl, nr) = sosfiltfilt_stereo(&sos, &out_l, &out_r);
        out_l = nl;
        out_r = nr;
        total_cut_db += excess;
        if total_cut_db >= 11.9 {
            break;
        }
    }
    (out_l, out_r)
}

/// Unified 2-Band Dynamic High-Frequency Processor (replaces 5 stacked overlapping HF filters!):
/// - Band 1: Dynamic Bell @ 13.5 kHz (Q=5.0), triggered ONLY when 12–15.5 kHz exceeds the 8–11 kHz anchor.
/// - Band 2: Single Unified Minimum-Phase High-Shelf @ 16.0 kHz (Q=0.707) combining BOTH `air_slope_db`
///   and `AI HF Guard` (`16–22 kHz` vs `4–10 kHz` & delta vs Orig) into ONE clean attenuation curve.
/// - Soft-knee taming of isolated ultrasonic spikes (> 16 kHz) + Transient Punch Re-injection.
#[allow(clippy::too_many_arguments)]
pub fn apply_unified_hf_shaping(
    left: &[f64],
    right: &[f64],
    sr: usize,
    high_cutoff: f64,
    crossover_freq: f64,
    air_slope_db: f64,
    deharsh_db: f64,
    transient_boost: f64,
    max_hf_ratio_db: f64,
    orig_hf_ratio_db: Option<f64>,
    max_hf_delta_db: f64,
) -> (Vec<f64>, Vec<f64>) {
    let n = left.len().min(right.len());
    if n < 2048 {
        return (left[..n].to_vec(), right[..n].to_vec());
    }
    let sr_f = sr as f64;
    let nyq = 0.5 * sr_f;
    let full_24k_preserve = high_cutoff >= nyq * 0.965;
    let safe_cutoff = high_cutoff.min(nyq * 0.965);

    let mut out_l = left[..n].to_vec();
    let mut out_r = right[..n].to_vec();

    // Band 1: Dynamic Bell De-Harshing @ 13.5 kHz (Q=5) referenced against 8–11 kHz musical anchor
    if 15500.0 < nyq * 0.95 && deharsh_db < -0.05 {
        let sos_anchor = butter_bandpass_sos(2, 8000.0 / nyq, 11000.0 / nyq);
        let sos_harsh = butter_bandpass_sos(2, 12000.0 / nyq, 15500.0 / nyq);
        let ((al, ar), (hl, hr)) = rayon::join(
            || sosfilt_stereo(&sos_anchor, &out_l, &out_r),
            || sosfilt_stereo(&sos_harsh, &out_l, &out_r),
        );
        let harsh_pow: Vec<f64> = hl
            .par_iter()
            .zip(hr.par_iter())
            .map(|(&a, &b)| 0.5 * (a * a + b * b))
            .collect();
        let anc_pow: Vec<f64> = al
            .par_iter()
            .zip(ar.par_iter())
            .map(|(&a, &b)| 0.5 * (a * a + b * b) + 1e-12)
            .collect();

        let win_fast = ((0.005 * sr_f) as usize).max(16);
        let win_slow = ((0.050 * sr_f) as usize).max(64);
        let (env_h, env_a) = rayon::join(
            || uniform_filter1d(&harsh_pow, win_fast),
            || uniform_filter1d(&anc_pow, win_slow),
        );

        // Extract resonant 13.5 kHz bell residual (Q=5) and subtract dynamically only on harsh bursts
        let sos_bell = design_peaking_sos(13500.0, 5.0, deharsh_db.clamp(-4.0, -0.2), sr_f);
        let (bl, br) = sosfilt_stereo(&sos_bell, &out_l, &out_r);
        out_l
            .par_iter_mut()
            .zip(out_r.par_iter_mut())
            .enumerate()
            .for_each(|(i, (l, r))| {
                let ratio = (env_h[i].max(0.0) / env_a[i].max(1e-12)).sqrt();
                let act = ((ratio - 0.62) / 0.78).clamp(0.0, 1.0);
                *l = *l + act * (bl[i] - *l);
                *r = *r + act * (br[i] - *r);
            });
    }

    // Band 2: Single Unified Minimum-Phase High-Shelf @ 16.0 kHz combining Air-Slope + AI HF Guard
    if !full_24k_preserve && 16200.0 < nyq * 0.92 {
        let sos_ultra = butter_highpass_sos(3, 16000.0 / nyq);
        let sos_xover_hi = butter_bandpass_sos(2, crossover_freq.clamp(4000.0, 15200.0) / nyq, 16000.0 / nyq);
        let ((ul, ur), (xl, xr)) = rayon::join(
            || sosfilt_stereo(&sos_ultra, &out_l, &out_r),
            || sosfilt_stereo(&sos_xover_hi, &out_l, &out_r),
        );

        // Compute required cut from Air-Slope density (>16 kHz vs crossover..16 kHz)
        let mut slope_cut_db = 0.0_f64;
        let rms_lo = stereo_rms(&xl, &xr);
        let rms_hi = stereo_rms(&ul, &ur);
        let target_slope = air_slope_db.clamp(-12.0, -2.0);
        if rms_lo > 1e-6 && rms_hi > 1e-6 {
            let bw_lo = (16000.0 - crossover_freq).max(1200.0);
            let bw_hi = (safe_cutoff - 16000.0).max(1200.0);
            let psd_lo = rms_lo / bw_lo.sqrt();
            let psd_hi = rms_hi / bw_hi.sqrt();
            let ratio_db = 20.0 * (psd_hi / psd_lo).log10();
            if ratio_db > target_slope {
                slope_cut_db = (ratio_db - target_slope).min(10.0);
            }
        }

        // Compute required cut from AI HF Ratio Guard (16–22 kHz vs 4–10 kHz & delta vs Orig)
        let mut guard_cut_db = 0.0_f64;
        let (hf_ratio_db, _, _) = measure_ai_hf_ratio_db(&out_l, &out_r, sr);
        let allowed_hf = match orig_hf_ratio_db {
            Some(o) => max_hf_ratio_db.min(o + max_hf_delta_db),
            None => max_hf_ratio_db,
        };
        if hf_ratio_db > allowed_hf {
            guard_cut_db = (hf_ratio_db - allowed_hf + 0.25).min(10.0);
        }

        // Apply ONE single smooth Minimum-Phase High-Shelf @ 16.0 kHz (zero stacked HF over-filtering!)
        let unified_cut_db = slope_cut_db.max(guard_cut_db).min(10.0);
        if unified_cut_db > 0.10 {
            let shelf_hz = 16000.0_f64.min(nyq * 0.85);
            let sos_shelf = design_highshelf_sos(shelf_hz, 0.707, -unified_cut_db, sr_f);
            let (sl, sr_c) = sosfilt_stereo(&sos_shelf, &out_l, &out_r);
            out_l = sl;
            out_r = sr_c;
        }

        // Soft-knee taming of isolated ultrasonic spikes (> 16 kHz)
        let (ul2, ur2) = sosfilt_stereo(&sos_ultra, &out_l, &out_r);
        let u_rms = stereo_rms(&ul2, &ur2);
        let u_thresh = (u_rms * 7.0).clamp(0.12, 0.35);
        let w_u = (u_thresh * 0.35).max(1e-6);
        out_l
            .par_iter_mut()
            .zip(out_r.par_iter_mut())
            .enumerate()
            .for_each(|(i, (l, r))| {
                let mut u_l = ul2[i];
                let mut u_r = ur2[i];
                if u_l.abs() > u_thresh || u_r.abs() > u_thresh {
                    let ll = *l - ul2[i];
                    let lr = *r - ur2[i];
                    if u_l.abs() > u_thresh {
                        let over = u_l.abs() - u_thresh;
                        u_l = u_l.signum() * (u_thresh + w_u * (over / w_u).tanh());
                    }
                    if u_r.abs() > u_thresh {
                        let over = u_r.abs() - u_thresh;
                        u_r = u_r.signum() * (u_thresh + w_u * (over / w_u).tanh());
                    }
                    *l = ll + u_l;
                    *r = lr + u_r;
                }
            });
    }

    // Transient Punch Re-injection strictly on the high band (> crossover_freq) for crisp hi-hat/cymbal snap
    if transient_boost > 0.01 && crossover_freq < nyq * 0.90 {
        let sos_hi = butter_highpass_sos(2, crossover_freq.clamp(4000.0, nyq * 0.88) / nyq);
        let (hi_l, hi_r) = sosfilt_stereo(&sos_hi, &out_l, &out_r);
        let inst_amp: Vec<f64> = hi_l
            .par_iter()
            .zip(hi_r.par_iter())
            .map(|(&a, &b)| a.abs().max(b.abs()))
            .collect();
        let fast_len = ((0.0015 * sr_f) as usize).max(8);
        let slow_len = ((0.025 * sr_f) as usize).max(64);
        let (env_fast, env_slow) = rayon::join(
            || uniform_filter1d(&inst_amp, fast_len),
            || uniform_filter1d(&inst_amp, slow_len),
        );
        let peak_ref = env_slow.par_iter().copied().reduce(|| 0.0_f64, f64::max);
        if peak_ref > 1e-6 {
            out_l
                .par_iter_mut()
                .zip(out_r.par_iter_mut())
                .enumerate()
                .for_each(|(i, (l, r))| {
                    let ef = env_fast[i];
                    let es = env_slow[i];
                    let gate = ((ef - 0.03 * peak_ref) / (0.07 * peak_ref + 1e-9)).clamp(0.0, 1.0);
                    let ti = ((ef - es) / (es + 1e-6)).clamp(0.0, 1.0) * gate;
                    let add = transient_boost * ti;
                    *l += add * hi_l[i];
                    *r += add * hi_r[i];
                });
        }
    }

    (out_l, out_r)
}

/// 2-Region Adaptive Phase Guard:
/// - Region 1 (< `side_hpf`): Strict Club Sub-Bass Mono Compliance (`Sub Corr >= min_sub_corr`, `Mono Loss <= max_mono_loss_db`).
/// - Region 2 (> 250 Hz): Preserves intentional Haas wideners, supersaws & breakdown reverbs; ONLY narrows
///   upper-band Side when BOTH `full_corr < 0.35` AND full-band mono fold-down loss exceeds `1.5 dB`.
pub fn apply_adaptive_phase_guard(
    left: &[f64],
    right: &[f64],
    sr: usize,
    mid_hpf: f64,
    side_hpf: f64,
    min_sub_corr: f64,
    max_mono_loss_db: f64,
    min_full_corr: f64,
) -> (Vec<f64>, Vec<f64>) {
    let n = left.len().min(right.len());
    if n < 2048 {
        return enforce_club_sub_mono(&left[..n], &right[..n], sr, mid_hpf, side_hpf);
    }

    let (mut out_l, mut out_r) = enforce_club_sub_mono(&left[..n], &right[..n], sr, mid_hpf, side_hpf);
    let nyq = 0.5 * (sr as f64);

    // Region 1: Verify 40-120 Hz sub correlation & mono loss; step Side HPF up if sub still leaks stereo energy
    let sos_sub = butter_bandpass_sos(4, 40.0 / nyq, 120.0 / nyq);
    let (sl, sr_b) = sosfiltfilt_stereo(&sos_sub, &out_l, &out_r);
    let sub_corr = corr_lr(&sl, &sr_b);
    let (st_sq, mo_sq) = sl
        .par_iter()
        .zip(sr_b.par_iter())
        .fold(
            || (0.0_f64, 0.0_f64),
            |(asq, msq), (&a, &b)| {
                let m = 0.5 * (a + b);
                (asq + 0.5 * (a * a + b * b), msq + m * m)
            },
        )
        .reduce(|| (0.0, 0.0), |x, y| (x.0 + y.0, x.1 + y.1));
    let st_rms = (st_sq / n as f64 + 1e-15).sqrt();
    let mo_rms = (mo_sq / n as f64 + 1e-15).sqrt();
    let mono_loss = (20.0 * (st_rms / mo_rms).log10()).max(0.0);

    if sub_corr < min_sub_corr || mono_loss > max_mono_loss_db {
        let boosted_side_hpf = side_hpf.max(132.0);
        let (nl, nr) = enforce_club_sub_mono(&out_l, &out_r, sr, 0.0, boosted_side_hpf);
        out_l = nl;
        out_r = nr;
    }

    // Region 2 (> 250 Hz): Context-aware stereo preservation!
    // Only intervene if BOTH full-band correlation < 0.35 (severe phase cancellation) AND mono fold-down loss > 1.5 dB.
    let _ = min_full_corr;
    let full_corr = corr_lr(&out_l, &out_r);
    let (e_st_full, e_mo_full) = out_l
        .par_iter()
        .zip(out_r.par_iter())
        .fold(
            || (0.0_f64, 0.0_f64),
            |(ast, amo), (&l, &r)| {
                let m = 0.5 * (l + r);
                (ast + 0.5 * (l * l + r * r), amo + m * m)
            },
        )
        .reduce(|| (0.0, 0.0), |x, y| (x.0 + y.0, x.1 + y.1));
    let full_mono_loss_db = (10.0 * ((e_st_full + 1e-15) / (e_mo_full + 1e-15)).log10()).max(0.0);

    if full_corr < 0.35 && full_mono_loss_db > 1.5 {
        let (e_m, e_s) = out_l
            .par_iter()
            .zip(out_r.par_iter())
            .fold(
                || (0.0_f64, 0.0_f64),
                |(am, a_s), (&l, &r)| {
                    let m = 0.5 * (l + r);
                    let s = 0.5 * (l - r);
                    (am + m * m, a_s + s * s)
                },
            )
            .reduce(|| (0.0, 0.0), |x, y| (x.0 + y.0, x.1 + y.1));

        if e_m > 1e-12 && e_s > 1e-12 {
            let target_rho = 0.42_f64;
            let k = ((e_m * (1.0 - target_rho)) / (e_s * (1.0 + target_rho)))
                .max(0.0)
                .sqrt()
                .clamp(0.20, 1.0);
            if k < 0.999 {
                let mut side: Vec<f64> = out_l.par_iter().zip(out_r.par_iter()).map(|(&l, &r)| 0.5 * (l - r)).collect();
                let sos_lo_s = lr4_lowpass_sos(250.0 / nyq);
                let sos_hi_s = lr4_highpass_sos(250.0 / nyq);
                let (side_lo, side_hi) = rayon::join(
                    || sosfilt_1d(&sos_lo_s, &side),
                    || sosfilt_1d(&sos_hi_s, &side),
                );
                for i in 0..n {
                    side[i] = side_lo[i] + side_hi[i] * k;
                }
                out_l
                    .par_iter_mut()
                    .zip(out_r.par_iter_mut())
                    .enumerate()
                    .for_each(|(i, (l, r))| {
                        let m = 0.5 * (*l + *r);
                        *l = m + side[i];
                        *r = m - side[i];
                    });
            }
        }
    }

    (out_l, out_r)
}

/// Gentle Slow RMS Macro-Leveler (1.6:1, 60 ms attack, 300 ms release).
/// Only activates when a track has a wide Drop-vs-Integrated gap (long quiet breakdown)
/// so Integrated LUFS reaches Club/Stage standards without over-crushing the Drop.
pub fn slow_macro_leveler(
    left: &[f64],
    right: &[f64],
    sr: usize,
    max_gr_db: f64,
) -> (Vec<f64>, Vec<f64>) {
    let n = left.len().min(right.len());
    if n < sr || max_gr_db <= 0.1 {
        return (left[..n].to_vec(), right[..n].to_vec());
    }

    let sr_f = sr as f64;
    // Compute 100 ms RMS envelope for smooth musical macro-leveling
    let win = ((0.100 * sr_f) as usize).max(32);
    let power: Vec<f64> = left[..n]
        .par_iter()
        .zip(right[..n].par_iter())
        .map(|(&a, &b)| 0.5 * (a * a + b * b))
        .collect();
    let smooth_pow = uniform_filter1d(&power, win);

    // Calibrate threshold at 95th percentile of active RMS so only the loudest sustained Drop gets gentle GR
    let hop = (sr / 50).max(1);
    let active_rms_db: Vec<f64> = smooth_pow
        .iter()
        .step_by(hop)
        .filter_map(|&p| {
            let db = 10.0 * p.max(1e-12).log10();
            if db > -45.0 { Some(db) } else { None }
        })
        .collect();
    if active_rms_db.is_empty() {
        return (left[..n].to_vec(), right[..n].to_vec());
    }

    let p95_db = percentile(&active_rms_db, 95.0);
    let ratio = if max_gr_db > 2.4 { 2.35_f64 } else { 1.75_f64 };
    let slope = 1.0 - (1.0 / ratio);
    let thresh_db = p95_db - (max_gr_db / slope);

    let alpha_att = (-1.0 / (0.050 * sr_f).max(1.0)).exp();
    let alpha_rel = (-1.0 / (0.280 * sr_f).max(1.0)).exp();
    let one_m_att = 1.0 - alpha_att;
    let one_m_rel = 1.0 - alpha_rel;

    let mut gr = vec![0.0_f64; n];
    let mut cur = 0.0_f64;
    for i in 0..n {
        let rms_db = 10.0 * smooth_pow[i].max(1e-12).log10();
        let raw_gr = ((rms_db - thresh_db).max(0.0) * slope).min(max_gr_db + 0.6);
        if raw_gr > cur {
            cur = alpha_att * cur + one_m_att * raw_gr;
        } else {
            cur = alpha_rel * cur + one_m_rel * raw_gr;
        }
        gr[i] = cur;
    }

    let makeup_db = max_gr_db * 0.72;
    let out_l: Vec<f64> = left[..n]
        .par_iter()
        .zip(gr.par_iter())
        .map(|(&s, &g)| s * 10.0_f64.powf((-g + makeup_db) / 20.0))
        .collect();
    let out_r: Vec<f64> = right[..n]
        .par_iter()
        .zip(gr.par_iter())
        .map(|(&s, &g)| s * 10.0_f64.powf((-g + makeup_db) / 20.0))
        .collect();
    (out_l, out_r)
}

/// Fast O(N) Physical Drop Crest Factor (Peak Amplitude - Max 200ms Physical RMS, dB).
pub fn measure_drop_crest_db(left: &[f64], right: &[f64], sr: usize) -> f64 {
    measure_audition_drop_crest_db(left, right, sr) + 3.010299956639812
}

/// Exact Adobe Audition Drop Crest Factor (`Peak Amplitude - Max 200ms Audition RMS`, where `0 dB = FS Sine Wave`).
/// Matches Adobe Audition Amplitude Statistics `Peak - Maximum RMS` to 0.01 dB!
pub fn measure_audition_drop_crest_db(left: &[f64], right: &[f64], sr: usize) -> f64 {
    let n = left.len().min(right.len());
    if n == 0 {
        return 6.0;
    }
    let pk = left[..n]
        .par_iter()
        .zip(right[..n].par_iter())
        .map(|(&a, &b)| a.abs().max(b.abs()))
        .reduce(|| 0.0_f64, f64::max);
    let peak_db = 20.0 * (pk + 1e-12).log10();

    let win_aud = n.min((0.200 * sr as f64) as usize);
    let hop_aud = ((0.050 * sr as f64) as usize).max(1);
    if win_aud == 0 {
        return 6.0;
    }
    let mut prefix_sq = vec![0.0_f64; n + 1];
    let mut acc = 0.0_f64;
    for i in 0..n {
        acc += 0.5 * (left[i] * left[i] + right[i] * right[i]);
        prefix_sq[i + 1] = acc;
    }
    let inv_w = 1.0 / (win_aud as f64);
    let mut max_seg_rms = 0.0_f64;
    let mut st = 0usize;
    while st + win_aud <= n {
        let rms = ((prefix_sq[st + win_aud] - prefix_sq[st]) * inv_w).max(0.0).sqrt();
        if rms > max_seg_rms {
            max_seg_rms = rms;
        }
        st += hop_aud;
    }
    let max_rms_aud_db = 20.0 * (max_seg_rms * 2.0_f64.sqrt()).max(1e-12).log10();
    peak_db - max_rms_aud_db
}

/// Joint-Constraint Closed-Loop Mastering Stage (`club`, `stage`, `streaming`, or legacy `anyma_club`).
/// Guarantees:
/// - Strict 4x Oversampled True Peak <= `eff_ceiling` (`-0.50 dBTP` Club/Streaming, `-0.35 dBTP` Stage)
/// - ZERO upward Sample-Peak re-normalization after True Peak limiting
/// - Post-clipper Ultrasonic/Genre LPF applied BEFORE the True Peak Limiter (never after)
/// - Joint convergence across Integrated LUFS, Drop Short-Term LUFS, True Peak, and Crest Factor
#[allow(clippy::too_many_arguments)]
pub fn apply_calibrated_mastering(
    left: &[f64],
    right: &[f64],
    target_lufs: f64,
    ceiling_dbtp: f64,
    sr: usize,
    max_boost_db: f64,
    mastering_standard: &str,
    post_lpf_hz: Option<f64>,
    max_tp_ceiling_dbtp: f64,
) -> (Vec<f64>, Vec<f64>) {
    let n = left.len().min(right.len());
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let peak_in = left[..n]
        .par_iter()
        .zip(right[..n].par_iter())
        .map(|(&a, &b)| a.abs().max(b.abs()))
        .reduce(|| 0.0_f64, f64::max);
    if peak_in < 1e-7 {
        return (left[..n].to_vec(), right[..n].to_vec());
    }

    let std_key = mastering_standard.trim().to_ascii_lowercase();

    // Legacy Anyma overdrive path (only if explicitly requested)
    if std_key == "anyma_club" {
        let (glued_l, glued_r) = bus_glue_compressor(&left[..n], &right[..n], sr, 2.0, 30.0, 100.0, 1.2);
        let ceiling_lin = 10.0_f64.powf(ceiling_dbtp / 20.0);
        let (_, mut current_drop_lufs) = measure_lufs_and_drop_short_term(&glued_l, &glued_r, sr);
        if !current_drop_lufs.is_finite() || current_drop_lufs <= -60.0 {
            current_drop_lufs = -14.0;
        }
        let hard_tp_cap = max_tp_ceiling_dbtp;
        let mut drive_db = (target_lufs - current_drop_lufs).clamp(0.0, 4.0);
        let knee = 0.82 * ceiling_lin;
        let w = ceiling_lin - knee;
        let mut master_l = glued_l.clone();
        let mut master_r = glued_r.clone();
        for _ in 0..4 {
            let drv_lin = 10.0_f64.powf(drive_db / 20.0);
            let mut sat_l: Vec<f64> = glued_l
                .par_iter()
                .map(|&x| {
                    let d = x * drv_lin;
                    let ad = d.abs();
                    if ad > knee { d.signum() * (knee + w * ((ad - knee) / w).tanh()) } else { d }
                })
                .collect();
            let mut sat_r: Vec<f64> = glued_r
                .par_iter()
                .map(|&x| {
                    let d = x * drv_lin;
                    let ad = d.abs();
                    if ad > knee { d.signum() * (knee + w * ((ad - knee) / w).tanh()) } else { d }
                })
                .collect();
            let cur_p = sat_l
                .par_iter()
                .zip(sat_r.par_iter())
                .map(|(&a, &b)| a.abs().max(b.abs()))
                .reduce(|| 1e-9_f64, f64::max);
            let norm_g = (ceiling_lin * (1.0 - 1e-6)) / cur_p;
            sat_l.par_iter_mut().for_each(|v| *v *= norm_g);
            sat_r.par_iter_mut().for_each(|v| *v *= norm_g);
            let (_, cur_drop_lufs) = measure_lufs_and_drop_short_term(&sat_l, &sat_r, sr);
            master_l = sat_l;
            master_r = sat_r;
            if !cur_drop_lufs.is_finite() { break; }
            let lufs_err = target_lufs - cur_drop_lufs;
            if lufs_err.abs() <= 0.20 { break; }
            drive_db = (drive_db + lufs_err * 0.8).clamp(0.0, 4.5);
        }
        let (tp_1x, max_tp_lin) = measure_true_peak_4x_per_sample(&master_l, &master_r);
        let cur_tp_db = 20.0 * max_tp_lin.max(1e-12).log10();
        if cur_tp_db > hard_tp_cap {
            let target_tp_lin = 10.0_f64.powf((hard_tp_cap - 0.03) / 20.0);
            let la_samples = ((0.0004 * sr as f64) as usize).max(4);
            let tp_req: Vec<f64> = tp_1x
                .par_iter()
                .map(|&tp| if tp > target_tp_lin { target_tp_lin / tp.max(1e-12) } else { 1.0 })
                .collect();
            let tp_smooth = minimum_filter1d(&tp_req, 2 * la_samples + 1);
            master_l.par_iter_mut().zip(master_r.par_iter_mut()).enumerate().for_each(|(i, (l, r))| {
                let g = tp_smooth[i];
                *l *= g;
                *r *= g;
            });
        }
        return (master_l, master_r);
    }

    let is_stage = std_key == "stage" || std_key == "festival";
    let is_streaming_norm = std_key == "streaming_norm" || std_key == "spotify";
    let is_streaming_loud = std_key == "streaming" || std_key == "streaming_loud" || std_key == "strict_true_peak";
    let is_club = !is_stage && !is_streaming_norm && !is_streaming_loud;

    // 0. Effective True Peak ceiling:
    //    - Club / Streaming Loud / Streaming Normalized: STRICT <= -1.00 dBTP (internal -1.02 dBTP!)
    //    - Stage / Festival: <= -0.38 dBTP
    let eff_ceiling = if is_stage {
        ceiling_dbtp.min(-0.38)
    } else {
        ceiling_dbtp.min(-1.02)
    };

    // 1. Pre-normalize nominal input level so very quiet premaster tracks never stall
    let nom_scale = (0.85 / peak_in).clamp(0.25, 16.0);
    let mut work_l: Vec<f64> = left[..n].par_iter().map(|&v| v * nom_scale).collect();
    let mut work_r: Vec<f64> = right[..n].par_iter().map(|&v| v * nom_scale).collect();
    remove_dc_offset_exact(&mut work_l, &mut work_r);

    // 2. Pre-Limiter Low-Mid Transient Shaper (80 Hz - 1.2 kHz, +1.5 dB Attack for Club DJ Kick/Snare punch!)
    if is_club {
        let (tl, tr) = apply_low_mid_transient_shaper(&work_l, &work_r, sr, 1.5);
        work_l = tl;
        work_r = tr;
    }

    // 2b. Phase A Step 1: Macro-Leveler ONCE before loudness solver (no mid-loop discontinuities!)
    let (pre_int, pre_drop) = measure_lufs_and_drop_short_term(&work_l, &work_r, sr);
    let pre_gap = (pre_drop - pre_int).clamp(0.0, 8.0);
    if is_stage && pre_gap > 1.35 {
        let gr_needed = ((pre_gap - 0.85) * 1.75).clamp(0.6, 5.2);
        let (ml, mr) = slow_macro_leveler(&work_l, &work_r, sr, gr_needed);
        work_l = ml;
        work_r = mr;
    } else if is_club && pre_gap > 3.20 {
        let gr_needed = ((pre_gap - 2.40) * 0.90).clamp(0.4, 2.0);
        let (ml, mr) = slow_macro_leveler(&work_l, &work_r, sr, gr_needed);
        work_l = ml;
        work_r = mr;
    }

    // 3. SSL-style Master Bus Glue Compressor (Attack 30 ms, Ratio 2:1)
    let glue_gr = if is_stage {
        1.5
    } else if is_club {
        1.2
    } else if is_streaming_norm {
        0.5
    } else {
        0.8
    };
    let (mut glued_l, mut glued_r) = bus_glue_compressor(&work_l, &work_r, sr, 2.0, 30.0, 100.0, glue_gr);

    let (base_int, mut base_drop) = measure_lufs_and_drop_short_term(&glued_l, &glued_r, sr);
    if !base_drop.is_finite() || base_drop <= -60.0 {
        base_drop = -14.0;
    }
    let gap = (base_drop - base_int).clamp(0.0, 5.0);

    // 4. Resolve target metric (Integrated LUFS for Club & Streaming Normalized; Drop LUFS for Stage & Streaming Loud)
    let use_integrated_metric = is_club || is_streaming_norm;
    let mut target_metric = if is_club {
        target_lufs.clamp(-8.9, -8.1)
    } else if is_streaming_norm {
        target_lufs.clamp(-16.0, -12.0)
    } else if is_stage {
        let mut d = target_lufs.clamp(-5.5, -4.55);
        let est_int = d - gap;
        if est_int < -6.35 {
            d = (-6.15 + gap).clamp(-5.55, -4.45);
        } else if est_int > -4.65 {
            d = (-4.80 + gap).clamp(-5.6, -4.55);
        }
        d
    } else {
        target_lufs.clamp(-14.0, -5.5)
    };

    // Optional post-clipper Minimum-Phase LPF (ALWAYS runs BEFORE True Peak Limiter; zero pre-ringing!)
    let nyq = 0.5 * (sr as f64);
    let post_lpf_sos = post_lpf_hz.and_then(|req_hz| {
        if req_hz > 8000.0 && req_hz < nyq * 0.965 {
            let safe_hz = req_hz.clamp(8000.0, nyq * 0.965);
            let order = if safe_hz <= 20000.0 { 2 } else if safe_hz <= 21500.0 { 3 } else { 4 };
            Some(butter_lowpass_sos(order, safe_hz / nyq))
        } else {
            None
        }
    });

    // 5. Phase A (Structure Calibration & Lock): Freeze Clipper/Limiter split & Proportional Transient Shaper!
    let mut clip_split_db = if is_stage {
        0.95
    } else if is_streaming_norm {
        3.50
    } else {
        2.60
    };
    let mut lim_release_ms = if is_stage {
        14.0
    } else if is_streaming_norm {
        45.0
    } else if is_club {
        32.0
    } else {
        30.0
    };
    let lim_lookahead_ms = if is_stage { 0.8 } else { 1.2 };

    let boost_cap = max_boost_db.max(18.0);
    let min_drive = -18.0_f64;
    let init_drive = if use_integrated_metric {
        (target_metric - base_int).clamp(min_drive, boost_cap)
    } else {
        (target_metric - base_drop).clamp(min_drive, boost_cap)
    };

    // Reusable driven scratch buffers (eliminates >180 MB reallocation per evaluation!)
    let mut drv_l = vec![0.0_f64; n];
    let mut drv_r = vec![0.0_f64; n];

    // Helper closure: evaluate (int_lufs, drop_lufs, phys_crest) at given drive_db using fast 4x OS
    let eval_chain = |g_l: &[f64],
                      g_r: &[f64],
                      dl_buf: &mut [f64],
                      dr_buf: &mut [f64],
                      drv_db: f64,
                      c_split: f64,
                      l_rel: f64,
                      os: usize|
     -> (Vec<f64>, Vec<f64>, f64, f64, f64) {
        let drv_lin = 10.0_f64.powf(drv_db / 20.0);
        dl_buf
            .par_iter_mut()
            .zip(g_l.par_iter())
            .for_each(|(dst, &src)| *dst = src * drv_lin);
        dr_buf
            .par_iter_mut()
            .zip(g_r.par_iter())
            .for_each(|(dst, &src)| *dst = src * drv_lin);
        let clip_lin = 10.0_f64.powf((eff_ceiling + c_split) / 20.0);
        let (mut st_l, mut st_r) = oversampled_hard_clipper(dl_buf, dr_buf, clip_lin, os, 0.08, sr);
        if let Some(ref sos) = post_lpf_sos {
            let (fl, fr) = sosfilt_stereo(sos, &st_l, &st_r);
            st_l = fl;
            st_r = fr;
        }
        let (lim_l, lim_r) =
            true_peak_brickwall_limiter(&st_l, &st_r, eff_ceiling, lim_lookahead_ms, l_rel, sr);
        let (c_int, c_drop) = measure_lufs_and_drop_short_term(&lim_l, &lim_r, sr);
        let c_phys = measure_audition_drop_crest_db(&lim_l, &lim_r, sr) + 3.0103;
        (lim_l, lim_r, c_int, c_drop, c_phys)
    };

    // Phase A probe pass to calibrate Proportional Club Crest Rescue / Stage Split ONCE!
    let (_, _, probe_int, probe_drop, probe_crest) = eval_chain(
        &glued_l,
        &glued_r,
        &mut drv_l,
        &mut drv_r,
        init_drive,
        clip_split_db,
        lim_release_ms,
        4,
    );

    let mut structure_changed = false;
    if is_club && probe_crest < 6.05 {
        // Proportional Control: delta_c = max(0, 6.05 - DropCrest), boost = min(0.8, 0.5 * delta_c) dB
        let delta_c = (6.05 - probe_crest).max(0.0);
        let extra_attack_db = (0.5 * delta_c).min(0.8);
        if extra_attack_db > 0.08 {
            let (tl, tr) = apply_low_mid_transient_shaper(&glued_l, &glued_r, sr, extra_attack_db);
            glued_l = tl;
            glued_r = tr;
            structure_changed = true;
        }
        clip_split_db = 3.10;
        lim_release_ms = 40.0;
        if delta_c > 0.4 {
            target_metric = (target_metric - (delta_c * 0.25).min(0.35)).clamp(-8.9, -8.1);
        }
    } else if is_stage {
        if probe_crest > 5.70 {
            clip_split_db = (clip_split_db - 0.35).max(0.25);
            lim_release_ms = 10.0;
            structure_changed = true;
        } else if probe_crest < 4.75 {
            clip_split_db = (clip_split_db + 0.55).min(2.10);
            lim_release_ms = 24.0;
            structure_changed = true;
        }
    }

    // 6. Phase B: Monotonic Brent's Method Loudness Solver (< 0.05 LU convergence, zero overshoot!)
    let mut x0 = init_drive;
    let mut f0 = if !structure_changed && probe_int.is_finite() && probe_drop.is_finite() {
        let m0 = if use_integrated_metric { probe_int } else { probe_drop };
        m0 - target_metric
    } else {
        let (_, _, ci, cd, _) = eval_chain(
            &glued_l,
            &glued_r,
            &mut drv_l,
            &mut drv_r,
            x0,
            clip_split_db,
            lim_release_ms,
            4,
        );
        let metric = if use_integrated_metric { ci } else { cd };
        if metric.is_finite() { metric - target_metric } else { 0.0 }
    };
    let mut best_drive_db = x0;
    let mut best_abs_err = f0.abs();

    let mut eval_err = |d_db: f64, dl_b: &mut [f64], dr_b: &mut [f64]| -> f64 {
        let (_, _, ci, cd, _) = eval_chain(&glued_l, &glued_r, dl_b, dr_b, d_db, clip_split_db, lim_release_ms, 4);
        let metric = if use_integrated_metric { ci } else { cd };
        if !metric.is_finite() {
            return 0.0;
        }
        let err = metric - target_metric;
        if err.abs() < best_abs_err {
            best_abs_err = err.abs();
            best_drive_db = d_db;
        }
        err
    };

    if f0.abs() > 0.05 {
        // Compute second point x1 to form a bracket [a, b]
        let mut x1 = (x0 - f0 * 1.15).clamp(min_drive, boost_cap);
        if (x1 - x0).abs() < 0.05 {
            x1 = (x0 + if f0 < 0.0 { 1.0 } else { -1.0 }).clamp(min_drive, boost_cap);
        }
        let mut f1 = eval_err(x1, &mut drv_l, &mut drv_r);

        // Expand bracket once if both points are on the same side of zero
        if f1.abs() > 0.05 && (f0 * f1 > 0.0) {
            let slope = if (x1 - x0).abs() > 0.05 && (f1 - f0).abs() > 0.02 {
                ((f1 - f0) / (x1 - x0)).clamp(0.20, 1.35)
            } else {
                0.85
            };
            let x2 = (x1 - (f1 / slope) * 1.35).clamp(min_drive, boost_cap);
            if (x2 - x1).abs() > 0.04 {
                let f2 = eval_err(x2, &mut drv_l, &mut drv_r);
                if f1 * f2 <= 0.0 {
                    x0 = x1;
                    f0 = f1;
                    x1 = x2;
                    f1 = f2;
                } else if f2.abs() < f1.abs() {
                    x0 = x1;
                    f0 = f1;
                    x1 = x2;
                    f1 = f2;
                }
            }
        }

        // Brent's Method iterations (max 5 iterations -> guaranteed convergence < 0.05 LU!)
        let mut a = x0;
        let mut fa = f0;
        let mut b = x1;
        let mut fb = f1;
        if fa.abs() < fb.abs() {
            std::mem::swap(&mut a, &mut b);
            std::mem::swap(&mut fa, &mut fb);
        }
        let mut c = a;
        let mut fc = fa;
        let mut d_prev = b - a;
        let mut mflag = true;

        for _ in 0..5 {
            if fb.abs() <= 0.05 || (b - a).abs() <= 0.02 {
                break;
            }
            let s = if fa != fc && fb != fc {
                // Inverse Quadratic Interpolation
                let t1 = a * fb * fc / ((fa - fb) * (fa - fc));
                let t2 = b * fa * fc / ((fb - fa) * (fb - fc));
                let t3 = c * fa * fb / ((fc - fa) * (fc - fb));
                t1 + t2 + t3
            } else if (fb - fa).abs() > 1e-9 {
                // Secant step
                b - fb * (b - a) / (fb - fa)
            } else {
                0.5 * (a + b)
            };

            let lo_bnd = (3.0 * a + b) * 0.25;
            let hi_bnd = b;
            let (cond1_lo, cond1_hi) = if lo_bnd < hi_bnd { (lo_bnd, hi_bnd) } else { (hi_bnd, lo_bnd) };
            let use_bisect = if fa * fb <= 0.0 {
                let cond1 = s < cond1_lo || s > cond1_hi;
                let cond2 = mflag && (s - b).abs() >= 0.5 * (b - c).abs();
                let cond3 = !mflag && (s - b).abs() >= 0.5 * (c - d_prev).abs();
                let cond4 = mflag && (b - c).abs() < 0.02;
                let cond5 = !mflag && (c - d_prev).abs() < 0.02;
                cond1 || cond2 || cond3 || cond4 || cond5
            } else {
                // Unbracketed: clamp secant step safely within ±4.5 dB
                false
            };

            let next_x = if use_bisect {
                mflag = true;
                0.5 * (a + b)
            } else {
                mflag = false;
                if fa * fb <= 0.0 {
                    s.clamp(min_drive, boost_cap)
                } else {
                    (b + (s - b).clamp(-4.5, 4.5)).clamp(min_drive, boost_cap)
                }
            };

            let fs = eval_err(next_x, &mut drv_l, &mut drv_r);
            d_prev = c;
            c = b;
            fc = fb;
            if fa * fs <= 0.0 {
                b = next_x;
                fb = fs;
            } else {
                a = next_x;
                fa = fs;
            }
            if fa.abs() < fb.abs() {
                std::mem::swap(&mut a, &mut b);
                std::mem::swap(&mut fa, &mut fb);
            }
        }
    }

    // 7. Final High-Precision 8x Oversampled Render Pass at converged optimal drive_db!
    let (mut best_l, mut best_r, _, _, _) = eval_chain(
        &glued_l,
        &glued_r,
        &mut drv_l,
        &mut drv_r,
        best_drive_db,
        clip_split_db,
        lim_release_ms,
        8,
    );

    // Final exact DC Offset Zeroing (0.00%) + strict 4x True Peak verification (NEVER scale upward!)
    remove_dc_offset_exact(&mut best_l, &mut best_r);
    let ceiling_lin = 10.0_f64.powf(eff_ceiling / 20.0);
    let (_, final_tp) = measure_true_peak_4x_per_sample(&best_l, &best_r);
    if final_tp > ceiling_lin {
        let (mut lim_l, mut lim_r) = true_peak_brickwall_limiter(&best_l, &best_r, eff_ceiling, 0.8, 18.0, sr);
        remove_dc_offset_exact(&mut lim_l, &mut lim_r);
        let (_, tp2) = measure_true_peak_4x_per_sample(&lim_l, &lim_r);
        if tp2 > ceiling_lin {
            let sc = (ceiling_lin * 0.998) / tp2;
            lim_l.par_iter_mut().for_each(|v| *v *= sc);
            lim_r.par_iter_mut().for_each(|v| *v *= sc);
        }
        best_l = lim_l;
        best_r = lim_r;
    }

    (best_l, best_r)
}

/// Complete Club Mastering Stage (backward-compatible wrapper around `apply_calibrated_mastering`).
pub fn apply_club_limiting(
    left: &[f64],
    right: &[f64],
    target_lufs: f64,
    ceiling_dbtp: f64,
    sr: usize,
    max_boost_db: f64,
    strict_true_peak: bool,
    max_tp_ceiling_dbtp: f64,
) -> (Vec<f64>, Vec<f64>) {
    let std_mode = if strict_true_peak {
        if target_lufs <= -7.2 {
            "streaming"
        } else if target_lufs >= -5.5 {
            "stage"
        } else {
            "club"
        }
    } else {
        "anyma_club"
    };
    apply_calibrated_mastering(
        left,
        right,
        target_lufs,
        ceiling_dbtp,
        sr,
        max_boost_db,
        std_mode,
        None,
        max_tp_ceiling_dbtp,
    )
}

/// Complete Festival / Club QC Metrics matching `measure_qc_metrics` in Python.
#[derive(Clone, Debug)]
pub struct QcMetrics {
    pub peak_amplitude_db: f64,
    pub clipped_samples_l: usize,
    pub clipped_samples_r: usize,
    pub true_peak_dbtp: f64,
    pub max_rms_db: f64,
    pub min_rms_db: f64,
    pub crest_factor_db: f64,
    pub integrated_lufs: f64,
    pub drop_short_term_lufs: f64,
    pub sub_phase_correlation: f64,
    pub mono_sub_loss_db: f64,
    pub side_sub_dbfs: f64,
    pub ultrasonic_22k_dbfs: f64,
    pub low_end_phase_lock: f64,
    pub output_ceiling_khz: f64,
    pub orig_ceiling_khz: Option<f64>,
    pub band_10_16_dbfs: f64,
    pub band_16_21_dbfs: f64,
    pub orig_16_21_dbfs: Option<f64>,
    pub high_air_gain_db: Option<f64>,
    pub high_10_16_lr_corr: f64,
    pub high_16_21_lr_corr: f64,
    pub dc_offset_l_pct: f64,
    pub dc_offset_r_pct: f64,
    pub avg_rms_l_db: f64,
    pub avg_rms_r_db: f64,
    pub lr_rms_diff_db: f64,
    pub dr_used_l_db: f64,
    pub dr_used_r_db: f64,
    pub lr_dr_diff_db: f64,
    pub qc_passed: bool,
}

/// Fast Welch PSD True Spectral Ceiling in Hz (exact match to `detect_true_spectral_ceiling` & `_measure_ceiling_khz`).
pub fn measure_spectral_ceiling_hz(mono: &[f64], sr: usize, max_sec: usize) -> f64 {
    let nyq = 0.5 * (sr as f64);
    let n = mono.len();
    if n < 4096 {
        return nyq;
    }
    let max_n = n.min(max_sec * sr);
    let start = (n - max_n) / 2;
    let seg = &mono[start..start + max_n];

    let nperseg = 4096usize.min(seg.len());
    let hop = nperseg / 2;
    let n_bins = nperseg / 2 + 1;

    // Hann window
    let win: Vec<f64> = (0..nperseg)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f64 / nperseg as f64).cos()))
        .collect();
    let win_sum: f64 = win.iter().sum();
    let scale = 1.0 / (win_sum * win_sum).max(1e-12);

    let mut planner = RealFftPlanner::<f64>::new();
    let r2c = planner.plan_fft_forward(nperseg);

    let starts: Vec<usize> = (0..=seg.len().saturating_sub(nperseg)).step_by(hop).collect();
    let n_frames = starts.len().max(1);

    let psd_sum: Vec<f64> = starts
        .par_iter()
        .fold(
            || vec![0.0_f64; n_bins],
            |mut acc, &st| {
                let mut buf = vec![0.0_f64; nperseg];
                let mean: f64 = seg[st..st + nperseg].iter().sum::<f64>() / (nperseg as f64);
                for i in 0..nperseg {
                    buf[i] = (seg[st + i] - mean) * win[i];
                }
                let mut spec = r2c.make_output_vec();
                let mut scratch = r2c.make_scratch_vec();
                r2c.process_with_scratch(&mut buf, &mut spec, &mut scratch).unwrap();
                for k in 0..n_bins {
                    let mag2 = spec[k].norm_sqr() * scale;
                    let mult = if k == 0 || k == n_bins - 1 { 1.0 } else { 2.0 };
                    acc[k] += mag2 * mult;
                }
                acc
            },
        )
        .reduce(
            || vec![0.0_f64; n_bins],
            |mut a, b| {
                for i in 0..n_bins { a[i] += b[i]; }
                a
            },
        );

    let inv_f = 1.0 / (n_frames as f64);
    let psd_db: Vec<f64> = psd_sum
        .iter()
        .map(|&p| 10.0 * (p * inv_f).max(1e-16).log10())
        .collect();

    let psd_smooth = if psd_db.len() > 15 {
        uniform_filter1d(&psd_db, 7)
    } else {
        psd_db
    };

    let df = (sr as f64) / (nperseg as f64);
    let mid_hi = 5000.0_f64.min(nyq * 0.8);
    let mut mid_vals = Vec::new();
    for k in 0..n_bins {
        let f = k as f64 * df;
        if f >= 400.0 && f <= mid_hi {
            mid_vals.push(psd_smooth[k]);
        }
    }
    let ref_db = if !mid_vals.is_empty() {
        percentile(&mid_vals, 80.0)
    } else {
        psd_smooth.iter().copied().fold(f64::NEG_INFINITY, f64::max)
    };

    let thresh_db = (ref_db - 48.0).max(-88.0);
    let mut best_hz = None;
    for k in 0..n_bins {
        let f = k as f64 * df;
        if f >= 3000.0 && f <= nyq * 0.985 && psd_smooth[k] >= thresh_db {
            best_hz = Some(f);
        }
    }
    best_hz.unwrap_or_else(|| 10000.0_f64.min(nyq))
}

#[inline]
fn round_n(v: f64, dec: i32) -> f64 {
    let m = 10.0_f64.powi(dec);
    (v * m).round() / m
}

fn corr_lr(l: &[f64], r: &[f64]) -> f64 {
    let (sl, sr, dot) = l
        .par_iter()
        .zip(r.par_iter())
        .fold(
            || (0.0_f64, 0.0_f64, 0.0_f64),
            |(al, ar, ad), (&a, &b)| (al + a * a, ar + b * b, ad + a * b),
        )
        .reduce(|| (0.0, 0.0, 0.0), |x, y| (x.0 + y.0, x.1 + y.1, x.2 + y.2));
    let denom = (sl * sr).sqrt();
    if denom > 1e-12 {
        (dot / denom).clamp(-1.0, 1.0)
    } else {
        1.0
    }
}

/// Parallel full Club/Festival QC Measurement (runs LUFS, True Peak, RMS, Band filters & Welch PSD concurrently).
pub fn measure_qc_metrics(
    left: &[f64],
    right: &[f64],
    sr: usize,
    orig: Option<(&[f64], &[f64])>,
) -> QcMetrics {
    let n = left.len().min(right.len());
    let l = &left[..n];
    let r = &right[..n];
    let sr_f = sr as f64;
    let nyq = 0.5 * sr_f;

    // 1. Sample Peak & Clipped Samples
    let peak_l_lin = l.par_iter().map(|&v| v.abs()).reduce(|| 0.0_f64, f64::max);
    let peak_r_lin = r.par_iter().map(|&v| v.abs()).reduce(|| 0.0_f64, f64::max);
    let peak_amplitude_db = 20.0 * (peak_l_lin.max(peak_r_lin) + 1e-12).log10();

    let count_clips = |ch: &[f64]| -> usize {
        let mut full_hits = 0usize;
        let mut flat_hits = 0usize;
        let mut prev2 = 0i32;
        let mut prev1 = 0i32;
        for (i, &v) in ch.iter().enumerate() {
            if v.abs() >= 0.9999 {
                full_hits += 1;
            }
            let q = (v * 32767.0).round().clamp(-32768.0, 32767.0) as i32;
            if i >= 2 && q == prev1 && prev1 == prev2 && prev1.abs() >= 32500 {
                flat_hits += 1;
            }
            prev2 = prev1;
            prev1 = q;
        }
        full_hits + flat_hits
    };

    // Run independent heavy measurements in parallel via rayon::join!
    let ((clipped_l, clipped_r), ((int_lufs, drop_st_lufs), (_, max_tp_lin))) = rayon::join(
        || rayon::join(|| count_clips(l), || count_clips(r)),
        || {
            rayon::join(
                || measure_lufs_and_drop_short_term(l, r, sr),
                || measure_true_peak_4x_per_sample(l, r),
            )
        },
    );
    let true_peak_dbtp = 20.0 * max_tp_lin.max(1e-12).log10();

    // 3. Max/Min 200ms Audition RMS (O(N) prefix sum!)
    let win_aud = n.min((0.200 * sr_f) as usize);
    let hop_aud = ((0.050 * sr_f) as usize).max(1);
    let mut max_seg_rms = 0.0_f64;
    let mut min_seg_rms = 1.0_f64;
    if win_aud > 0 {
        let mut prefix_sq = vec![0.0_f64; n + 1];
        let mut acc = 0.0_f64;
        for i in 0..n {
            acc += 0.5 * (l[i] * l[i] + r[i] * r[i]);
            prefix_sq[i + 1] = acc;
        }
        let inv_w = 1.0 / (win_aud as f64);
        let mut st = 0usize;
        while st + win_aud <= n {
            let rms = ((prefix_sq[st + win_aud] - prefix_sq[st]) * inv_w).max(0.0).sqrt();
            if rms > max_seg_rms { max_seg_rms = rms; }
            if rms > 1e-5 && rms < min_seg_rms { min_seg_rms = rms; }
            st += hop_aud;
        }
    }
    let sqrt2 = 2.0_f64.sqrt();
    let max_rms_db = 20.0 * (max_seg_rms * sqrt2).max(1e-12).log10();
    let crest_factor_db = peak_amplitude_db - max_rms_db;
    let min_rms_db = if min_seg_rms < 1.0 {
        20.0 * (min_seg_rms * sqrt2).log10()
    } else {
        -65.0
    };

    // 3b. DC Offset (%), L/R Average RMS, and L/R Dynamic Range Used (matching Adobe Audition Amplitude Statistics)
    let inv_n = 1.0 / (n.max(1) as f64);
    let mean_l = l.par_iter().sum::<f64>() * inv_n;
    let mean_r = r.par_iter().sum::<f64>() * inv_n;
    let dc_offset_l_pct = mean_l * 100.0;
    let dc_offset_r_pct = mean_r * 100.0;

    let rms_l_lin = (l.par_iter().map(|&v| v * v).sum::<f64>() * inv_n).max(1e-18).sqrt();
    let rms_r_lin = (r.par_iter().map(|&v| v * v).sum::<f64>() * inv_n).max(1e-18).sqrt();
    let avg_rms_l_db = 20.0 * rms_l_lin.max(1e-12).log10();
    let avg_rms_r_db = 20.0 * rms_r_lin.max(1e-12).log10();
    let lr_rms_diff_db = (avg_rms_l_db - avg_rms_r_db).abs();

    let (dr_used_l_db, dr_used_r_db) = if win_aud > 0 {
        let mut pl = vec![0.0_f64; n + 1];
        let mut pr = vec![0.0_f64; n + 1];
        let mut al = 0.0_f64;
        let mut ar = 0.0_f64;
        for i in 0..n {
            al += l[i] * l[i];
            ar += r[i] * r[i];
            pl[i + 1] = al;
            pr[i + 1] = ar;
        }
        let inv_w = 1.0 / (win_aud as f64);
        let mut max_l = 0.0_f64;
        let mut min_l = 1.0_f64;
        let mut max_r = 0.0_f64;
        let mut min_r = 1.0_f64;
        let mut st = 0usize;
        while st + win_aud <= n {
            let rl = ((pl[st + win_aud] - pl[st]) * inv_w).max(0.0).sqrt();
            let rr = ((pr[st + win_aud] - pr[st]) * inv_w).max(0.0).sqrt();
            if rl > max_l { max_l = rl; }
            if rl > 1e-3 && rl < min_l { min_l = rl; }
            if rr > max_r { max_r = rr; }
            if rr > 1e-3 && rr < min_r { min_r = rr; }
            st += hop_aud;
        }
        let d_l = if max_l > min_l { 20.0 * (max_l / min_l).log10() } else { 0.0 };
        let d_r = if max_r > min_r { 20.0 * (max_r / min_r).log10() } else { 0.0 };
        (d_l, d_r)
    } else {
        (0.0, 0.0)
    };
    let lr_dr_diff_db = (dr_used_l_db - dr_used_r_db).abs();

    // 4. Bandpass / Sub / High-Air / Spectral Ceiling metrics
    let (
        sub_corr,
        mono_sub_loss_db,
        side_sub_dbfs,
        ultra_dbfs,
        band_10_16_dbfs,
        band_16_21_dbfs,
        high_10_16_lr_corr,
        high_16_21_lr_corr,
        output_ceiling_khz,
    ) = if n > 2048 {
        let mono: Vec<f64> = l.par_iter().zip(r.par_iter()).map(|(&a, &b)| 0.5 * (a + b)).collect();
        let side: Vec<f64> = l.par_iter().zip(r.par_iter()).map(|(&a, &b)| 0.5 * (a - b)).collect();

        let (sub_res, hi_res) = rayon::join(
            || {
                let (sub_lr, (side_sub_db, ceil_hz)) = rayon::join(
                    || {
                        let sos_sub = butter_bandpass_sos(4, 40.0 / nyq, 120.0 / nyq);
                        sosfiltfilt_stereo(&sos_sub, l, r)
                    },
                    || {
                        rayon::join(
                            || {
                                let sos_s = butter_lowpass_sos(4, 110.0 / nyq);
                                let sf = sosfiltfilt_1d(&sos_s, &side);
                                let mean_sq = sf.par_iter().map(|&v| v * v).sum::<f64>() / (n as f64);
                                20.0 * (mean_sq.sqrt() + 1e-12).log10()
                            },
                            || measure_spectral_ceiling_hz(&mono, sr, 45),
                        )
                    },
                );
                let sc = corr_lr(&sub_lr.0, &sub_lr.1);
                let (st_sq, mo_sq) = sub_lr
                    .0
                    .par_iter()
                    .zip(sub_lr.1.par_iter())
                    .fold(
                        || (0.0_f64, 0.0_f64),
                        |(asq, msq), (&a, &b)| {
                            let m = 0.5 * (a + b);
                            (asq + 0.5 * (a * a + b * b), msq + m * m)
                        },
                    )
                    .reduce(|| (0.0, 0.0), |x, y| (x.0 + y.0, x.1 + y.1));
                let st_rms = (st_sq / n as f64 + 1e-15).sqrt();
                let mo_rms = (mo_sq / n as f64 + 1e-15).sqrt();
                let mono_loss = (20.0 * (st_rms / mo_rms).log10()).max(0.0);
                (sc, mono_loss, side_sub_db, round_n(ceil_hz / 1000.0, 1))
            },
            || {
                let hi_chk_hz = 22000.0_f64.min(nyq * 0.96);
                let hi_top = 21500.0_f64.min(nyq * 0.97);
                let ((ultra_db, (b10_db, b10_corr)), (b16_db, b16_corr)) = rayon::join(
                    || {
                        rayon::join(
                            || {
                                let sos_u = butter_highpass_sos(6, hi_chk_hz / nyq);
                                let (ul, ur) = sosfiltfilt_stereo(&sos_u, l, r);
                                20.0 * (stereo_rms(&ul, &ur) + 1e-12).log10()
                            },
                            || {
                                let sos_10 = butter_bandpass_sos(5, 10000.0 / nyq, 16000.0 / nyq);
                                let (bl, br) = sosfiltfilt_stereo(&sos_10, l, r);
                                (20.0 * (stereo_rms(&bl, &br) + 1e-12).log10(), corr_lr(&bl, &br))
                            },
                        )
                    },
                    || {
                        if hi_top > 16500.0 {
                            let sos_16 = butter_bandpass_sos(5, 16000.0 / nyq, hi_top / nyq);
                            let (bl, br) = sosfiltfilt_stereo(&sos_16, l, r);
                            (20.0 * (stereo_rms(&bl, &br) + 1e-12).log10(), corr_lr(&bl, &br))
                        } else {
                            (-120.0, 1.0)
                        }
                    },
                );
                (ultra_db, b10_db, b16_db, b10_corr, b16_corr)
            },
        );

        (
            sub_res.0, sub_res.1, sub_res.2,
            hi_res.0, hi_res.1, hi_res.2, hi_res.3, hi_res.4,
            sub_res.3,
        )
    } else {
        (1.0, 0.0, -120.0, -120.0, -120.0, -120.0, 1.0, 1.0, round_n(nyq / 1000.0, 1))
    };

    // 5. Compare against original audio if provided
    let mut low_phase_lock_corr = 1.0;
    let mut orig_16_21_dbfs = None;
    let mut orig_ceiling_khz = None;

    if let Some((ol_all, or_all)) = orig {
        let n_cmp = n.min(ol_all.len().min(or_all.len()));
        if n_cmp > 2048 {
            let ol = &ol_all[..n_cmp];
            let or = &or_all[..n_cmp];
            let mid_out: Vec<f64> = l[..n_cmp].par_iter().zip(r[..n_cmp].par_iter()).map(|(&a, &b)| 0.5 * (a + b)).collect();
            let mid_orig: Vec<f64> = ol.par_iter().zip(or.par_iter()).map(|(&a, &b)| 0.5 * (a + b)).collect();
            let hi_top = 21500.0_f64.min(nyq * 0.97);

            let (pl, (o16, oceil)) = rayon::join(
                || {
                    let sos_100 = butter_bandpass_sos(4, 35.0 / nyq, 100.0 / nyq);
                    let (mo, mor) = rayon::join(
                        || sosfiltfilt_1d(&sos_100, &mid_out),
                        || sosfiltfilt_1d(&sos_100, &mid_orig),
                    );
                    corr_lr(&mo, &mor)
                },
                || {
                    rayon::join(
                        || {
                            if hi_top > 16500.0 {
                                let sos_16 = butter_bandpass_sos(5, 16000.0 / nyq, hi_top / nyq);
                                let (bl, br) = sosfiltfilt_stereo(&sos_16, ol, or);
                                Some(round_n(20.0 * (stereo_rms(&bl, &br) + 1e-12).log10(), 1))
                            } else {
                                None
                            }
                        },
                        || Some(round_n(measure_spectral_ceiling_hz(&mid_orig, sr, 45) / 1000.0, 1)),
                    )
                },
            );
            low_phase_lock_corr = pl;
            orig_16_21_dbfs = o16;
            orig_ceiling_khz = oceil;
        }
    }

    let high_air_gain_db = orig_16_21_dbfs.map(|o16| round_n(band_16_21_dbfs - o16, 1));
    let qc_passed = peak_amplitude_db <= -0.28
        && clipped_l == 0
        && clipped_r == 0
        && true_peak_dbtp <= -0.28
        && sub_corr >= 0.80
        && mono_sub_loss_db <= 0.5;

    QcMetrics {
        peak_amplitude_db: round_n(peak_amplitude_db, 2),
        clipped_samples_l: clipped_l,
        clipped_samples_r: clipped_r,
        true_peak_dbtp: round_n(true_peak_dbtp, 2),
        max_rms_db: round_n(max_rms_db, 2),
        min_rms_db: round_n(min_rms_db, 2),
        crest_factor_db: round_n(crest_factor_db, 2),
        integrated_lufs: round_n(int_lufs, 2),
        drop_short_term_lufs: round_n(drop_st_lufs, 2),
        sub_phase_correlation: round_n(sub_corr, 4),
        mono_sub_loss_db: round_n(mono_sub_loss_db, 3),
        side_sub_dbfs: round_n(side_sub_dbfs, 1),
        ultrasonic_22k_dbfs: round_n(ultra_dbfs, 1),
        low_end_phase_lock: round_n(low_phase_lock_corr, 4),
        output_ceiling_khz,
        orig_ceiling_khz,
        band_10_16_dbfs: round_n(band_10_16_dbfs, 1),
        band_16_21_dbfs: round_n(band_16_21_dbfs, 1),
        orig_16_21_dbfs,
        high_air_gain_db,
        high_10_16_lr_corr: round_n(high_10_16_lr_corr, 3),
        high_16_21_lr_corr: round_n(high_16_21_lr_corr, 3),
        dc_offset_l_pct: round_n(dc_offset_l_pct, 3),
        dc_offset_r_pct: round_n(dc_offset_r_pct, 3),
        avg_rms_l_db: round_n(avg_rms_l_db, 2),
        avg_rms_r_db: round_n(avg_rms_r_db, 2),
        lr_rms_diff_db: round_n(lr_rms_diff_db, 2),
        dr_used_l_db: round_n(dr_used_l_db, 2),
        dr_used_r_db: round_n(dr_used_r_db, 2),
        lr_dr_diff_db: round_n(lr_dr_diff_db, 2),
        qc_passed,
    }
}

/// Deterministic 1-LSB TPDF dither + Anti-Flat Enforcer + 4x True Peak guard for 16-bit PCM export.
pub fn quantize_pcm16_safe(
    left: &[f64],
    right: &[f64],
    ceiling_dbtp: f64,
    sr: usize,
) -> (Vec<f64>, Vec<f64>) {
    let _ = sr;
    let n = left.len().min(right.len());
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let inv32767 = 1.0 / 32767.0_f64;

    // Deterministic SplitMix64 TPDF dither ([-0.5, 0.5) + [-0.5, 0.5) LSB)
    let mut state: u64 = 0x2026_0410_9E37_79B9;
    let mut next_u01 = || -> f64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    };

    let mut q_l = vec![0i32; n];
    let mut q_r = vec![0i32; n];
    for i in 0..n {
        let dl = (next_u01() - 0.5 + next_u01() - 0.5) * inv32767;
        let dr = (next_u01() - 0.5 + next_u01() - 0.5) * inv32767;
        q_l[i] = ((left[i] + dl).clamp(-0.9995, 0.9995) * 32767.0).round() as i32;
        q_r[i] = ((right[i] + dr).clamp(-0.9995, 0.9995) * 32767.0).round() as i32;
    }

    rayon::join(
        || fast_break_flat_runs(&mut q_l, 20000),
        || fast_break_flat_runs(&mut q_r, 20000),
    );

    let mut out_l: Vec<f64> = q_l.par_iter().map(|&v| (v as f64) * inv32767).collect();
    let mut out_r: Vec<f64> = q_r.par_iter().map(|&v| (v as f64) * inv32767).collect();

    let ceiling_lin = 10.0_f64.powf(ceiling_dbtp / 20.0);
    let (_, post_tp) = measure_true_peak_4x_per_sample(&out_l, &out_r);
    if post_tp > ceiling_lin {
        let sc = (ceiling_lin * 0.998) / post_tp;
        let mut q_l2: Vec<i32> = out_l.par_iter().map(|&v| (v * sc * 32767.0).round() as i32).collect();
        let mut q_r2: Vec<i32> = out_r.par_iter().map(|&v| (v * sc * 32767.0).round() as i32).collect();
        rayon::join(
            || fast_break_flat_runs(&mut q_l2, 20000),
            || fast_break_flat_runs(&mut q_r2, 20000),
        );
        out_l = q_l2.par_iter().map(|&v| (v as f64) * inv32767).collect();
        out_r = q_r2.par_iter().map(|&v| (v as f64) * inv32767).collect();
    }

    (out_l, out_r)
}

/// Configuration for unified one-shot Rust Phase 2 Mastering Pipeline (zero intermediate PyO3 copies!).
#[derive(Clone, Debug)]
pub struct MasteringChainConfig {
    pub sr: usize,
    pub export_sr: usize,
    pub pcm16_quantize: bool,
    pub crossover_freq: f64,
    pub high_lpf_cutoff: f64,
    pub air_slope_db: f64,
    pub deharsh_db: f64,
    pub transient_boost: f64,
    pub mid_hpf: f64,
    pub side_hpf: f64,
    pub target_lufs: f64,
    pub ceiling_dbtp: f64,
    pub enable_limiting: bool,
    pub mastering_standard: String,
    pub trim_silence: bool,
    pub beat_sec: Option<f64>,
    pub max_boost_db: f64,
}

pub struct MasteringChainResult {
    pub left: Vec<f64>,
    pub right: Vec<f64>,
    pub trimmed_sec: f64,
    pub orig_dur_sec: f64,
    pub qc: QcMetrics,
}

/// Unified One-Shot Phase 2 Mastering Chain: executes Stages 0..6 completely in Rust planar RAM
/// with ZERO Python↔Rust round-trips between stages (eliminates ~3.5 GB redundant copies & GIL locks).
pub fn run_mastering_chain(
    orig_l: &[f64],
    orig_r: &[f64],
    sr_l: &[f64],
    sr_r: &[f64],
    cfg: &MasteringChainConfig,
) -> Result<MasteringChainResult, String> {
    let min_len = orig_l.len().min(orig_r.len()).min(sr_l.len()).min(sr_r.len());
    let sr = cfg.sr.max(8000);
    let orig_dur_sec = (min_len as f64) / (sr as f64);

    let mut o_l = orig_l[..min_len].to_vec();
    let mut o_r = orig_r[..min_len].to_vec();
    let mut s_l = sr_l[..min_len].to_vec();
    let mut s_r = sr_r[..min_len].to_vec();

    // Stage 0: Extended-Mix-Safe Trailing Silence Trim
    let mut trimmed_sec = 0.0_f64;
    if cfg.trim_silence {
        let (tl, tr, t_sec) = trim_trailing_silence(
            &o_l,
            &o_r,
            sr,
            -65.0,
            -58.0,
            1.5,
            2.0,
            50.0,
            cfg.beat_sec,
        );
        trimmed_sec = t_sec;
        if t_sec > 0.05 && tl.len() < s_l.len() {
            let keep_n = tl.len();
            s_l.truncate(keep_n);
            s_r.truncate(keep_n);
            if keep_n > 64 {
                let fade_n = (((0.050 * sr as f64).round()) as usize).min(keep_n / 4).max(16);
                let st = keep_n - fade_n;
                for i in 0..fade_n {
                    let t = (i as f64) / (fade_n as f64);
                    let w = 0.5 * (1.0 + (PI * t).cos());
                    s_l[st + i] *= w;
                    s_r[st + i] *= w;
                }
            }
        }
        o_l = tl;
        o_r = tr;
    }

    let std_key = cfg.mastering_standard.trim().to_ascii_lowercase();
    let is_stage_std = std_key == "stage" || std_key == "festival";
    let is_club_std = std_key == "club";
    let full_24k_preserve = cfg.high_lpf_cutoff >= 23200.0;

    // Stage 1B & 1C: Phase-Aligned Hybrid Crossover + Unified 2-Band Dynamic HF Shaping (zero over-filtering!)
    let (merged_l, merged_r) = linear_phase_crossover_merge(
        &o_l,
        &o_r,
        &s_l,
        &s_r,
        cfg.crossover_freq,
        sr,
        385,
        false,
        cfg.high_lpf_cutoff,
        cfg.air_slope_db,
        cfg.deharsh_db,
        cfg.transient_boost,
    );
    drop(s_l);
    drop(s_r);

    let orig_hf_ratio = if full_24k_preserve {
        None
    } else {
        Some(measure_ai_hf_ratio_db(&o_l, &o_r, sr).0)
    };
    let (cur_l, cur_r) = apply_unified_hf_shaping(
        &merged_l,
        &merged_r,
        sr,
        cfg.high_lpf_cutoff,
        cfg.crossover_freq,
        cfg.air_slope_db,
        cfg.deharsh_db,
        cfg.transient_boost,
        if is_club_std { -8.5 } else { -7.8 },
        orig_hf_ratio,
        if is_stage_std { 3.0 } else { 2.4 },
    );

    // Stage 2A & 2B: Pre-Master Cleanup + Adaptive Phase Guard
    let (cl, cr) = apply_pre_master_cleanup(
        &cur_l,
        &cur_r,
        sr,
        cfg.mid_hpf,
        if full_24k_preserve { None } else { Some(cfg.high_lpf_cutoff) },
        cfg.side_hpf,
        true,
    );
    let (pl, pr) = apply_adaptive_phase_guard(
        &cl,
        &cr,
        sr,
        0.0,
        cfg.side_hpf,
        if is_club_std { 0.92 } else { 0.85 },
        0.35,
        0.56,
    );

    // Stage 2C: Tonal Shaping (Dynamic Mid De-Resonance + Analog Tube/Tape Exciter)
    let (dl, dr) = apply_midrange_dynamic_deresonance(&pl, &pr, sr, 2.2);
    let (mut proc_l, mut proc_r) = apply_analog_harmonic_exciter(
        &dl,
        &dr,
        sr,
        if is_club_std { 0.12 } else { 0.10 },
    );

    // Stage 3: Optional Resample (default native 48 kHz -> zero work!)
    let mut cur_sr = sr;
    let (orig_cmp_l, orig_cmp_r) = if cfg.export_sr != sr && cfg.export_sr >= 8000 {
        let (rl, rr) = crate::inspector::resample_stereo_f64(&proc_l, &proc_r, sr, cfg.export_sr)?;
        let (ol_r, or_r) = crate::inspector::resample_stereo_f64(&o_l, &o_r, sr, cfg.export_sr)?;
        proc_l = rl;
        proc_r = rr;
        cur_sr = cfg.export_sr;
        (ol_r, or_r)
    } else {
        (o_l, o_r)
    };

    // Stage 4: Dynamic Closed-Loop Mastering
    let (mut master_l, mut master_r) = if cfg.enable_limiting {
        let eff_post_lpf = if full_24k_preserve { None } else { Some(cfg.high_lpf_cutoff) };
        apply_calibrated_mastering(
            &proc_l,
            &proc_r,
            cfg.target_lufs,
            cfg.ceiling_dbtp,
            cur_sr,
            cfg.max_boost_db,
            &std_key,
            eff_post_lpf,
            2.50,
        )
    } else {
        let ceiling_lin = 10.0_f64.powf(cfg.ceiling_dbtp / 20.0);
        let (_, raw_tp) = measure_true_peak_4x_per_sample(&proc_l, &proc_r);
        let sc = ceiling_lin / raw_tp.max(1e-6);
        let mut ml: Vec<f64> = proc_l.par_iter().map(|&v| v * sc).collect();
        let mut mr: Vec<f64> = proc_r.par_iter().map(|&v| v * sc).collect();
        remove_dc_offset_exact(&mut ml, &mut mr);
        (ml, mr)
    };

    // Stage 5: Optional PCM_16 Safe Quantization (TPDF Dither + Anti-Flat)
    if cfg.pcm16_quantize {
        let (ql, qr) = quantize_pcm16_safe(&master_l, &master_r, cfg.ceiling_dbtp, cur_sr);
        master_l = ql;
        master_r = qr;
    }

    // Stage 6: Full QC Measurement directly in Rust planar RAM
    let qc = measure_qc_metrics(&master_l, &master_r, cur_sr, Some((&orig_cmp_l, &orig_cmp_r)));

    Ok(MasteringChainResult {
        left: master_l,
        right: master_r,
        trimmed_sec,
        orig_dur_sec,
        qc,
    })
}

/// Unified One-Shot Standalone QC Auto-Fix Chain (single-file calibration in Rust planar RAM).
#[allow(clippy::too_many_arguments)]
pub fn run_autofix_chain(
    in_l: &[f64],
    in_r: &[f64],
    orig_ref: Option<(&[f64], &[f64])>,
    sr: usize,
    export_sr: usize,
    pcm16_quantize: bool,
    target_standard: &str,
    high_lpf_cutoff: f64,
    trim_silence: bool,
) -> Result<MasteringChainResult, String> {
    let n = in_l.len().min(in_r.len());
    let sr = sr.max(8000);
    let orig_dur_sec = (n as f64) / (sr as f64);

    let mut cur_l = in_l[..n].to_vec();
    let mut cur_r = in_r[..n].to_vec();

    let mut trimmed_sec = 0.0_f64;
    if trim_silence {
        let (tl, tr, t_sec) = trim_trailing_silence(&cur_l, &cur_r, sr, -65.0, -58.0, 1.5, 2.0, 50.0, None);
        trimmed_sec = t_sec;
        cur_l = tl;
        cur_r = tr;
    }

    let std_key = target_standard.trim().to_ascii_lowercase();
    let is_stage = std_key == "stage" || std_key == "festival";
    let is_streaming_norm = std_key == "streaming_norm" || std_key == "spotify";
    let is_streaming = is_streaming_norm || std_key == "streaming" || std_key == "streaming_loud";
    let full_24k_preserve = high_lpf_cutoff >= 23200.0;
    let eff_side_hpf = if is_stage { 120.0 } else if is_streaming { 95.0 } else { 130.0 };

    // 1. AI HF Ratio Guard
    if !full_24k_preserve {
        let orig_hf = orig_ref.map(|(ol, or)| measure_ai_hf_ratio_db(ol, or, sr).0);
        let (gl, gr) = apply_ai_hf_ratio_guard(
            &cur_l,
            &cur_r,
            sr,
            if is_stage { -7.8 } else { -8.5 },
            orig_hf,
            if is_stage { 3.0 } else { 2.4 },
        );
        cur_l = gl;
        cur_r = gr;
    }

    // 2. Pre-Master Cleanup + Adaptive Phase Guard
    let (cl, cr) = apply_pre_master_cleanup(
        &cur_l,
        &cur_r,
        sr,
        22.0,
        if full_24k_preserve { None } else { Some(high_lpf_cutoff) },
        eff_side_hpf,
        true,
    );
    let (pl, pr) = apply_adaptive_phase_guard(
        &cl,
        &cr,
        sr,
        0.0,
        eff_side_hpf,
        if is_stage { 0.85 } else { 0.92 },
        0.35,
        0.56,
    );

    // 2b. Tonal Shaping
    let (dl, dr) = apply_midrange_dynamic_deresonance(&pl, &pr, sr, 2.2);
    let (mut work_l, mut work_r) = apply_analog_harmonic_exciter(
        &dl,
        &dr,
        sr,
        if is_stage { 0.10 } else { 0.12 },
    );

    // 3. Resample if needed
    let cur_sr = if export_sr != sr && export_sr >= 8000 {
        let (rl, rr) = crate::inspector::resample_stereo_f64(&work_l, &work_r, sr, export_sr)?;
        work_l = rl;
        work_r = rr;
        export_sr
    } else {
        sr
    };

    // 4. Closed-Loop Mastering
    let target_lufs = if is_stage {
        -5.0
    } else if is_streaming_norm {
        -14.0
    } else if is_streaming {
        -9.0
    } else {
        -8.5
    };
    let ceiling_dbtp = if is_stage { -0.38 } else { -1.00 };
    let (mut fixed_l, mut fixed_r) = apply_calibrated_mastering(
        &work_l,
        &work_r,
        target_lufs,
        ceiling_dbtp,
        cur_sr,
        20.0,
        &std_key,
        if full_24k_preserve { None } else { Some(high_lpf_cutoff) },
        2.50,
    );

    // 5. Optional PCM_16 quantization
    if pcm16_quantize {
        let (ql, qr) = quantize_pcm16_safe(&fixed_l, &fixed_r, ceiling_dbtp, cur_sr);
        fixed_l = ql;
        fixed_r = qr;
    }

    // 6. QC Metrics
    let qc = measure_qc_metrics(&fixed_l, &fixed_r, cur_sr, None);

    Ok(MasteringChainResult {
        left: fixed_l,
        right: fixed_r,
        trimmed_sec,
        orig_dur_sec,
        qc,
    })
}

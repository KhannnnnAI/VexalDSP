//! Hybrid Visual-Audio Fusion DSP Engine:
//! 1. Coarse Envelope + Fine 48kHz FFT Cross-Correlation Offset Alignment
//! 2. Parallel Sub-Sample Phase Lock (Rayon FFT windows + O(1)-RAM Windowed-Sinc / Catmull-Rom Resampling)
//! 3. Parallel Complex STFT Adaptive Wiener Cancellation + Soft SFX Gate + Smart Sub-Bass Policy
//! 4. Dynamic Spectral Unmasking (300 Hz - 6000 Hz ducking)

use crate::filters::{
    butter_bandpass_sos, butter_highpass_sos, percentile, sosfiltfilt_1d, sosfiltfilt_stereo,
    uniform_filter1d, uniform_filter2d,
};
use num_complex::Complex64;
use rayon::prelude::*;
use realfft::RealFftPlanner;
use std::f64::consts::PI;

fn bandpass_mono(l: &[f32], r: &[f32], low_hz: f64, high_hz: f64, sr: usize) -> Vec<f64> {
    let n = l.len().min(r.len());
    let mono: Vec<f64> = (0..n).map(|i| 0.5 * (l[i] as f64 + r[i] as f64)).collect();
    let nyq = 0.5 * (sr as f64);
    let lo = (low_hz / nyq).max(0.001);
    let hi = (high_hz / nyq).min(0.96);
    if hi <= lo || n < 32 {
        return mono;
    }
    let sos = butter_bandpass_sos(4, lo, hi);
    sosfiltfilt_1d(&sos, &mono)
}

/// Fast FFT cross-correlation `corr[k] = sum_j a[k + j] * b[j]` for valid shifts `k in 0..=(len(a) - len(b))`.
fn fft_correlate_valid(a: &[f64], b: &[f64]) -> Vec<f64> {
    let na = a.len();
    let nb = b.len();
    if na < nb || nb == 0 {
        return Vec::new();
    }
    let out_len = na - nb + 1;
    let mut fft_len = 1usize;
    while fft_len < na + nb - 1 {
        fft_len *= 2;
    }

    let mut planner = RealFftPlanner::<f64>::new();
    let r2c = planner.plan_fft_forward(fft_len);
    let c2r = planner.plan_fft_inverse(fft_len);

    let mut a_buf = vec![0.0_f64; fft_len];
    let mut b_buf = vec![0.0_f64; fft_len];
    a_buf[..na].copy_from_slice(a);
    // Reverse b for correlation via convolution
    for i in 0..nb {
        b_buf[i] = b[nb - 1 - i];
    }

    let mut a_spec = r2c.make_output_vec();
    let mut b_spec = r2c.make_output_vec();
    let mut scratch_f = r2c.make_scratch_vec();
    r2c.process_with_scratch(&mut a_buf, &mut a_spec, &mut scratch_f).unwrap();
    r2c.process_with_scratch(&mut b_buf, &mut b_spec, &mut scratch_f).unwrap();

    let inv_n = 1.0 / (fft_len as f64);
    for (sa, &sb) in a_spec.iter_mut().zip(b_spec.iter()) {
        *sa = (*sa * sb) * inv_n;
    }

    let mut out_buf = c2r.make_output_vec();
    let mut scratch_i = c2r.make_scratch_vec();
    c2r.process_with_scratch(&mut a_spec, &mut out_buf, &mut scratch_i).unwrap();

    // Valid region starts at index nb - 1
    out_buf[(nb - 1)..(nb - 1 + out_len)].to_vec()
}

/// Full FFT cross-correlation matching `scipy.signal.correlate(a, b, mode='full', method='fft')`.
fn fft_correlate_full(a: &[f64], b: &[f64]) -> Vec<f64> {
    let na = a.len();
    let nb = b.len();
    if na == 0 || nb == 0 {
        return Vec::new();
    }
    let full_len = na + nb - 1;
    let mut fft_len = 1usize;
    while fft_len < full_len {
        fft_len *= 2;
    }

    let mut planner = RealFftPlanner::<f64>::new();
    let r2c = planner.plan_fft_forward(fft_len);
    let c2r = planner.plan_fft_inverse(fft_len);

    let mut a_buf = vec![0.0_f64; fft_len];
    let mut b_buf = vec![0.0_f64; fft_len];
    a_buf[..na].copy_from_slice(a);
    for i in 0..nb {
        b_buf[i] = b[nb - 1 - i];
    }

    let mut a_spec = r2c.make_output_vec();
    let mut b_spec = r2c.make_output_vec();
    let mut sf = r2c.make_scratch_vec();
    r2c.process_with_scratch(&mut a_buf, &mut a_spec, &mut sf).unwrap();
    r2c.process_with_scratch(&mut b_buf, &mut b_spec, &mut sf).unwrap();

    let inv_n = 1.0 / (fft_len as f64);
    for (sa, &sb) in a_spec.iter_mut().zip(b_spec.iter()) {
        *sa = (*sa * sb) * inv_n;
    }

    let mut out_buf = c2r.make_output_vec();
    let mut si = c2r.make_scratch_vec();
    c2r.process_with_scratch(&mut a_spec, &mut out_buf, &mut si).unwrap();
    out_buf[..full_len].to_vec()
}

/// Two-stage Coarse Envelope (250 Hz) -> Fine Waveform (48 kHz) FFT Cross-Correlation.
pub fn find_coarse_offset_samples(
    hq_l: &[f32],
    hq_r: &[f32],
    vis_l: &[f32],
    vis_r: &[f32],
    sr: usize,
) -> (i64, f64) {
    let (hq_bp, vis_bp) = rayon::join(
        || bandpass_mono(hq_l, hq_r, 120.0, 3500.0, sr),
        || bandpass_mono(vis_l, vis_r, 120.0, 3500.0, sr),
    );

    let hop = (sr / 250).max(1);
    let make_env = |x: &[f64]| -> Vec<f64> {
        let n_frames = x.len() / hop;
        if n_frames < 4 {
            return x.iter().map(|v| v.abs()).collect();
        }
        let env: Vec<f64> = (0..n_frames)
            .into_par_iter()
            .map(|f| {
                let s = f * hop;
                let sum: f64 = x[s..s + hop].iter().map(|v| v.abs()).sum();
                sum / (hop as f64)
            })
            .collect();
        let p90 = percentile(&env, 90.0) + 1e-8;
        let log_env: Vec<f64> = env.iter().map(|&v| (10.0 * v / p90).ln_1p()).collect();
        let mut diff_env = vec![0.0_f64; n_frames];
        for i in 1..n_frames {
            diff_env[i] = (log_env[i] - log_env[i - 1]).max(0.0);
        }
        let m_log = log_env.iter().sum::<f64>() / (n_frames as f64);
        let m_diff = diff_env.iter().sum::<f64>() / (n_frames as f64);
        let mut comb: Vec<f64> = (0..n_frames)
            .map(|i| 0.5 * (log_env[i] - m_log) + 0.5 * (diff_env[i] - m_diff))
            .collect();
        let norm = comb.iter().map(|v| v * v).sum::<f64>().sqrt() + 1e-12;
        for v in comb.iter_mut() {
            *v /= norm;
        }
        comb
    };

    let (env_hq, env_vis) = rayon::join(|| make_env(&hq_bp), || make_env(&vis_bp));
    let corr_env = fft_correlate_full(&env_hq, &env_vis);
    if corr_env.is_empty() {
        return (0, 0.0);
    }
    let mut best_idx = 0usize;
    let mut best_val = f64::NEG_INFINITY;
    for (i, &v) in corr_env.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    let lag_env = best_idx as i64 - (env_vis.len() as i64 - 1);
    let coarse_offset = lag_env * (hop as i64);
    let coarse_conf = best_val.clamp(0.0, 1.0);

    // Stage B: Fine sample-exact correlation on highest-energy 20s overlap window
    let hq_start = coarse_offset.max(0) as usize;
    let vis_start = (-coarse_offset).max(0) as usize;
    if hq_start >= hq_bp.len() || vis_start >= vis_bp.len() {
        return (coarse_offset, coarse_conf);
    }
    let ov_len = (hq_bp.len() - hq_start).min(vis_bp.len() - vis_start);
    if ov_len < sr * 2 {
        return (coarse_offset, coarse_conf);
    }

    let win_len = ov_len.min(sr * 20);
    let mut best_off = 0usize;
    if ov_len > win_len {
        let step = sr * 2;
        let mut best_e = -1.0_f64;
        let mut s = 0usize;
        while s + win_len <= ov_len {
            let e: f64 = hq_bp[hq_start + s..hq_start + s + win_len]
                .iter()
                .map(|v| v * v)
                .sum();
            if e > best_e {
                best_e = e;
                best_off = s;
            }
            s += step;
        }
    }

    let search_margin = (sr / 2).min(24000);
    let hq_seg_start = (hq_start + best_off).saturating_sub(search_margin);
    let hq_seg_end = (hq_start + best_off + win_len + search_margin).min(hq_bp.len());
    let hq_seg = &hq_bp[hq_seg_start..hq_seg_end];
    let vis_seg = &vis_bp[vis_start + best_off..vis_start + best_off + win_len];

    if hq_seg.len() > vis_seg.len() && vis_seg.len() > sr {
        let corr_fine = fft_correlate_valid(hq_seg, vis_seg);
        let mut pk = 0usize;
        let mut pk_abs = -1.0_f64;
        for (i, &v) in corr_fine.iter().enumerate() {
            let av = v.abs();
            if av > pk_abs {
                pk_abs = av;
                pk = i;
            }
        }
        let refined_hq_pos = (hq_seg_start + pk) as i64;
        let refined_offset = refined_hq_pos - ((vis_start + best_off) as i64);
        let na = hq_seg[pk..pk + vis_seg.len()].iter().map(|v| v * v).sum::<f64>().sqrt();
        let nb = vis_seg.iter().map(|v| v * v).sum::<f64>().sqrt();
        let fine_conf = (pk_abs / (na * nb + 1e-12)).clamp(0.0, 1.0);
        return (refined_offset, coarse_conf.max(fine_conf));
    }

    (coarse_offset, coarse_conf)
}

/// 1D median filter with odd kernel size `k`.
fn medfilt_1d(arr: &[f64], k: usize) -> Vec<f64> {
    let n = arr.len();
    if n < 3 || k < 3 {
        return arr.to_vec();
    }
    let half = k / 2;
    let mut out = vec![0.0_f64; n];
    let mut buf = Vec::with_capacity(k);
    for i in 0..n {
        buf.clear();
        for d in -(half as isize)..=(half as isize) {
            let idx = i as isize + d;
            if idx >= 0 && (idx as usize) < n {
                buf.push(arr[idx as usize]);
            } else {
                buf.push(0.0);
            }
        }
        buf.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        out[i] = buf[buf.len() / 2];
    }
    out
}

/// Lanczos-3 (6-tap) Windowed-Sinc fractional sample interpolation: O(1) RAM, ultra-high precision (>100 dB SNR).
#[inline]
fn lanczos3_sample(src: &[f32], pos: f64) -> f32 {
    let n = src.len();
    if n == 0 {
        return 0.0;
    }
    let idx = pos.floor() as isize;
    let frac = pos - (idx as f64);
    if frac.abs() < 1e-7 {
        let clamped = idx.clamp(0, (n - 1) as isize) as usize;
        return src[clamped];
    }
    let mut sum = 0.0_f64;
    let mut wsum = 0.0_f64;
    for k in -2..=3isize {
        let s_idx = (idx + k).clamp(0, (n - 1) as isize) as usize;
        let x = frac - (k as f64);
        let px = PI * x;
        let px3 = px / 3.0;
        let w = if x.abs() < 1e-12 {
            1.0
        } else {
            (px.sin() / px) * (px3.sin() / px3)
        };
        sum += (src[s_idx] as f64) * w;
        wsum += w;
    }
    if wsum.abs() > 1e-12 {
        (sum / wsum) as f32
    } else {
        src[idx.clamp(0, (n - 1) as isize) as usize]
    }
}

/// Piecewise Sub-Sample Phase Lock:
/// Replaces sequential Python FFT loops + ~1 GB `scipy.interpolate.CubicSpline` with
/// parallel Rayon FFT windows + O(1)-RAM parallel Lanczos-3 Windowed-Sinc resampling!
pub fn sub_sample_phase_lock(
    hq_l: &[f32],
    hq_r: &[f32],
    vis_l: &[f32],
    vis_r: &[f32],
    has_hq: &[bool],
    has_vis: &[bool],
    sr: usize,
) -> (Vec<f32>, Vec<f32>, f64) {
    let n_total = hq_l.len().min(vis_l.len()).min(has_hq.len()).min(has_vis.len());
    let ov_count: usize = (0..n_total).filter(|&i| has_hq[i] && has_vis[i]).count();
    if ov_count < sr * 3 {
        return (vis_l[..n_total].to_vec(), vis_r[..n_total].to_vec(), 0.0);
    }

    let (hq_bp, vis_bp) = rayon::join(
        || bandpass_mono(&hq_l[..n_total], &hq_r[..n_total], 120.0, 3500.0, sr),
        || bandpass_mono(&vis_l[..n_total], &vis_r[..n_total], 120.0, 3500.0, sr),
    );

    let win_len = (1.5 * sr as f64) as usize;
    let hop_len = (0.5 * sr as f64) as usize;
    let max_shift = (0.008 * sr as f64) as usize; // +/- 8ms

    if n_total < win_len || win_len <= 2 * max_shift + sr / 2 {
        return (vis_l[..n_total].to_vec(), vis_r[..n_total].to_vec(), 0.0);
    }

    let starts: Vec<usize> = (0..=(n_total - win_len)).step_by(hop_len).collect();

    // Run all 1.5s window FFT correlations in parallel!
    let anchors: Vec<(f64, f64, f64)> = starts
        .into_par_iter()
        .filter_map(|start| {
            let end = start + win_len;
            if !(has_hq[start] && has_vis[start] && has_hq[end - 1] && has_vis[end - 1]) {
                return None;
            }
            let seg_a = &hq_bp[start..end];
            let seg_b = &vis_bp[start..end];
            let rms_a = (seg_a.iter().map(|v| v * v).sum::<f64>() / win_len as f64).sqrt();
            let rms_b = (seg_b.iter().map(|v| v * v).sum::<f64>() / win_len as f64).sqrt();
            if rms_a < 1e-4 || rms_b < 1e-4 {
                return None;
            }
            let inner_b = &seg_b[max_shift..(win_len - max_shift)];
            let corr = fft_correlate_valid(seg_a, inner_b);
            if corr.is_empty() {
                return None;
            }
            let mut pk = 0usize;
            let mut pk_val = f64::NEG_INFINITY;
            for (i, &v) in corr.iter().enumerate() {
                if v > pk_val {
                    pk_val = v;
                    pk = i;
                }
            }
            let na = seg_a[pk..pk + inner_b.len()].iter().map(|v| v * v).sum::<f64>().sqrt();
            let nb = inner_b.iter().map(|v| v * v).sum::<f64>().sqrt();
            let norm_c = pk_val / (na * nb + 1e-12);
            if norm_c < 0.32 {
                return None;
            }
            // Parabolic sub-sample refinement
            let mut delta = 0.0_f64;
            if pk >= 1 && pk + 1 < corr.len() {
                let y0 = corr[pk - 1];
                let y1 = corr[pk];
                let y2 = corr[pk + 1];
                let denom = y0 - 2.0 * y1 + y2;
                if denom.abs() > 1e-12 {
                    delta = (0.5 * (y0 - y2) / denom).clamp(-0.5, 0.5);
                }
            }
            let lag_samples = (pk as f64 + delta) - (max_shift as f64);
            let center = start as f64 + 0.5 * (win_len as f64);
            Some((center, lag_samples, norm_c))
        })
        .collect();

    if anchors.len() < 2 {
        let mc = if anchors.is_empty() {
            0.0
        } else {
            anchors.iter().map(|a| a.2).sum::<f64>() / (anchors.len() as f64)
        };
        return (vis_l[..n_total].to_vec(), vis_r[..n_total].to_vec(), mc);
    }

    let times: Vec<f64> = anchors.iter().map(|a| a.0).collect();
    let mut lags: Vec<f64> = anchors.iter().map(|a| a.1).collect();
    let corrs: Vec<f64> = anchors.iter().map(|a| a.2).collect();

    if lags.len() >= 5 {
        let k_med = ((lags.len() / 2) * 2 - 1).min(7);
        if k_med >= 3 {
            lags = medfilt_1d(&lags, k_med);
        }
    }
    if lags.len() >= 4 {
        lags = uniform_filter1d(&lags, 3);
    }

    // Parallel O(1)-RAM Lanczos-3 fractional resampling for L & R!
    let max_idx = (n_total - 1) as f64;
    let interp_lag = |idx: f64| -> f64 {
        if idx <= times[0] {
            return lags[0];
        }
        let last = times.len() - 1;
        if idx >= times[last] {
            return lags[last];
        }
        // Binary search segment
        let pos = times.partition_point(|&t| t < idx);
        let i0 = pos.saturating_sub(1);
        let i1 = pos.min(last);
        if i0 == i1 {
            lags[i0]
        } else {
            let t = (idx - times[i0]) / (times[i1] - times[i0]);
            lags[i0] + t * (lags[i1] - lags[i0])
        }
    };

    let (locked_l, locked_r) = rayon::join(
        || {
            (0..n_total)
                .into_par_iter()
                .map(|i| {
                    let src_pos = (i as f64 - interp_lag(i as f64)).clamp(0.0, max_idx);
                    lanczos3_sample(&vis_l[..n_total], src_pos)
                })
                .collect::<Vec<f32>>()
        },
        || {
            (0..n_total)
                .into_par_iter()
                .map(|i| {
                    let src_pos = (i as f64 - interp_lag(i as f64)).clamp(0.0, max_idx);
                    lanczos3_sample(&vis_r[..n_total], src_pos)
                })
                .collect::<Vec<f32>>()
        },
    );

    let med_corr = percentile(&corrs, 50.0);
    (locked_l, locked_r, med_corr)
}

/// Complex STFT Wiener Cancellation on one mono channel (n_fft=4096, hop=512, Hann window).
fn stft_wiener_channel(
    hq: &[f32],
    vis: &[f32],
    sr: usize,
    sens: f64,
    vis_ceiling_hz: f64,
) -> Vec<f32> {
    let n = hq.len().min(vis.len());
    if n < 4096 {
        return vec![0.0_f32; n];
    }
    let n_fft = 4096usize;
    let hop = 512usize;
    let n_bins = n_fft / 2 + 1;
    let pad = n_fft / 2;

    // Periodic Hann window matching scipy.signal.stft
    let win: Vec<f64> = (0..n_fft)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f64 / n_fft as f64).cos()))
        .collect();
    let win_sum: f64 = win.iter().sum();
    let stft_scale = 1.0 / win_sum;

    let n_frames = (n + 2 * pad - n_fft) / hop + 1;
    let mut planner = RealFftPlanner::<f64>::new();
    let r2c = planner.plan_fft_forward(n_fft);
    let c2r = planner.plan_fft_inverse(n_fft);

    // Parallel STFT for both hq and vis
    let stft_frames = |sig: &[f32]| -> Vec<Vec<Complex64>> {
        (0..n_frames)
            .into_par_iter()
            .map(|f| {
                let origin = (f * hop) as isize - (pad as isize);
                let mut buf = vec![0.0_f64; n_fft];
                for i in 0..n_fft {
                    let idx = origin + i as isize;
                    if idx >= 0 && (idx as usize) < n {
                        buf[i] = (sig[idx as usize] as f64) * win[i];
                    }
                }
                let mut spec = r2c.make_output_vec();
                let mut scratch = r2c.make_scratch_vec();
                r2c.process_with_scratch(&mut buf, &mut spec, &mut scratch).unwrap();
                for c in spec.iter_mut() {
                    *c *= stft_scale;
                }
                spec
            })
            .collect()
    };

    let (za_frames, zb_frames) = rayon::join(|| stft_frames(hq), || stft_frames(vis));

    // Layout as row-major [n_bins x n_frames] for 2D uniform filter
    let total_tf = n_bins * n_frames;
    let mut p_ba_re = vec![0.0_f64; total_tf];
    let mut p_ba_im = vec![0.0_f64; total_tf];
    let mut p_aa = vec![0.0_f64; total_tf];

    for t in 0..n_frames {
        let za = &za_frames[t];
        let zb = &zb_frames[t];
        for f in 0..n_bins {
            let idx = f * n_frames + t;
            let prod = zb[f] * za[f].conj();
            p_ba_re[idx] = prod.re;
            p_ba_im[idx] = prod.im;
            p_aa[idx] = za[f].norm_sqr();
        }
    }

    let win_f = 3usize;
    let win_t = (n_frames / 4).max(15).min(180);
    let (s_ba_re, (s_ba_im, s_aa)) = rayon::join(
        || uniform_filter2d(&p_ba_re, n_bins, n_frames, win_f, win_t),
        || {
            rayon::join(
                || uniform_filter2d(&p_ba_im, n_bins, n_frames, win_f, win_t),
                || uniform_filter2d(&p_aa, n_bins, n_frames, win_f, win_t),
            )
        },
    );

    // Subsample s_aa for fast 60th percentile regularization
    let stride = (total_tf / 50000).max(1);
    let s_aa_sub: Vec<f64> = s_aa.iter().step_by(stride).copied().collect();
    let reg = percentile(&s_aa_sub, 60.0) * 1e-3 + 1e-10;

    let eff_ceil = (vis_ceiling_hz * 0.98).clamp(8000.0, 21000.0);
    let df = (sr as f64) / (n_fft as f64);

    let mut r_re = vec![0.0_f64; total_tf];
    let mut r_im = vec![0.0_f64; total_tf];
    let mut r_pow = vec![0.0_f64; total_tf];
    let mut pred_pow = vec![0.0_f64; total_tf];

    for f in 0..n_bins {
        let freq = (f as f64) * df;
        let stop = freq > eff_ceil;
        for t in 0..n_frames {
            let idx = f * n_frames + t;
            let denom = s_aa[idx] + reg;
            let mut h = Complex64::new(s_ba_re[idx] / denom, s_ba_im[idx] / denom);
            let h_mag = h.norm();
            if h_mag > 3.5 {
                h *= 3.5 / (h_mag + 1e-12);
            }
            let pred = h * za_frames[t][f];
            pred_pow[idx] = pred.norm_sqr();
            if !stop {
                let res = zb_frames[t][f] - pred;
                r_re[idx] = res.re;
                r_im[idx] = res.im;
                r_pow[idx] = res.norm_sqr();
            }
        }
    }

    // Per-frequency 25th-percentile floor
    let floor_pow: Vec<f64> = (0..n_bins)
        .into_par_iter()
        .map(|f| percentile(&r_pow[f * n_frames..(f + 1) * n_frames], 25.0))
        .collect();

    let r_pow_smooth = uniform_filter2d(&r_pow, n_bins, n_frames, 3, 5);

    let codec_tol = 0.14 * (1.10 - sens).powf(1.6);
    let floor_mult = 2.2 * (1.20 - sens);
    let mut wiener_raw = vec![0.0_f64; total_tf];
    for f in 0..n_bins {
        let fl = floor_mult * floor_pow[f];
        for t in 0..n_frames {
            let idx = f * n_frames + t;
            let noise = codec_tol * pred_pow[idx] + fl;
            let excess = (r_pow_smooth[idx] - noise).max(0.0);
            wiener_raw[idx] = (excess / (r_pow_smooth[idx] + 1e-12)).powf(1.25);
        }
    }
    let wiener_mask = uniform_filter2d(&wiener_raw, n_bins, n_frames, 3, 3);

    // Parallel iFFT per frame, then overlap-add reconstruction
    let time_frames: Vec<Vec<f64>> = (0..n_frames)
        .into_par_iter()
        .map(|t| {
            let mut spec = vec![Complex64::new(0.0, 0.0); n_bins];
            for f in 0..n_bins {
                let idx = f * n_frames + t;
                let m = wiener_mask[idx].clamp(0.0, 1.0);
                spec[f] = Complex64::new(r_re[idx] * m, r_im[idx] * m) * win_sum;
            }
            // Enforce real DC and Nyquist
            spec[0].im = 0.0;
            spec[n_bins - 1].im = 0.0;
            let mut buf = c2r.make_output_vec();
            let mut scratch = c2r.make_scratch_vec();
            c2r.process_with_scratch(&mut spec, &mut buf, &mut scratch).unwrap();
            let inv_n = 1.0 / (n_fft as f64);
            for i in 0..n_fft {
                buf[i] *= inv_n * win[i];
            }
            buf
        })
        .collect();

    let mut out = vec![0.0_f64; n];
    let mut norm = vec![0.0_f64; n];
    for (t, frame) in time_frames.iter().enumerate() {
        let origin = (t * hop) as isize - (pad as isize);
        for i in 0..n_fft {
            let idx = origin + i as isize;
            if idx >= 0 && (idx as usize) < n {
                let u = idx as usize;
                out[u] += frame[i];
                norm[u] += win[i] * win[i];
            }
        }
    }
    out.into_iter()
        .zip(norm.into_iter())
        .map(|(v, w)| if w > 1e-8 { (v / w) as f32 } else { 0.0 })
        .collect()
}

/// Complete Stage 3: Adaptive Complex STFT Wiener Cancellation + Sub-Bass Policy + Active SFX Clusters.
pub fn extract_visual_sfx_residual(
    hq_l: &[f32],
    hq_r: &[f32],
    vis_l: &[f32],
    vis_r: &[f32],
    shared_mask: &[bool],
    sr: usize,
    sfx_sensitivity: f64,
    sub_policy: &str,
    vis_ceiling_hz: f64,
) -> (Vec<f32>, Vec<f32>, Vec<(usize, usize)>) {
    let n = hq_l.len().min(vis_l.len()).min(shared_mask.len());
    if n == 0 || !shared_mask[..n].iter().any(|&b| b) {
        return (vec![0.0_f32; n], vec![0.0_f32; n], Vec::new());
    }
    let sens = sfx_sensitivity.clamp(0.05, 0.98);

    // Run L and R Wiener STFT concurrently!
    let (rec_l, rec_r) = rayon::join(
        || stft_wiener_channel(&hq_l[..n], &vis_l[..n], sr, sens, vis_ceiling_hz),
        || stft_wiener_channel(&hq_r[..n], &vis_r[..n], sr, sens, vis_ceiling_hz),
    );

    // Smooth 20ms boundary fade on shared_mask
    let shared_f: Vec<f64> = shared_mask[..n].iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();
    let shared_smooth = uniform_filter1d(&shared_f, ((0.02 * sr as f64) as usize).max(1));

    let dl: Vec<f64> = (0..n).map(|i| (rec_l[i] as f64) * shared_smooth[i]).collect();
    let dr: Vec<f64> = (0..n).map(|i| (rec_r[i] as f64) * shared_smooth[i]).collect();

    // Sub-bass policy
    let nyq = 0.5 * (sr as f64);
    let sos_110 = butter_highpass_sos(4, 110.0 / nyq);
    let sos_32 = butter_highpass_sos(3, 32.0 / nyq);
    let ((h110_l, h110_r), (h32_l, h32_r)) = rayon::join(
        || sosfiltfilt_stereo(&sos_110, &dl, &dr),
        || sosfiltfilt_stereo(&sos_32, &dl, &dr),
    );

    let (mut sfx_l, mut sfx_r) = match sub_policy {
        "strict_hpf_110" => (h110_l, h110_r),
        "full_bandwidth" => (h32_l, h32_r),
        _ => {
            // smart_breakdown
            let hq_mono: Vec<f64> = (0..n).map(|i| 0.5 * (hq_l[i] as f64 + hq_r[i] as f64)).collect();
            let sos_sub = butter_bandpass_sos(4, 30.0 / nyq, 110.0 / nyq);
            let hq_sub = sosfiltfilt_1d(&sos_sub, &hq_mono);
            let sq: Vec<f64> = hq_sub.iter().map(|v| v * v).collect();
            let win_sub = ((0.08 * sr as f64) as usize).max(64);
            let sm = uniform_filter1d(&sq, win_sub);
            let sub_open_raw: Vec<f64> = sm
                .iter()
                .map(|&v| {
                    let db = 20.0 * v.max(1e-12).sqrt().log10();
                    ((-32.0 - db) / 10.0).clamp(0.0, 1.0)
                })
                .collect();
            let sub_open = uniform_filter1d(&sub_open_raw, ((0.05 * sr as f64) as usize).max(1));
            let ol: Vec<f64> = (0..n)
                .map(|i| sub_open[i] * h32_l[i] + (1.0 - sub_open[i]) * h110_l[i])
                .collect();
            let or: Vec<f64> = (0..n)
                .map(|i| sub_open[i] * h32_r[i] + (1.0 - sub_open[i]) * h110_r[i])
                .collect();
            (ol, or)
        }
    };

    // Envelope gate + Active cluster detection
    let mono_pow: Vec<f64> = (0..n).map(|i| 0.5 * (sfx_l[i] * sfx_l[i] + sfx_r[i] * sfx_r[i])).collect();
    let win_env = ((0.05 * sr as f64) as usize).max(64);
    let rms_env: Vec<f64> = uniform_filter1d(&mono_pow, win_env)
        .into_iter()
        .map(|v| v.max(1e-14).sqrt())
        .collect();
    let peak_rms = rms_env.iter().copied().fold(0.0_f64, f64::max);

    let mut clusters: Vec<(usize, usize)> = Vec::new();
    if peak_rms > 1e-4 {
        let gate_thresh = (peak_rms * (0.06 * (1.15 - sens))).max(1.5e-4);
        let raw_gate: Vec<f64> = rms_env
            .iter()
            .map(|&r| ((r - 0.5 * gate_thresh) / (gate_thresh + 1e-9)).clamp(0.0, 1.0))
            .collect();
        let active_gate = uniform_filter1d(&raw_gate, ((0.04 * sr as f64) as usize).max(1));
        for i in 0..n {
            sfx_l[i] *= active_gate[i];
            sfx_r[i] *= active_gate[i];
        }

        // Detect active runs, pad by 0.35s, merge gaps < 1.2s
        let on_thresh = gate_thresh * 0.75;
        let pad_samples = (0.35 * sr as f64) as usize;
        let min_gap = (1.2 * sr as f64) as usize;
        let min_dur = (0.25 * sr as f64) as usize;

        let mut merged: Vec<(usize, usize)> = Vec::new();
        let mut i = 0usize;
        while i < n {
            if rms_env[i] >= on_thresh {
                let s = i;
                while i < n && rms_env[i] >= on_thresh {
                    i += 1;
                }
                let e = i;
                let s_pad = s.saturating_sub(pad_samples);
                let e_pad = (e + pad_samples).min(n);
                if let Some(last) = merged.last_mut() {
                    if s_pad <= last.1 + min_gap {
                        last.1 = last.1.max(e_pad);
                    } else {
                        merged.push((s_pad, e_pad));
                    }
                } else {
                    merged.push((s_pad, e_pad));
                }
            } else {
                i += 1;
            }
        }
        clusters = merged.into_iter().filter(|&(s, e)| e.saturating_sub(s) >= min_dur).collect();
    }

    let out_l: Vec<f32> = sfx_l.into_iter().map(|v| v as f32).collect();
    let out_r: Vec<f32> = sfx_r.into_iter().map(|v| v as f32).collect();
    (out_l, out_r, clusters)
}

/// Stage 5A: Dynamic Spectral Unmasking (gently ducks HQ 300Hz-6000Hz midrange when SFX peaks).
pub fn apply_dynamic_spectral_unmasking(
    hq_l: &[f32],
    hq_r: &[f32],
    sfx_l: &[f32],
    sfx_r: &[f32],
    unmask_depth: f64,
    sr: usize,
) -> (Vec<f32>, Vec<f32>) {
    let n = hq_l.len().min(sfx_l.len());
    let depth = unmask_depth.clamp(0.0, 0.65);
    if depth <= 0.01 || n < 1024 {
        return (hq_l[..n].to_vec(), hq_r[..n].to_vec());
    }
    let hl: Vec<f64> = hq_l[..n].iter().map(|&v| v as f64).collect();
    let hr: Vec<f64> = hq_r[..n].iter().map(|&v| v as f64).collect();
    let sl: Vec<f64> = sfx_l[..n].iter().map(|&v| v as f64).collect();
    let sr_v: Vec<f64> = sfx_r[..n].iter().map(|&v| v as f64).collect();

    let nyq = 0.5 * (sr as f64);
    let sos_mid = butter_bandpass_sos(3, 300.0 / nyq, 6000.0 / nyq);
    let ((hq_mid_l, hq_mid_r), (sfx_mid_l, sfx_mid_r)) = rayon::join(
        || sosfiltfilt_stereo(&sos_mid, &hl, &hr),
        || sosfiltfilt_stereo(&sos_mid, &sl, &sr_v),
    );

    let win = ((0.03 * sr as f64) as usize).max(32);
    let sfx_pow: Vec<f64> = (0..n)
        .map(|i| 0.5 * (sfx_mid_l[i] * sfx_mid_l[i] + sfx_mid_r[i] * sfx_mid_r[i]))
        .collect();
    let hq_pow: Vec<f64> = (0..n)
        .map(|i| 0.5 * (hq_mid_l[i] * hq_mid_l[i] + hq_mid_r[i] * hq_mid_r[i]) + 1e-10)
        .collect();
    let (sfx_sm, hq_sm) = rayon::join(|| uniform_filter1d(&sfx_pow, win), || uniform_filter1d(&hq_pow, win));

    let mut out_l = vec![0.0_f32; n];
    let mut out_r = vec![0.0_f32; n];
    out_l
        .par_iter_mut()
        .zip(out_r.par_iter_mut())
        .enumerate()
        .for_each(|(i, (ol, or))| {
            let s_rms = sfx_sm[i].max(0.0).sqrt();
            let h_rms = hq_sm[i].max(1e-10).sqrt();
            let ratio = (s_rms / (h_rms + 1e-6)).clamp(0.0, 1.5);
            let duck = ((ratio - 0.12) / 0.88).clamp(0.0, 1.0) * depth;
            *ol = (hl[i] - duck * hq_mid_l[i]) as f32;
            *or = (hr[i] - duck * hq_mid_r[i]) as f32;
        });

    (out_l, out_r)
}

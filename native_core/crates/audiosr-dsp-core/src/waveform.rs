//! Ultra-Fast Full-Track MiniMeters-Style Multiband Stereo Waveform Analyzer
//! Decodes WAV/FLAC/MP3/AAC/OGG natively with Symphonia and computes 2048-4096 bins of:
//! - True asymmetric min/max per channel (L/R)
//! - RMS core per channel
//! - 3-band perceptual tone energies (Low < 220 Hz, Mid, High > 3.5 kHz) smoothed into a smooth gradient.

use crate::inspector::decode_audio_file;
use std::f64::consts::PI;
use std::path::Path;

#[derive(Clone, Debug)]
pub struct StereoWaveformResult {
    pub sample_rate: usize,
    pub duration_sec: f64,
    pub bins: usize,
    pub min_l: Vec<f32>,
    pub max_l: Vec<f32>,
    pub rms_l: Vec<f32>,
    pub tone_l: Vec<f32>,
    pub min_r: Vec<f32>,
    pub max_r: Vec<f32>,
    pub rms_r: Vec<f32>,
    pub tone_r: Vec<f32>,
}

/// Compute full-track multiband stereo waveform directly from audio file path.
pub fn compute_stereo_waveform_from_file(
    path: &Path,
    requested_bins: usize,
) -> Result<StereoWaveformResult, String> {
    let dec = decode_audio_file(path)?;
    compute_stereo_waveform_from_buffers(&dec.left, &dec.right, dec.sample_rate, requested_bins)
}

pub fn compute_stereo_waveform_from_buffers(
    left: &[f32],
    right: &[f32],
    sample_rate: usize,
    requested_bins: usize,
) -> Result<StereoWaveformResult, String> {
    let total_frames = left.len().min(right.len());
    if total_frames < 64 {
        return Err("Audio too short for waveform analysis".to_string());
    }
    let sr = sample_rate.max(8000);
    let n = requested_bins.clamp(128, total_frames.min(8192));
    let frames_per_bin = (total_frames as f64) / (n as f64);

    let mut min_l = vec![1.0_f32; n];
    let mut max_l = vec![-1.0_f32; n];
    let mut min_r = vec![1.0_f32; n];
    let mut max_r = vec![-1.0_f32; n];

    let mut sq_l = vec![0.0_f64; n];
    let mut sq_r = vec![0.0_f64; n];
    let mut lo_l = vec![0.0_f64; n];
    let mut mi_l = vec![0.0_f64; n];
    let mut hi_l = vec![0.0_f64; n];
    let mut lo_r = vec![0.0_f64; n];
    let mut mi_r = vec![0.0_f64; n];
    let mut hi_r = vec![0.0_f64; n];
    let mut cnt = vec![0u32; n];

    let a_low = (1.0 - (-2.0 * PI * 220.0 / (sr as f64)).exp()) as f32;
    let a_high = (1.0 - (-2.0 * PI * (3500.0_f64.min(sr as f64 * 0.45)) / (sr as f64)).exp()) as f32;
    let mut lp_lo_l = 0.0_f32;
    let mut lp_hi_l = 0.0_f32;
    let mut lp_lo_r = 0.0_f32;
    let mut lp_hi_r = 0.0_f32;

    let inv_fpb = 1.0 / frames_per_bin;
    for frame in 0..total_frames {
        let l = left[frame];
        let r = right[frame];
        let b = ((frame as f64 * inv_fpb) as usize).min(n - 1);

        if l < min_l[b] { min_l[b] = l; }
        if l > max_l[b] { max_l[b] = l; }
        if r < min_r[b] { min_r[b] = r; }
        if r > max_r[b] { max_r[b] = r; }

        sq_l[b] += (l * l) as f64;
        sq_r[b] += (r * r) as f64;

        lp_lo_l += a_low * (l - lp_lo_l);
        lp_hi_l += a_high * (l - lp_hi_l);
        lp_lo_r += a_low * (r - lp_lo_r);
        lp_hi_r += a_high * (r - lp_hi_r);

        let bl = lp_lo_l;
        let bm = lp_hi_l - lp_lo_l;
        let bh = l - lp_hi_l;
        let rl = lp_lo_r;
        let rm = lp_hi_r - lp_lo_r;
        let rh = r - lp_hi_r;

        lo_l[b] += (bl * bl) as f64;
        mi_l[b] += (bm * bm) as f64;
        hi_l[b] += (bh * bh) as f64;
        lo_r[b] += (rl * rl) as f64;
        mi_r[b] += (rm * rm) as f64;
        hi_r[b] += (rh * rh) as f64;
        cnt[b] += 1;
    }

    let mut peak = 1e-5_f32;
    for b in 0..n {
        if cnt[b] == 0 {
            min_l[b] = 0.0;
            max_l[b] = 0.0;
            min_r[b] = 0.0;
            max_r[b] = 0.0;
        }
        peak = peak
            .max(min_l[b].abs())
            .max(max_l[b].abs())
            .max(min_r[b].abs())
            .max(max_r[b].abs());
    }
    let norm = 1.0 / peak;

    const GAIN_LOW: f32 = 1.0;
    const GAIN_MID: f32 = 1.9;
    const GAIN_HIGH: f32 = 4.2;

    let mut rms_l = vec![0.0_f32; n];
    let mut rms_r = vec![0.0_f32; n];
    let mut e_lo_l = vec![0.0_f32; n];
    let mut e_mi_l = vec![0.0_f32; n];
    let mut e_hi_l = vec![0.0_f32; n];
    let mut e_lo_r = vec![0.0_f32; n];
    let mut e_mi_r = vec![0.0_f32; n];
    let mut e_hi_r = vec![0.0_f32; n];

    let mut sum_lo = 0.0_f64;
    let mut sum_mi = 0.0_f64;
    let mut sum_hi = 0.0_f64;

    for b in 0..n {
        let c = cnt[b].max(1) as f64;
        min_l[b] *= norm;
        max_l[b] *= norm;
        min_r[b] *= norm;
        max_r[b] *= norm;
        rms_l[b] = (sq_l[b] / c).sqrt() as f32 * norm;
        rms_r[b] = (sq_r[b] / c).sqrt() as f32 * norm;

        e_lo_l[b] = (lo_l[b] / c).sqrt() as f32 * GAIN_LOW;
        e_mi_l[b] = (mi_l[b] / c).sqrt() as f32 * GAIN_MID;
        e_hi_l[b] = (hi_l[b] / c).sqrt() as f32 * GAIN_HIGH;
        e_lo_r[b] = (lo_r[b] / c).sqrt() as f32 * GAIN_LOW;
        e_mi_r[b] = (mi_r[b] / c).sqrt() as f32 * GAIN_MID;
        e_hi_r[b] = (hi_r[b] / c).sqrt() as f32 * GAIN_HIGH;

        sum_lo += (e_lo_l[b] + e_lo_r[b]) as f64;
        sum_mi += (e_mi_l[b] + e_mi_r[b]) as f64;
        sum_hi += (e_hi_l[b] + e_hi_r[b]) as f64;
    }

    let inv_lo = 1.0 / ((sum_lo / (2 * n) as f64).max(1e-6) as f32);
    let inv_mi = 1.0 / ((sum_mi / (2 * n) as f64).max(1e-6) as f32);
    let inv_hi = 1.0 / ((sum_hi / (2 * n) as f64).max(1e-6) as f32);

    let mut raw_tone_l = vec![0.0_f32; n];
    let mut raw_tone_r = vec![0.0_f32; n];
    for b in 0..n {
        let wl = (e_lo_l[b] * inv_lo).powf(1.15);
        let wm = (e_mi_l[b] * inv_mi).powf(1.15);
        let wh = (e_hi_l[b] * inv_hi).powf(1.15);
        let tl = wl + wm + wh + 1e-6;
        raw_tone_l[b] = ((0.5 * wm + wh) / tl).clamp(0.0, 1.0);

        let wr_l = (e_lo_r[b] * inv_lo).powf(1.15);
        let wr_m = (e_mi_r[b] * inv_mi).powf(1.15);
        let wr_h = (e_hi_r[b] * inv_hi).powf(1.15);
        let tr = wr_l + wr_m + wr_h + 1e-6;
        raw_tone_r[b] = ((0.5 * wr_m + wr_h) / tr).clamp(0.0, 1.0);
    }

    // Smooth tone across neighbouring bins (3-tap binomial x2)
    let smooth = |src: &[f32]| -> Vec<f32> {
        let mut a = src.to_vec();
        let mut b = vec![0.0_f32; n];
        for _ in 0..2 {
            for i in 0..n {
                let p = a[i.saturating_sub(1)];
                let c = a[i];
                let nx = a[(i + 1).min(n - 1)];
                b[i] = 0.25 * p + 0.50 * c + 0.25 * nx;
            }
            std::mem::swap(&mut a, &mut b);
        }
        a
    };

    Ok(StereoWaveformResult {
        sample_rate: sr,
        duration_sec: (total_frames as f64) / (sr as f64),
        bins: n,
        min_l,
        max_l,
        rms_l,
        tone_l: smooth(&raw_tone_l),
        min_r,
        max_r,
        rms_r,
        tone_r: smooth(&raw_tone_r),
    })
}

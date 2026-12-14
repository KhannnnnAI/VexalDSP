//! Real-Time 60-120 FPS Zero-Allocation Pro Audio FFT Analyzer Core (AVX2/FMA `rustfft`)
//! Directly accelerates C# Avalonia `AudioDspAnalyzerCore`:
//! - 2-in-1 real-signal complex FFT up to 65536 points (computes Combined, Mid, Side, L, R in ONE FFT!)
//! - Precomputed Hann windows and cached rustfft plans (0 allocation per frame!)
//! - Exact parabolic dominant pitch peak finder + spectral centroid

use num_complex::Complex;
use rustfft::{Fft, FftPlanner};
use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::Arc;

pub struct RealtimeFftEngine {
    sample_rate: usize,
    planner: FftPlanner<f64>,
    plans: HashMap<usize, Arc<dyn Fft<f64>>>,
    windows: HashMap<usize, Vec<f64>>,
    buf: Vec<Complex<f64>>,
    scratch: Vec<Complex<f64>>,
}

impl RealtimeFftEngine {
    pub fn new(sample_rate: usize) -> Self {
        let mut engine = Self {
            sample_rate: sample_rate.max(8000),
            planner: FftPlanner::new(),
            plans: HashMap::new(),
            windows: HashMap::new(),
            buf: vec![Complex::new(0.0, 0.0); 65536],
            scratch: vec![Complex::new(0.0, 0.0); 65536],
        };
        for &sz in &[4096usize, 8192, 16384, 32768, 65536] {
            engine.ensure_plan(sz);
        }
        engine
    }

    fn ensure_plan(&mut self, n: usize) {
        if !self.plans.contains_key(&n) {
            let plan = self.planner.plan_fft_forward(n);
            let sc_len = plan.get_inplace_scratch_len();
            if self.scratch.len() < sc_len {
                self.scratch.resize(sc_len, Complex::new(0.0, 0.0));
            }
            self.plans.insert(n, plan);

            let win: Vec<f64> = (0..n)
                .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f64 / (n - 1) as f64).cos()))
                .collect();
            self.windows.insert(n, win);
        }
    }

    /// Execute 2-in-1 real-signal complex FFT (Re = Mid, Im = Side) on ring buffers `ring_l`, `ring_r`
    /// ending at `ring_write` (ring length = 65536), writing calibrated single-sided dBFS magnitudes
    /// into output slices of length `fft_len / 2`.
    /// Returns `(peak_freq_hz, peak_db, spectral_centroid_norm)`.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_2in1_magnitudes(
        &mut self,
        ring_l: &[f32],
        ring_r: &[f32],
        ring_write: usize,
        fft_len: usize,
        out_comb_db: &mut [f32],
        out_mid_db: &mut [f32],
        out_side_db: &mut [f32],
        out_left_db: &mut [f32],
        out_right_db: &mut [f32],
    ) -> (f64, f32, f32) {
        let n = fft_len.clamp(4096, 65536);
        let half = n / 2;
        if ring_l.len() < n || ring_r.len() < n || out_comb_db.len() < half {
            return (0.0, -96.0, 0.5);
        }
        self.ensure_plan(n);

        let ring_len = ring_l.len();
        let mask = ring_len - 1;
        let is_pow2 = ring_len.is_power_of_two();
        let start = (ring_write + ring_len - n) % ring_len;
        let win = self.windows.get(&n).unwrap();

        // Pack Re = Mid * win, Im = Side * win
        if is_pow2 {
            for i in 0..n {
                let idx = (start + i) & mask;
                let w = win[i];
                let l = ring_l[idx] as f64;
                let r = ring_r[idx] as f64;
                let mid = 0.5 * (l + r);
                let side = 0.5 * (l - r);
                self.buf[i] = Complex::new(mid * w, side * w);
            }
        } else {
            for i in 0..n {
                let idx = (start + i) % ring_len;
                let w = win[i];
                let l = ring_l[idx] as f64;
                let r = ring_r[idx] as f64;
                self.buf[i] = Complex::new(0.5 * (l + r) * w, 0.5 * (l - r) * w);
            }
        }

        let plan = self.plans.get(&n).unwrap().clone();
        plan.process_with_scratch(&mut self.buf[..n], &mut self.scratch);

        // Unpack exact M, S, L = M + S, R = M - S from single complex FFT
        // Coherent gain of Hann window is 0.5, single-sided factor is 2.0 => norm = 4.0 / n
        let scale = 4.0 / (n as f64);
        let scale_sq = scale * scale;
        let sr_f = self.sample_rate as f64;
        let df = sr_f / (n as f64);

        let mut peak_bin = 1usize;
        let mut peak_pow = 0.0_f64;
        let mut cent_num = 0.0_f64;
        let mut cent_den = 0.0_f64;

        // Bin 0 (DC)
        let dc_m = self.buf[0].re * (2.0 / n as f64);
        let dc_s = self.buf[0].im * (2.0 / n as f64);
        let dc_l = dc_m + dc_s;
        let dc_r = dc_m - dc_s;
        out_mid_db[0] = (10.0 * (dc_m * dc_m).max(1e-12).log10()) as f32;
        out_side_db[0] = (10.0 * (dc_s * dc_s).max(1e-12).log10()) as f32;
        out_left_db[0] = (10.0 * (dc_l * dc_l).max(1e-12).log10()) as f32;
        out_right_db[0] = (10.0 * (dc_r * dc_r).max(1e-12).log10()) as f32;
        out_comb_db[0] = (10.0 * (0.5 * (dc_l * dc_l + dc_r * dc_r)).max(1e-12).log10()) as f32;

        for k in 1..half {
            let z_k = self.buf[k];
            let z_nk = self.buf[n - k];
            // M[k] = 0.5 * (Z[k] + conj(Z[N-k]))
            let m_re = 0.5 * (z_k.re + z_nk.re);
            let m_im = 0.5 * (z_k.im - z_nk.im);
            // S[k] = -0.5j * (Z[k] - conj(Z[N-k])) => Re = 0.5*(z_k.im + z_nk.im), Im = 0.5*(z_nk.re - z_k.re)
            let s_re = 0.5 * (z_k.im + z_nk.im);
            let s_im = 0.5 * (z_nk.re - z_k.re);

            let l_re = m_re + s_re;
            let l_im = m_im + s_im;
            let r_re = m_re - s_re;
            let r_im = m_im - s_im;

            let p_m = (m_re * m_re + m_im * m_im) * scale_sq;
            let p_s = (s_re * s_re + s_im * s_im) * scale_sq;
            let p_l = (l_re * l_re + l_im * l_im) * scale_sq;
            let p_r = (r_re * r_re + r_im * r_im) * scale_sq;
            let p_c = 0.5 * (p_l + p_r);

            out_mid_db[k] = (10.0 * p_m.max(1e-12).log10()) as f32;
            out_side_db[k] = (10.0 * p_s.max(1e-12).log10()) as f32;
            out_left_db[k] = (10.0 * p_l.max(1e-12).log10()) as f32;
            out_right_db[k] = (10.0 * p_r.max(1e-12).log10()) as f32;
            out_comb_db[k] = (10.0 * p_c.max(1e-12).log10()) as f32;

            let f = (k as f64) * df;
            if f >= 20.0 && f <= 20000.0 {
                if p_c > peak_pow {
                    peak_pow = p_c;
                    peak_bin = k;
                }
                let mag = p_c.sqrt();
                cent_num += f * mag;
                cent_den += mag;
            }
        }

        // Parabolic peak interpolation in dB domain
        let mut peak_freq = (peak_bin as f64) * df;
        let mut peak_db = out_comb_db[peak_bin];
        if peak_bin >= 2 && peak_bin + 1 < half && peak_db > -95.0 {
            let y0 = out_comb_db[peak_bin - 1] as f64;
            let y1 = out_comb_db[peak_bin] as f64;
            let y2 = out_comb_db[peak_bin + 1] as f64;
            let denom = y0 - 2.0 * y1 + y2;
            if denom.abs() > 1e-9 {
                let delta = (0.5 * (y0 - y2) / denom).clamp(-0.5, 0.5);
                peak_freq = (peak_bin as f64 + delta) * df;
                peak_db = (y1 - 0.25 * (y0 - y2) * delta) as f32;
            }
        }

        let cent_hz = if cent_den > 1e-9 { cent_num / cent_den } else { 1000.0 };
        let cent_norm = (((cent_hz.clamp(60.0, 12000.0) / 60.0).log2()) / (12000.0_f64 / 60.0).log2())
            .clamp(0.0, 1.0) as f32;

        (peak_freq, peak_db, cent_norm)
    }
}

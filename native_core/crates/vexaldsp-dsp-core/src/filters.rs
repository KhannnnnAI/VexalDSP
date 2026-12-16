//! Core numerical DSP primitives:
//! - Exact Butterworth SOS design (lowpass, highpass, bandpass via bilinear transform matching SciPy)
//! - RBJ Peaking EQ biquad SOS
//! - Zero-phase `sosfiltfilt` (reflection padding) and causal `sosfilt`
//! - O(N) prefix-sum uniform filter & O(N) monotonic-deque sliding minimum
//! - Separable 2D uniform box filter
//! - Kaiser window, Type-I linear-phase FIR design, and Overlap-Save FFT convolution (`realfft`)
//! - 4x and 8x Kaiser-windowed Sinc Polyphase FIR upsampler/downsampler

use num_complex::Complex64;
use rayon::prelude::*;
use realfft::RealFftPlanner;
use std::collections::VecDeque;
use std::f64::consts::PI;

/// Second-Order Section: [b0, b1, b2, a0(=1), a1, a2]
#[derive(Clone, Copy, Debug)]
pub struct Sos {
    pub b0: f64,
    pub b1: f64,
    pub b2: f64,
    pub a1: f64,
    pub a2: f64,
}

impl Sos {
    #[inline]
    pub fn identity() -> Self {
        Self { b0: 1.0, b1: 0.0, b2: 0.0, a1: 0.0, a2: 0.0 }
    }

    #[inline]
    pub fn process_sample(&self, x: f64, z1: &mut f64, z2: &mut f64) -> f64 {
        let y = self.b0 * x + *z1;
        *z1 = self.b1 * x - self.a1 * y + *z2;
        *z2 = self.b2 * x - self.a2 * y;
        y
    }
}

/// Design RBJ peaking EQ SOS matching `_design_peaking_sos` in Python.
pub fn design_peaking_sos(freq_hz: f64, q: f64, gain_db: f64, sr: f64) -> Vec<Sos> {
    let a = 10.0_f64.powf(gain_db / 40.0);
    let w0 = 2.0 * PI * (freq_hz / sr).clamp(1e-5, 0.495);
    let alpha = w0.sin() / (2.0 * q.max(0.05));
    let cos_w0 = w0.cos();

    let b0 = 1.0 + alpha * a;
    let b1 = -2.0 * cos_w0;
    let b2 = 1.0 - alpha * a;
    let a0 = 1.0 + alpha / a;
    let a1 = -2.0 * cos_w0;
    let a2 = 1.0 - alpha / a;

    vec![Sos {
        b0: b0 / a0,
        b1: b1 / a0,
        b2: b2 / a0,
        a1: a1 / a0,
        a2: a2 / a0,
    }]
}

/// Design RBJ High-Shelf EQ SOS matching `_design_highshelf_sos` in Python.
pub fn design_highshelf_sos(freq_hz: f64, q: f64, gain_db: f64, sr: f64) -> Vec<Sos> {
    let a = 10.0_f64.powf(gain_db / 40.0);
    let w0 = 2.0 * PI * (freq_hz / sr).clamp(1e-5, 0.495);
    let cos_w0 = w0.cos();
    let sin_w0 = w0.sin();
    let alpha = sin_w0 / (2.0 * q.max(0.05));
    let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;

    let b0 = a * ((a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha);
    let b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0);
    let b2 = a * ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha);
    let a0 = (a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha;
    let a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cos_w0);
    let a2 = (a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha;

    vec![Sos {
        b0: b0 / a0,
        b1: b1 / a0,
        b2: b2 / a0,
        a1: a1 / a0,
        a2: a2 / a0,
    }]
}

/// Analog Butterworth prototype poles of order `n` on left half of unit circle.
fn butter_analog_poles(order: usize) -> Vec<Complex64> {
    let mut poles = Vec::with_capacity(order);
    for k in 0..order {
        let theta = PI * (2 * k + order + 1) as f64 / (2 * order) as f64;
        poles.push(Complex64::new(theta.cos(), theta.sin()));
    }
    poles
}

/// Convert complex conjugate pole pairs (plus optional real pole) + zeros + gain to digital SOS via bilinear transform.
fn zpk_to_sos(zeros: &[Complex64], poles: &[Complex64], gain: f64) -> Vec<Sos> {
    // Pair poles & zeros cleanly (conjugates first, then reals)
    let mut used_p = vec![false; poles.len()];
    let mut pole_pairs: Vec<(Option<Complex64>, Option<Complex64>)> = Vec::new();
    for i in 0..poles.len() {
        if used_p[i] {
            continue;
        }
        let p = poles[i];
        if p.im.abs() > 1e-10 {
            // find conjugate
            let mut conj_idx = None;
            for j in (i + 1)..poles.len() {
                if !used_p[j] && (poles[j] - p.conj()).norm() < 1e-7 {
                    conj_idx = Some(j);
                    break;
                }
            }
            used_p[i] = true;
            if let Some(j) = conj_idx {
                used_p[j] = true;
                pole_pairs.push((Some(p), Some(poles[j])));
            } else {
                pole_pairs.push((Some(p), None));
            }
        }
    }
    // Collect real poles in pairs
    let mut real_p: Vec<Complex64> = Vec::new();
    for i in 0..poles.len() {
        if !used_p[i] {
            real_p.push(poles[i]);
        }
    }
    let mut idx = 0;
    while idx < real_p.len() {
        if idx + 1 < real_p.len() {
            pole_pairs.push((Some(real_p[idx]), Some(real_p[idx + 1])));
            idx += 2;
        } else {
            pole_pairs.push((Some(real_p[idx]), None));
            idx += 1;
        }
    }

    // Same for zeros
    let mut used_z = vec![false; zeros.len()];
    let mut zero_pairs: Vec<(Option<Complex64>, Option<Complex64>)> = Vec::new();
    for i in 0..zeros.len() {
        if used_z[i] {
            continue;
        }
        let z = zeros[i];
        if z.im.abs() > 1e-10 {
            let mut conj_idx = None;
            for j in (i + 1)..zeros.len() {
                if !used_z[j] && (zeros[j] - z.conj()).norm() < 1e-7 {
                    conj_idx = Some(j);
                    break;
                }
            }
            used_z[i] = true;
            if let Some(j) = conj_idx {
                used_z[j] = true;
                zero_pairs.push((Some(z), Some(zeros[j])));
            } else {
                zero_pairs.push((Some(z), None));
            }
        }
    }
    let mut real_z: Vec<Complex64> = Vec::new();
    for i in 0..zeros.len() {
        if !used_z[i] {
            real_z.push(zeros[i]);
        }
    }
    let mut zidx = 0;
    while zidx < real_z.len() {
        if zidx + 1 < real_z.len() {
            zero_pairs.push((Some(real_z[zidx]), Some(real_z[zidx + 1])));
            zidx += 2;
        } else {
            zero_pairs.push((Some(real_z[zidx]), None));
            zidx += 1;
        }
    }

    let n_sec = pole_pairs.len().max(zero_pairs.len());
    let mut sections = Vec::with_capacity(n_sec);
    let per_sec_mag = if n_sec > 0 {
        gain.abs().powf(1.0 / (n_sec as f64))
    } else {
        1.0
    };
    let sign0 = if gain < 0.0 { -1.0 } else { 1.0 };
    for s in 0..n_sec {
        let (p1, p2) = pole_pairs.get(s).copied().unwrap_or((None, None));
        let (z1, z2) = zero_pairs.get(s).copied().unwrap_or((None, None));

        let (a1, a2) = match (p1, p2) {
            (Some(a), Some(b)) => (-(a + b).re, (a * b).re),
            (Some(a), None) => (-a.re, 0.0),
            _ => (0.0, 0.0),
        };
        let (b1, b2) = match (z1, z2) {
            (Some(a), Some(b)) => (-(a + b).re, (a * b).re),
            (Some(a), None) => (-a.re, 0.0),
            _ => (0.0, 0.0),
        };
        let sec_gain = if s == 0 { sign0 * per_sec_mag } else { per_sec_mag };
        sections.push(Sos {
            b0: sec_gain,
            b1: sec_gain * b1,
            b2: sec_gain * b2,
            a1,
            a2,
        });
    }
    sections
}

/// Bilinear transform from analog (z, p, k) at fs=2.0 to digital (z, p, k).
fn bilinear_zpk(z: &[Complex64], p: &[Complex64], k: f64) -> (Vec<Complex64>, Vec<Complex64>, f64) {
    let fs2 = 4.0_f64; // 2 * fs with fs = 2.0
    let mut zd: Vec<Complex64> = z.iter().map(|&zi| (fs2 + zi) / (fs2 - zi)).collect();
    let pd: Vec<Complex64> = p.iter().map(|&pi| (fs2 + pi) / (fs2 - pi)).collect();
    // Add zeros at z = -1 for degree difference
    let deg_diff = p.len().saturating_sub(z.len());
    for _ in 0..deg_diff {
        zd.push(Complex64::new(-1.0, 0.0));
    }
    let mut num = Complex64::new(1.0, 0.0);
    for &zi in z {
        num *= fs2 - zi;
    }
    let mut den = Complex64::new(1.0, 0.0);
    for &pi in p {
        den *= fs2 - pi;
    }
    let kd = k * (num / den).re;
    (zd, pd, kd)
}

/// Digital Butterworth Lowpass SOS (exact SciPy `signal.butter(order, wn, btype='low', output='sos')`).
pub fn butter_lowpass_sos(order: usize, wn: f64) -> Vec<Sos> {
    let wn = wn.clamp(1e-5, 0.9999);
    let warped = 4.0 * (PI * wn / 2.0).tan();
    let ap = butter_analog_poles(order);
    let p_lp: Vec<Complex64> = ap.iter().map(|&p| p * warped).collect();
    let k_lp = warped.powi(order as i32);
    let (zd, pd, kd) = bilinear_zpk(&[], &p_lp, k_lp);
    zpk_to_sos(&zd, &pd, kd)
}

/// Digital Butterworth Highpass SOS (exact SciPy `signal.butter(order, wn, btype='high', output='sos')`).
pub fn butter_highpass_sos(order: usize, wn: f64) -> Vec<Sos> {
    let wn = wn.clamp(1e-5, 0.9999);
    let warped = 4.0 * (PI * wn / 2.0).tan();
    let ap = butter_analog_poles(order);
    let p_hp: Vec<Complex64> = ap.iter().map(|&p| Complex64::new(warped, 0.0) / p).collect();
    let z_hp = vec![Complex64::new(0.0, 0.0); order];
    let mut prod_neg_p = Complex64::new(1.0, 0.0);
    for &p in &ap {
        prod_neg_p *= -p;
    }
    let k_hp = (Complex64::new(1.0, 0.0) / prod_neg_p).re;
    let (zd, pd, kd) = bilinear_zpk(&z_hp, &p_hp, k_hp);
    zpk_to_sos(&zd, &pd, kd)
}

/// Digital Butterworth Bandpass SOS (exact SciPy `signal.butter(order, [lo, hi], btype='band', output='sos')`).
pub fn butter_bandpass_sos(order: usize, wn_lo: f64, wn_hi: f64) -> Vec<Sos> {
    let lo = wn_lo.clamp(1e-5, 0.995);
    let hi = wn_hi.clamp(lo + 1e-5, 0.9995);
    let w_lo = 4.0 * (PI * lo / 2.0).tan();
    let w_hi = 4.0 * (PI * hi / 2.0).tan();
    let bw = w_hi - w_lo;
    let w0 = (w_lo * w_hi).sqrt();

    let ap = butter_analog_poles(order);
    let mut p_bp = Vec::with_capacity(order * 2);
    for &p in &ap {
        let half_p = p * (bw * 0.5);
        let disc = (half_p * half_p - Complex64::new(w0 * w0, 0.0)).sqrt();
        p_bp.push(half_p + disc);
        p_bp.push(half_p - disc);
    }
    let z_bp = vec![Complex64::new(0.0, 0.0); order];
    let k_bp = bw.powi(order as i32);
    let (zd, pd, kd) = bilinear_zpk(&z_bp, &p_bp, k_bp);
    zpk_to_sos(&zd, &pd, kd)
}

/// Digital Minimum-Phase Linkwitz-Riley 4th-Order (LR4, 24 dB/oct) Lowpass SOS.
/// Constructed as two cascaded 2nd-order Butterworth sections (exact -6 dB at crossover, zero pre-ringing).
pub fn lr4_lowpass_sos(wn: f64) -> Vec<Sos> {
    let bw2 = butter_lowpass_sos(2, wn);
    let mut out = Vec::with_capacity(bw2.len() * 2);
    out.extend_from_slice(&bw2);
    out.extend_from_slice(&bw2);
    out
}

/// Digital Minimum-Phase Linkwitz-Riley 4th-Order (LR4, 24 dB/oct) Highpass SOS.
/// Complementary in-phase sum with `lr4_lowpass_sos` (flat magnitude, zero pre-ringing).
pub fn lr4_highpass_sos(wn: f64) -> Vec<Sos> {
    let bw2 = butter_highpass_sos(2, wn);
    let mut out = Vec::with_capacity(bw2.len() * 2);
    out.extend_from_slice(&bw2);
    out.extend_from_slice(&bw2);
    out
}

/// Causal SOS filter (Direct Form II Transposed) with optional steady-state step initialization.
pub fn sosfilt_1d(sos: &[Sos], input: &[f64]) -> Vec<f64> {
    if input.is_empty() || sos.is_empty() {
        return input.to_vec();
    }
    let mut out = input.to_vec();
    for sec in sos {
        let mut z1 = 0.0_f64;
        let mut z2 = 0.0_f64;
        for y in out.iter_mut() {
            *y = sec.process_sample(*y, &mut z1, &mut z2);
        }
    }
    out
}

/// Parallel stereo causal Minimum-Phase SOS filter (zero pre-ringing, identical phase response on L & R).
pub fn sosfilt_stereo(sos: &[Sos], left: &[f64], right: &[f64]) -> (Vec<f64>, Vec<f64>) {
    rayon::join(|| sosfilt_1d(sos, left), || sosfilt_1d(sos, right))
}

/// Steady-state initial conditions (zi) for a single SOS section for step input x=1.0 (matches `scipy.signal.sosfilt_zi`).
#[inline]
fn sos_step_zi(sec: &Sos) -> (f64, f64) {
    let denom = 1.0 + sec.a1 + sec.a2;
    if denom.abs() < 1e-12 {
        return (0.0, 0.0);
    }
    let y_ss = (sec.b0 + sec.b1 + sec.b2) / denom;
    let z2 = sec.b2 - sec.a2 * y_ss;
    let z1 = sec.b1 - sec.a1 * y_ss + z2;
    (z1, z2)
}

/// Zero-phase SOS filter (`sosfiltfilt`) with odd-reflection edge padding matching SciPy.
pub fn sosfiltfilt_1d(sos: &[Sos], input: &[f64]) -> Vec<f64> {
    let n = input.len();
    if n < 4 || sos.is_empty() {
        return input.to_vec();
    }
    let padlen = (3 * (2 * sos.len() + 1)).min(n - 1);
    let ext_len = n + 2 * padlen;
    let mut buf = Vec::with_capacity(ext_len);

    // Odd reflection left
    let x0 = input[0];
    for i in (1..=padlen).rev() {
        buf.push(2.0 * x0 - input[i]);
    }
    buf.extend_from_slice(input);
    // Odd reflection right
    let xn = input[n - 1];
    for i in 1..=padlen {
        buf.push(2.0 * xn - input[n - 1 - i]);
    }

    // Forward pass with cascaded steady-state zi scaled properly per section (exact SciPy sosfilt_zi)
    let mut cur_scale = buf[0];
    for sec in sos {
        let (zi1, zi2) = sos_step_zi(sec);
        let mut z1 = zi1 * cur_scale;
        let mut z2 = zi2 * cur_scale;
        let denom = 1.0 + sec.a1 + sec.a2;
        let dc_gain = if denom.abs() > 1e-12 {
            (sec.b0 + sec.b1 + sec.b2) / denom
        } else {
            0.0
        };
        cur_scale *= dc_gain;
        for s in buf.iter_mut() {
            *s = sec.process_sample(*s, &mut z1, &mut z2);
        }
    }

    // Backward pass with cascaded steady-state zi
    let mut cur_scale_rev = buf[ext_len - 1];
    for sec in sos {
        let (zi1, zi2) = sos_step_zi(sec);
        let mut z1 = zi1 * cur_scale_rev;
        let mut z2 = zi2 * cur_scale_rev;
        let denom = 1.0 + sec.a1 + sec.a2;
        let dc_gain = if denom.abs() > 1e-12 {
            (sec.b0 + sec.b1 + sec.b2) / denom
        } else {
            0.0
        };
        cur_scale_rev *= dc_gain;
        for s in buf.iter_mut().rev() {
            *s = sec.process_sample(*s, &mut z1, &mut z2);
        }
    }

    buf[padlen..padlen + n].to_vec()
}

/// Parallel stereo zero-phase `sosfiltfilt`.
pub fn sosfiltfilt_stereo(sos: &[Sos], left: &[f64], right: &[f64]) -> (Vec<f64>, Vec<f64>) {
    rayon::join(|| sosfiltfilt_1d(sos, left), || sosfiltfilt_1d(sos, right))
}

/// O(N) centered 1D uniform moving average filter with edge clamping (matches `scipy.ndimage.uniform_filter1d(..., mode='nearest')`).
pub fn uniform_filter1d(input: &[f64], size: usize) -> Vec<f64> {
    let n = input.len();
    if n == 0 || size <= 1 {
        return input.to_vec();
    }
    let half_left = size / 2;
    let half_right = size - 1 - half_left;
    let inv = 1.0 / (size as f64);

    // Build prefix sum over clamped extended indices
    let mut out = vec![0.0_f64; n];
    let mut sum = 0.0_f64;
    for k in 0..size {
        let idx = (k as isize - half_left as isize).clamp(0, (n - 1) as isize) as usize;
        sum += input[idx];
    }
    out[0] = sum * inv;

    for i in 1..n {
        let rem_idx = (i as isize - 1 - half_left as isize).clamp(0, (n - 1) as isize) as usize;
        let add_idx = (i as isize + half_right as isize).clamp(0, (n - 1) as isize) as usize;
        sum += input[add_idx] - input[rem_idx];
        out[i] = sum * inv;
    }
    out
}

/// O(N) centered 1D sliding minimum filter using monotonic deque (matches `scipy.ndimage.minimum_filter1d(..., mode='nearest')`).
pub fn minimum_filter1d(input: &[f64], size: usize) -> Vec<f64> {
    let n = input.len();
    if n == 0 || size <= 1 {
        return input.to_vec();
    }
    let half_left = size / 2;
    let half_right = size - 1 - half_left;

    let mut out = vec![0.0_f64; n];
    let mut dq: VecDeque<(usize, f64)> = VecDeque::with_capacity(size + 2);

    // Seed initial window [0..=half_right] (clamped left copies input[0] which is identical)
    let first_end = half_right.min(n - 1);
    for j in 0..=first_end {
        let v = input[j];
        while let Some(&(_, back_v)) = dq.back() {
            if back_v >= v {
                dq.pop_back();
            } else {
                break;
            }
        }
        dq.push_back((j, v));
    }
    out[0] = dq.front().unwrap().1;

    for i in 1..n {
        let win_start = i.saturating_sub(half_left);
        let win_end = (i + half_right).min(n - 1);
        if i + half_right < n {
            let v = input[win_end];
            while let Some(&(_, back_v)) = dq.back() {
                if back_v >= v {
                    dq.pop_back();
                } else {
                    break;
                }
            }
            dq.push_back((win_end, v));
        }
        while let Some(&(front_idx, _)) = dq.front() {
            if front_idx < win_start {
                dq.pop_front();
            } else {
                break;
            }
        }
        out[i] = dq.front().unwrap().1;
    }
    out
}

/// Separable 2D uniform filter on row-major `[rows x cols]` array (matches `scipy.ndimage.uniform_filter(..., mode='nearest')`).
pub fn uniform_filter2d(data: &[f64], rows: usize, cols: usize, win_r: usize, win_c: usize) -> Vec<f64> {
    if rows == 0 || cols == 0 {
        return Vec::new();
    }
    // Pass 1: horizontal along each row (parallelized across rows)
    let mut tmp = vec![0.0_f64; rows * cols];
    tmp.par_chunks_mut(cols)
        .enumerate()
        .for_each(|(r, dst_row)| {
            let src_row = &data[r * cols..(r + 1) * cols];
            let filt = uniform_filter1d(src_row, win_c);
            dst_row.copy_from_slice(&filt);
        });

    if win_r <= 1 {
        return tmp;
    }

    // Pass 2: vertical along each column
    let half_top = win_r / 2;
    let half_bot = win_r - 1 - half_top;
    let inv = 1.0 / (win_r as f64);
    let mut out = vec![0.0_f64; rows * cols];

    // Parallelize across row stripes or columns — cols can be huge (thousands of frames),
    // parallelize over chunks of columns for cache friendliness.
    let col_block = 64;
    let n_blocks = (cols + col_block - 1) / col_block;
    let col_results: Vec<(usize, usize, Vec<f64>)> = (0..n_blocks)
        .into_par_iter()
        .map(|b| {
            let c0 = b * col_block;
            let c1 = (c0 + col_block).min(cols);
            let w = c1 - c0;
            let mut block_out = vec![0.0_f64; rows * w];
            let mut col_sum = vec![0.0_f64; w];

            for k in 0..win_r {
                let r = (k as isize - half_top as isize).clamp(0, (rows - 1) as isize) as usize;
                let row_slice = &tmp[r * cols + c0..r * cols + c1];
                for j in 0..w {
                    col_sum[j] += row_slice[j];
                }
            }
            for j in 0..w {
                block_out[j] = col_sum[j] * inv;
            }
            for r in 1..rows {
                let rem_r = (r as isize - 1 - half_top as isize).clamp(0, (rows - 1) as isize) as usize;
                let add_r = (r as isize + half_bot as isize).clamp(0, (rows - 1) as isize) as usize;
                let rem_s = &tmp[rem_r * cols + c0..rem_r * cols + c1];
                let add_s = &tmp[add_r * cols + c0..add_r * cols + c1];
                let dst = &mut block_out[r * w..(r + 1) * w];
                for j in 0..w {
                    col_sum[j] += add_s[j] - rem_s[j];
                    dst[j] = col_sum[j] * inv;
                }
            }
            (c0, w, block_out)
        })
        .collect();

    for (c0, w, block_out) in col_results {
        for r in 0..rows {
            out[r * cols + c0..r * cols + c0 + w]
                .copy_from_slice(&block_out[r * w..(r + 1) * w]);
        }
    }
    out
}

/// Modified Bessel function of the first kind I_0(x) for Kaiser window.
#[inline]
pub fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0_f64;
    let mut term = 1.0_f64;
    let half_x = 0.5 * x;
    for k in 1..=32 {
        let ratio = half_x / (k as f64);
        term *= ratio * ratio;
        sum += term;
        if term < 1e-16 * sum {
            break;
        }
    }
    sum
}

/// Type-I Linear-Phase Kaiser-Windowed Lowpass FIR (`scipy.signal.firwin(numtaps, cutoff, window=('kaiser', beta))`).
pub fn firwin_kaiser(mut numtaps: usize, cutoff_norm: f64, beta: f64) -> Vec<f64> {
    if numtaps % 2 == 0 {
        numtaps += 1;
    }
    let m = (numtaps - 1) as f64;
    let alpha = 0.5 * m;
    let denom_i0 = bessel_i0(beta);
    let mut h = vec![0.0_f64; numtaps];
    let mut sum = 0.0_f64;

    for i in 0..numtaps {
        let n = i as f64 - alpha;
        let sinc = if n.abs() < 1e-12 {
            cutoff_norm
        } else {
            (PI * cutoff_norm * n).sin() / (PI * n)
        };
        let r = (2.0 * i as f64 / m) - 1.0;
        let w = bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / denom_i0;
        h[i] = sinc * w;
        sum += h[i];
    }
    if sum.abs() > 1e-15 {
        for v in h.iter_mut() {
            *v /= sum;
        }
    }
    h
}

/// Exact zero-phase centered FFT convolution (`mode='same'`, matching `scipy.signal.fftconvolve(x, h, mode='same')`)
/// using Overlap-Save with `realfft` for low memory and blazing speed on multi-minute tracks.
pub fn fftconvolve_same_1d(signal: &[f64], kernel: &[f64]) -> Vec<f64> {
    let n = signal.len();
    let m = kernel.len();
    if n == 0 || m == 0 {
        return Vec::new();
    }
    let delay = (m - 1) / 2;

    // Pick FFT block size >= 8 * m (power of 2) for optimal cache & throughput
    let mut fft_len = 4096usize;
    while fft_len < m * 8 {
        fft_len *= 2;
    }
    let step = fft_len - (m - 1);

    let mut planner = RealFftPlanner::<f64>::new();
    let r2c = planner.plan_fft_forward(fft_len);
    let c2r = planner.plan_fft_inverse(fft_len);

    // Precompute kernel spectrum
    let mut k_buf = vec![0.0_f64; fft_len];
    k_buf[..m].copy_from_slice(kernel);
    let mut k_spec = r2c.make_output_vec();
    let mut scratch_f = r2c.make_scratch_vec();
    r2c.process_with_scratch(&mut k_buf, &mut k_spec, &mut scratch_f)
        .unwrap();

    let inv_fft = 1.0 / (fft_len as f64);
    for c in k_spec.iter_mut() {
        *c *= inv_fft;
    }

    // Full linear convolution length is n + m - 1; we want indices [delay .. delay + n]
    let full_len = n + m - 1;
    let n_blocks = (full_len + step - 1) / step;

    // Process blocks in parallel with rayon for long tracks (> 2 blocks)
    let block_outputs: Vec<(usize, Vec<f64>)> = (0..n_blocks)
        .into_par_iter()
        .map(|b| {
            let out_start = b * step;
            let mut x_buf = vec![0.0_f64; fft_len];
            // Overlap-save needs input [out_start - (m - 1) .. out_start + step]
            let in_origin = out_start as isize - (m as isize - 1);
            for i in 0..fft_len {
                let idx = in_origin + i as isize;
                if idx >= 0 && (idx as usize) < n {
                    x_buf[i] = signal[idx as usize];
                }
            }
            let mut spec = r2c.make_output_vec();
            let mut sf = r2c.make_scratch_vec();
            let mut si = c2r.make_scratch_vec();
            r2c.process_with_scratch(&mut x_buf, &mut spec, &mut sf).unwrap();
            for (s, &k) in spec.iter_mut().zip(k_spec.iter()) {
                *s *= k;
            }
            let mut y_buf = c2r.make_output_vec();
            c2r.process_with_scratch(&mut spec, &mut y_buf, &mut si).unwrap();
            let valid_len = step.min(full_len - out_start);
            let valid = y_buf[(m - 1)..(m - 1 + valid_len)].to_vec();
            (out_start, valid)
        })
        .collect();

    let mut out = vec![0.0_f64; n];
    for (out_start, valid) in block_outputs {
        let block_end = out_start + valid.len();
        let copy_start = out_start.max(delay);
        let copy_end = block_end.min(delay + n);
        if copy_start < copy_end {
            let src_off = copy_start - out_start;
            let dst_off = copy_start - delay;
            let len = copy_end - copy_start;
            out[dst_off..dst_off + len].copy_from_slice(&valid[src_off..src_off + len]);
        }
    }
    out
}

/// Build Kaiser-windowed polyphase Sinc bank of `phases` x `taps_per_phase`.
/// Used for ITU-R BS.1770 4x True Peak (4x12 = 48 taps) and 8x Oversampled Hard Clipper (8x16 = 128 taps).
pub fn build_polyphase_sinc(phases: usize, taps_per_phase: usize, beta: f64) -> Vec<Vec<f64>> {
    let total_taps = phases * taps_per_phase;
    let half = 0.5 * (total_taps - 1) as f64;
    let denom = bessel_i0(beta);
    let mut bank = vec![vec![0.0_f64; taps_per_phase]; phases];

    for p in 0..phases {
        let mut phase_sum = 0.0_f64;
        for t in 0..taps_per_phase {
            let idx = (t * phases + p) as f64;
            let x = (idx - half) / (phases as f64);
            let sinc = if x.abs() < 1e-12 {
                1.0
            } else {
                (PI * x).sin() / (PI * x)
            };
            let r = (idx - half) / half;
            let w = bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / denom;
            let coeff = sinc * w;
            bank[p][t] = coeff;
            phase_sum += coeff;
        }
        if phase_sum.abs() > 1e-12 {
            for c in bank[p].iter_mut() {
                *c /= phase_sum;
            }
        }
    }
    bank
}

/// Compute percentile `p` in [0.0, 100.0] using linear interpolation (matches `np.percentile`).
pub fn percentile(values: &[f64], p: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if sorted.is_empty() {
        return 0.0;
    }
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let pos = (p.clamp(0.0, 100.0) / 100.0) * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

//! Real-Time Acoustic Monitoring Simulator v3 (STUDIO — STAGE — CLUB)
//!
//! Signal flow (per sample, zero heap allocations inside `process_interleaved_inplace`):
//! 1. Safe Headroom pad (applied to bypass AND simulation so A/B stays loudness-neutral)
//! 2. Speaker Voicing EQ (4 series RBJ bands)
//! 3. Smooth ISO-style air absorption (high-shelf @ 7.5 kHz + gentle 1st-order LPF)
//! 4. Monitor Tone Trim (warmth / de-harsh high-shelf @ 4.5 kHz)
//! 5. Zero-latency UPOLA stereo convolution (dry/wet)
//! 6. Mono-neutral headphone crossfeed (head-shadow 1st-order LPF + 240 us ITD)
//! 7. Makeup gain + optional PA drive
//! 8. Diagnostic monitor solos (15 ms clickless crossfade)
//! 9. Lookahead (1.5 ms) brickwall limiter = PA limiter + always-on output safety ceiling
//!    (constant latency, so engaging/disengaging never clicks).

use crate::filters::{butter_highpass_sos, butter_lowpass_sos, design_highshelf_sos, design_peaking_sos, Sos};
use num_complex::Complex32;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use std::f64::consts::PI;
use std::sync::Arc;

const PART_SIZE: usize = 512;
const FFT_SIZE: usize = PART_SIZE * 2; // 1024
const FREQ_BINS: usize = PART_SIZE + 1; // 513
const MAX_IR_SAMPLES: usize = 48000 * 6; // Up to 6 seconds stereo IR @ 48 kHz (or 3s @ 96 kHz)

/// Air absorption high-shelf corner (must match `scripts/generate_club_stage_irs.py`).
pub const AIR_SHELF_HZ: f64 = 7500.0;
const AIR_SHELF_Q: f64 = 0.60;
/// Monitor tone trim high-shelf corner (warmth / de-harsh).
pub const TONE_SHELF_HZ: f64 = 4500.0;
const TONE_SHELF_Q: f64 = 0.60;
/// Crossfeed head-shadow lowpass corner and interaural time difference.
const CROSSFEED_LPF_HZ: f64 = 700.0;
const CROSSFEED_ITD_S: f64 = 0.00024;
/// Lookahead window of the output limiter.
const LIMITER_LOOKAHEAD_S: f64 = 0.0015;

/// Bilinear 1st-order lowpass (6 dB/oct) expressed as an SOS section.
pub fn onepole_lowpass_sos(freq_hz: f64, sr: f64) -> Sos {
    let k = (PI * (freq_hz / sr).clamp(1e-4, 0.49)).tan();
    let b0 = k / (1.0 + k);
    Sos {
        b0,
        b1: b0,
        b2: 0.0,
        a1: (k - 1.0) / (k + 1.0),
        a2: 0.0,
    }
}

/// Filter band type for Speaker Voicing Parametric EQ.
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpeakerEqBandType {
    Disabled = 0,
    Peaking = 1,
    LowShelf = 2,
    HighShelf = 3,
}

impl SpeakerEqBandType {
    pub fn from_i32(v: i32) -> Self {
        match v {
            1 => Self::Peaking,
            2 => Self::LowShelf,
            3 => Self::HighShelf,
            _ => Self::Disabled,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SpeakerEqBand {
    pub band_type: SpeakerEqBandType,
    pub freq_hz: f64,
    pub q: f64,
    pub gain_db: f64,
}

impl Default for SpeakerEqBand {
    fn default() -> Self {
        Self {
            band_type: SpeakerEqBandType::Disabled,
            freq_hz: 1000.0,
            q: 0.7071,
            gain_db: 0.0,
        }
    }
}

/// Diagnostic Solo / Monitor Mode (with 15 ms clickless crossfade).
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiagnosticMonitorMode {
    Full = 0,
    SoloSub150 = 1,
    KickSub30To120 = 2,
    HarshnessFocus = 3,
    MonoSum = 4,
    MidOnly = 5,
    SideOnly = 6,
}

impl DiagnosticMonitorMode {
    pub fn from_i32(v: i32) -> Self {
        match v {
            1 => Self::SoloSub150,
            2 => Self::KickSub30To120,
            3 => Self::HarshnessFocus,
            4 => Self::MonoSum,
            5 => Self::MidOnly,
            6 => Self::SideOnly,
            _ => Self::Full,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ClubStageParams {
    pub sim_enabled: bool,
    pub wet_ratio: f32,
    pub makeup_gain_db: f32,
    /// Headphone crossfeed amount [0 .. 0.35] (0 = loudspeaker monitoring).
    pub crossfeed: f32,
    /// Gentle 1st-order air-absorption LPF corner (bypassed when >= 0.45 * sr).
    pub air_lpf_hz: f64,
    /// Air-absorption high-shelf gain @ 7.5 kHz (dB, <= 0).
    pub air_shelf_db: f64,
    /// Monitor tone trim high-shelf gain @ 4.5 kHz (dB, -6 .. +3).
    pub tone_trim_db: f64,
    /// Safe headroom pad applied to the whole monitor path (dB, -12 .. 0).
    pub headroom_db: f32,
    pub pa_limiter_enabled: bool,
    pub pa_drive_db: f32,
    pub pa_ceiling_db: f32,
    /// Always-on output safety limiter (prevents any WASAPI/DAC clipping).
    pub safety_limiter_enabled: bool,
    pub safety_ceiling_db: f32,
    pub diagnostic_mode: DiagnosticMonitorMode,
    pub eq_bands: [SpeakerEqBand; 4],
}

impl Default for ClubStageParams {
    fn default() -> Self {
        Self {
            sim_enabled: false,
            wet_ratio: 0.25,
            makeup_gain_db: 0.0,
            crossfeed: 0.0,
            air_lpf_hz: 22000.0,
            air_shelf_db: 0.0,
            tone_trim_db: 0.0,
            headroom_db: 0.0,
            pa_limiter_enabled: false,
            pa_drive_db: 0.0,
            pa_ceiling_db: -0.5,
            safety_limiter_enabled: true,
            safety_ceiling_db: -0.5,
            diagnostic_mode: DiagnosticMonitorMode::Full,
            eq_bands: [SpeakerEqBand::default(); 4],
        }
    }
}

/// Zero-allocation lookahead brickwall limiter:
/// gain = release-smoothed( box-average_W( sliding-min_W( needed_gain ) ) ), audio delayed by W-1.
/// The min-then-box construction guarantees the applied gain at every peak is <= the gain that peak
/// needs, so output never exceeds the ceiling, while the gain itself is a smooth W-sample ramp
/// (no 1-sample gain steps -> no waveshaping distortion).
struct LookaheadLimiter {
    w: usize,
    n: u64,
    // Audio delay ring (W slots -> W-1 samples delay)
    dl_l: Vec<f32>,
    dl_r: Vec<f32>,
    dl_pos: usize,
    // Monotonic deque (sliding minimum) in a fixed ring
    dq_idx: Vec<u64>,
    dq_val: Vec<f32>,
    dq_head: usize,
    dq_len: usize,
    // Box average of the min-held gain
    box_ring: Vec<f32>,
    box_pos: usize,
    box_sum: f64,
    env: f32,
    release: f32,
}

impl LookaheadLimiter {
    fn new(sr: f64) -> Self {
        let w = ((LIMITER_LOOKAHEAD_S * sr).round() as usize).max(16);
        Self {
            w,
            n: 0,
            dl_l: vec![0.0; w],
            dl_r: vec![0.0; w],
            dl_pos: 0,
            dq_idx: vec![0; w + 1],
            dq_val: vec![1.0; w + 1],
            dq_head: 0,
            dq_len: 0,
            box_ring: vec![1.0; w],
            box_pos: 0,
            box_sum: w as f64,
            env: 1.0,
            release: (-1.0 / (0.060 * sr)).exp() as f32,
        }
    }

    fn reset(&mut self) {
        self.n = 0;
        self.dl_l.fill(0.0);
        self.dl_r.fill(0.0);
        self.dl_pos = 0;
        self.dq_head = 0;
        self.dq_len = 0;
        self.box_ring.fill(1.0);
        self.box_pos = 0;
        self.box_sum = self.w as f64;
        self.env = 1.0;
    }

    #[inline]
    fn process(&mut self, l: f32, r: f32, ceiling: Option<f32>) -> (f32, f32, f32) {
        let needed = match ceiling {
            Some(c) => {
                let peak = l.abs().max(r.abs());
                if peak > c { c / peak } else { 1.0 }
            }
            None => 1.0,
        };

        // Sliding minimum over the last W needed-gain values
        let cap = self.dq_idx.len();
        while self.dq_len > 0 {
            let back = (self.dq_head + self.dq_len - 1) % cap;
            if self.dq_val[back] >= needed {
                self.dq_len -= 1;
            } else {
                break;
            }
        }
        let slot = (self.dq_head + self.dq_len) % cap;
        self.dq_idx[slot] = self.n;
        self.dq_val[slot] = needed;
        self.dq_len += 1;
        let w = self.w as u64;
        while self.dq_len > 0 && self.dq_idx[self.dq_head] + w <= self.n {
            self.dq_head = (self.dq_head + 1) % cap;
            self.dq_len -= 1;
        }
        let m = self.dq_val[self.dq_head];

        // Box average over W min-held values
        self.box_sum += (m - self.box_ring[self.box_pos]) as f64;
        self.box_ring[self.box_pos] = m;
        self.box_pos = if self.box_pos + 1 == self.w { 0 } else { self.box_pos + 1 };
        let s = ((self.box_sum / self.w as f64) as f32).min(1.0);

        // Instant (already ramped) attack, smooth release
        self.env = if s < self.env { s } else { s + (self.env - s) * self.release };

        // W-1 sample audio delay
        self.dl_l[self.dl_pos] = l;
        self.dl_r[self.dl_pos] = r;
        self.dl_pos = if self.dl_pos + 1 == self.w { 0 } else { self.dl_pos + 1 };
        let out_l = self.dl_l[self.dl_pos] * self.env;
        let out_r = self.dl_r[self.dl_pos] * self.env;

        self.n += 1;
        (out_l, out_r, self.env)
    }
}

/// Design RBJ Low-Shelf EQ SOS matching Python `design_biquad_sos("low_shelf", ...)`.
pub fn design_lowshelf_sos(freq_hz: f64, q: f64, gain_db: f64, sr: f64) -> Vec<Sos> {
    let a = 10.0_f64.powf(gain_db / 40.0);
    let w0 = 2.0 * PI * (freq_hz / sr).clamp(1e-4, 0.49);
    let cos_w0 = w0.cos();
    let sin_w0 = w0.sin();
    let alpha = sin_w0 / (2.0 * q.max(0.1));
    let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;

    let b0 = a * ((a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha);
    let b1 = 2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w0);
    let b2 = a * ((a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha);
    let a0 = (a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha;
    let a1 = -2.0 * ((a - 1.0) + (a + 1.0) * cos_w0);
    let a2 = (a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha;

    vec![Sos {
        b0: b0 / a0,
        b1: b1 / a0,
        b2: b2 / a0,
        a1: a1 / a0,
        a2: a2 / a0,
    }]
}

#[derive(Clone)]
struct BiquadCascade {
    sections: Vec<Sos>,
    z1: Vec<f64>,
    z2: Vec<f64>,
}

impl BiquadCascade {
    fn empty() -> Self {
        Self {
            sections: Vec::new(),
            z1: Vec::new(),
            z2: Vec::new(),
        }
    }

    fn from_sos(sections: Vec<Sos>) -> Self {
        let n = sections.len();
        Self {
            sections,
            z1: vec![0.0; n],
            z2: vec![0.0; n],
        }
    }

    fn update_sos(&mut self, sections: Vec<Sos>) {
        if self.sections.len() != sections.len() {
            self.z1 = vec![0.0; sections.len()];
            self.z2 = vec![0.0; sections.len()];
        }
        self.sections = sections;
    }

    #[inline]
    fn process(&mut self, mut x: f64) -> f64 {
        for i in 0..self.sections.len() {
            x = self.sections[i].process_sample(x, &mut self.z1[i], &mut self.z2[i]);
        }
        x
    }

    fn reset(&mut self) {
        self.z1.fill(0.0);
        self.z2.fill(0.0);
    }
}

/// Zero-Latency Single-Channel Hybrid Convolver:
/// - Partition 0 (`0 .. PART_SIZE`): Direct contiguous dot-product FIR (0 samples latency, AVX2 auto-vectorized)
/// - Partitions `1 .. P-1` (`PART_SIZE .. L`): Uniform Partitioned Overlap-Add in FFT domain (`realfft`)
struct ZeroLatencyChannelConvolver {
    r2c: Arc<dyn RealToComplex<f32>>,
    c2r: Arc<dyn ComplexToReal<f32>>,
    has_ir: bool,

    // Direct FIR head (`PART_SIZE` taps, reversed for contiguous forward SIMD dot-product)
    head_rev: [f32; PART_SIZE],
    head_len: usize,
    // Dual-mirrored input history buffer of size 2 * PART_SIZE so any window of length PART_SIZE is contiguous!
    hist_mirror: [f32; PART_SIZE * 2],
    hist_pos: usize,

    // Partitioned FFT tail (`p = 1 .. num_tail_parts`)
    tail_parts_fft: Vec<Vec<Complex32>>,
    fdl: Vec<Vec<Complex32>>,
    fdl_write: usize,

    // Current block input collector & precomputed tail output + overlap
    in_block: [f32; PART_SIZE],
    block_pos: usize,
    tail_out: [f32; PART_SIZE],
    overlap: [f32; PART_SIZE],

    // Pre-allocated FFT scratch buffers (zero runtime allocations!)
    fft_time_buf: Vec<f32>,
    fft_spec_buf: Vec<Complex32>,
    fft_acc_buf: Vec<Complex32>,
    r2c_scratch: Vec<Complex32>,
    c2r_scratch: Vec<Complex32>,
}

impl ZeroLatencyChannelConvolver {
    fn new(r2c: Arc<dyn RealToComplex<f32>>, c2r: Arc<dyn ComplexToReal<f32>>) -> Self {
        let r2c_scratch = r2c.make_scratch_vec();
        let c2r_scratch = c2r.make_scratch_vec();
        Self {
            r2c,
            c2r,
            has_ir: false,
            head_rev: [0.0; PART_SIZE],
            head_len: 0,
            hist_mirror: [0.0; PART_SIZE * 2],
            hist_pos: 0,
            tail_parts_fft: Vec::new(),
            fdl: Vec::new(),
            fdl_write: 0,
            in_block: [0.0; PART_SIZE],
            block_pos: 0,
            tail_out: [0.0; PART_SIZE],
            overlap: [0.0; PART_SIZE],
            fft_time_buf: vec![0.0; FFT_SIZE],
            fft_spec_buf: vec![Complex32::new(0.0, 0.0); FREQ_BINS],
            fft_acc_buf: vec![Complex32::new(0.0, 0.0); FREQ_BINS],
            r2c_scratch,
            c2r_scratch,
        }
    }

    fn load_ir(&mut self, ir: &[f32]) {
        self.reset();
        if ir.is_empty() {
            self.has_ir = false;
            self.head_len = 0;
            self.tail_parts_fft.clear();
            self.fdl.clear();
            return;
        }

        let capped_len = ir.len().min(MAX_IR_SAMPLES);
        let ir = &ir[..capped_len];
        self.has_ir = true;

        // 1. Direct FIR Head: h[0 .. min(L, PART_SIZE)], stored reversed at the tail of `head_rev`
        let h_len = capped_len.min(PART_SIZE);
        self.head_len = h_len;
        self.head_rev.fill(0.0);
        for k in 0..h_len {
            // In contiguous slice `hist_mirror[start .. start + PART_SIZE]`,
            // index `PART_SIZE - 1` is current sample x[n], and `PART_SIZE - 1 - k` is x[n - k]!
            self.head_rev[PART_SIZE - 1 - k] = ir[k];
        }

        // 2. Partitioned FFT Tail: partitions p = 1 .. P-1 covering ir[PART_SIZE .. capped_len]
        self.tail_parts_fft.clear();
        self.fdl.clear();
        if capped_len > PART_SIZE {
            let tail_slice = &ir[PART_SIZE..];
            let num_tail = (tail_slice.len() + PART_SIZE - 1) / PART_SIZE;
            self.tail_parts_fft.reserve(num_tail);
            self.fdl.reserve(num_tail);

            let norm = 1.0 / (FFT_SIZE as f32);
            for p in 0..num_tail {
                let start = p * PART_SIZE;
                let end = (start + PART_SIZE).min(tail_slice.len());
                self.fft_time_buf.fill(0.0);
                // Pre-scale IR spectrum by 1/FFT_SIZE so inverse FFT needs no per-sample division!
                for (dst, &src) in self.fft_time_buf[..(end - start)].iter_mut().zip(&tail_slice[start..end]) {
                    *dst = src * norm;
                }
                let mut part_spec = vec![Complex32::new(0.0, 0.0); FREQ_BINS];
                let _ = self.r2c.process_with_scratch(&mut self.fft_time_buf, &mut part_spec, &mut self.r2c_scratch);
                self.tail_parts_fft.push(part_spec);
                self.fdl.push(vec![Complex32::new(0.0, 0.0); FREQ_BINS]);
            }
        }
    }

    fn reset(&mut self) {
        self.hist_mirror.fill(0.0);
        self.hist_pos = 0;
        for slot in &mut self.fdl {
            slot.fill(Complex32::new(0.0, 0.0));
        }
        self.fdl_write = 0;
        self.in_block.fill(0.0);
        self.block_pos = 0;
        self.tail_out.fill(0.0);
        self.overlap.fill(0.0);
    }

    #[inline]
    fn process_sample(&mut self, x: f32) -> f32 {
        if !self.has_ir {
            return 0.0;
        }

        // Write into mirrored history ring buffer so `[write_idx + 1 - PART_SIZE ..= write_idx]` is contiguous
        let w = self.hist_pos;
        self.hist_mirror[w] = x;
        self.hist_mirror[w + PART_SIZE] = x;

        let slice_start = w + 1;
        let x_win = &self.hist_mirror[slice_start..(slice_start + PART_SIZE)];
        self.hist_pos = if w + 1 == PART_SIZE { 0 } else { w + 1 };

        // SIMD auto-vectorized dot product for Partition 0 (0 latency!)
        let start_tap = PART_SIZE - self.head_len;
        let mut acc_head = 0.0_f32;
        let a_slice = &x_win[start_tap..PART_SIZE];
        let b_slice = &self.head_rev[start_tap..PART_SIZE];
        for i in 0..a_slice.len() {
            acc_head += a_slice[i] * b_slice[i];
        }

        let bpos = self.block_pos;
        let y = acc_head + self.tail_out[bpos];
        self.in_block[bpos] = x;

        if bpos + 1 == PART_SIZE {
            self.block_pos = 0;
            self.advance_tail_partition();
        } else {
            self.block_pos = bpos + 1;
        }

        y
    }

    fn advance_tail_partition(&mut self) {
        let num_tail = self.tail_parts_fft.len();
        if num_tail == 0 {
            return;
        }

        // 1. Forward FFT of completed input block `[in_block, 0..0]`
        self.fft_time_buf[..PART_SIZE].copy_from_slice(&self.in_block);
        self.fft_time_buf[PART_SIZE..].fill(0.0);
        let _ = self.r2c.process_with_scratch(
            &mut self.fft_time_buf,
            &mut self.fft_spec_buf,
            &mut self.r2c_scratch,
        );

        // Store into FDL at `fdl_write` (represents block m-1, i.e., p=1 delay!)
        self.fdl[self.fdl_write].copy_from_slice(&self.fft_spec_buf);

        // 2. Complex multiply-accumulate across all tail partitions p = 0..num_tail-1
        self.fft_acc_buf.fill(Complex32::new(0.0, 0.0));
        let mut fdl_idx = self.fdl_write;
        for p in 0..num_tail {
            let x_spec = &self.fdl[fdl_idx];
            let h_spec = &self.tail_parts_fft[p];
            for bin in 0..FREQ_BINS {
                self.fft_acc_buf[bin] += x_spec[bin] * h_spec[bin];
            }
            fdl_idx = if fdl_idx == 0 { num_tail - 1 } else { fdl_idx - 1 };
        }

        // Advance FDL circular pointer
        self.fdl_write = if self.fdl_write + 1 == num_tail {
            0
        } else {
            self.fdl_write + 1
        };

        // 3. Inverse Real FFT (note: `c2r` enforces DC/Nyquist purely real safeguard)
        self.fft_acc_buf[0].im = 0.0;
        self.fft_acc_buf[FREQ_BINS - 1].im = 0.0;
        let _ = self.c2r.process_with_scratch(
            &mut self.fft_acc_buf,
            &mut self.fft_time_buf,
            &mut self.c2r_scratch,
        );

        // 4. Overlap-Add for upcoming block `m`
        for i in 0..PART_SIZE {
            self.tail_out[i] = self.fft_time_buf[i] + self.overlap[i];
            self.overlap[i] = self.fft_time_buf[i + PART_SIZE];
        }
    }
}

struct StereoConvolverSlot {
    left: ZeroLatencyChannelConvolver,
    right: ZeroLatencyChannelConvolver,
}

impl StereoConvolverSlot {
    fn new(r2c: Arc<dyn RealToComplex<f32>>, c2r: Arc<dyn ComplexToReal<f32>>) -> Self {
        Self {
            left: ZeroLatencyChannelConvolver::new(r2c.clone(), c2r.clone()),
            right: ZeroLatencyChannelConvolver::new(r2c, c2r),
        }
    }

    fn load_ir(&mut self, ir_l: &[f32], ir_r: &[f32]) {
        self.left.load_ir(ir_l);
        self.right.load_ir(ir_r);
    }

    fn reset(&mut self) {
        self.left.reset();
        self.right.reset();
    }

    #[inline]
    fn has_ir(&self) -> bool {
        self.left.has_ir && self.right.has_ir
    }

    #[inline]
    fn process_stereo(&mut self, l: f32, r: f32) -> (f32, f32) {
        (self.left.process_sample(l), self.right.process_sample(r))
    }
}

/// Complete Real-Time Acoustic Monitoring Processor (STUDIO / STAGE / CLUB).
pub struct ClubStageSimulator {
    sr: f64,
    params: ClubStageParams,

    // Dual-slot convolver for 25 ms clickless speaker/IR switching
    slots: [StereoConvolverSlot; 2],
    active_slot: usize,
    ir_xfade_pos: usize,
    ir_xfade_len: usize,

    // Speaker Voicing EQ (4 sections) + Air/Tone cascade (air shelf, air LPF, tone shelf)
    eq_l: BiquadCascade,
    eq_r: BiquadCascade,
    air_l: BiquadCascade,
    air_r: BiquadCascade,

    // Mono-neutral crossfeed: head-shadow LPF per channel + ITD delay ring of the LPF output
    cf_lpf_l: BiquadCascade,
    cf_lpf_r: BiquadCascade,
    cf_delay_l: Vec<f32>,
    cf_delay_r: Vec<f32>,
    cf_delay_pos: usize,

    // Smoothed continuous parameters (one-pole ~15 ms)
    smooth_coeff: f32,
    cur_sim_mix: f32,
    target_sim_mix: f32,
    cur_wet: f32,
    target_wet: f32,
    cur_makeup_lin: f32,
    target_makeup_lin: f32,
    cur_crossfeed: f32,
    target_crossfeed: f32,
    cur_headroom_lin: f32,
    target_headroom_lin: f32,
    cur_pa_drive_lin: f32,
    target_pa_drive_lin: f32,

    // Output lookahead limiter (PA limiter + safety ceiling) & telemetry
    limiter: LookaheadLimiter,
    pa_ceiling_lin: f32,
    safety_ceiling_lin: f32,
    last_block_max_gr_db: f32,

    // Diagnostic Monitor Filters + 15 ms Mode Crossfade
    sub150_l: BiquadCascade,
    sub150_r: BiquadCascade,
    kick_hp_l: BiquadCascade,
    kick_hp_r: BiquadCascade,
    kick_lp_l: BiquadCascade,
    kick_lp_r: BiquadCascade,
    harsh_hp_l: BiquadCascade,
    harsh_hp_r: BiquadCascade,
    harsh_peak_l: BiquadCascade,
    harsh_peak_r: BiquadCascade,

    active_diag: DiagnosticMonitorMode,
    prev_diag: DiagnosticMonitorMode,
    diag_xfade_pos: usize,
    diag_xfade_len: usize,
}

impl ClubStageSimulator {
    pub fn new(sample_rate: usize) -> Self {
        let sr_usize = sample_rate.clamp(8000, 192000);
        let sr = sr_usize as f64;
        let mut planner = RealFftPlanner::<f32>::new();
        let r2c = planner.plan_fft_forward(FFT_SIZE);
        let c2r = planner.plan_fft_inverse(FFT_SIZE);

        let itd_samples = ((CROSSFEED_ITD_S * sr).round() as usize).max(1);
        let nyq = 0.5 * sr;
        let smooth_coeff = (1.0 - (-1.0 / (0.005 * sr)).exp()) as f32;
        let xfade_15ms = ((0.015 * sr).round() as usize).max(32);
        let xfade_25ms = ((0.025 * sr).round() as usize).max(64);

        let cf_sos = vec![onepole_lowpass_sos(CROSSFEED_LPF_HZ, sr)];
        let sub150_sos = butter_lowpass_sos(4, (150.0 / nyq).min(0.45));
        let kick_hp_sos = butter_highpass_sos(3, (30.0 / nyq).min(0.45));
        let kick_lp_sos = butter_lowpass_sos(4, (120.0 / nyq).min(0.45));
        // Harshness Audit: High-pass > 2.0 kHz + presence spotlight @ 3.6 kHz & air spotlight
        let harsh_hp_sos = butter_highpass_sos(2, (2000.0 / nyq).min(0.45));
        let mut harsh_eq_sos = design_peaking_sos(3600.0, 1.0, 3.0, sr);
        if 13500.0 < nyq * 0.92 {
            harsh_eq_sos.extend(design_highshelf_sos(12500.0, 0.75, 3.5, sr));
        }

        let mut sim = Self {
            sr,
            params: ClubStageParams::default(),
            slots: [
                StereoConvolverSlot::new(r2c.clone(), c2r.clone()),
                StereoConvolverSlot::new(r2c, c2r),
            ],
            active_slot: 0,
            ir_xfade_pos: xfade_25ms,
            ir_xfade_len: xfade_25ms,
            eq_l: BiquadCascade::empty(),
            eq_r: BiquadCascade::empty(),
            air_l: BiquadCascade::empty(),
            air_r: BiquadCascade::empty(),
            cf_lpf_l: BiquadCascade::from_sos(cf_sos.clone()),
            cf_lpf_r: BiquadCascade::from_sos(cf_sos),
            cf_delay_l: vec![0.0; itd_samples],
            cf_delay_r: vec![0.0; itd_samples],
            cf_delay_pos: 0,
            smooth_coeff,
            cur_sim_mix: 0.0,
            target_sim_mix: 0.0,
            cur_wet: 0.25,
            target_wet: 0.25,
            cur_makeup_lin: 1.0,
            target_makeup_lin: 1.0,
            cur_crossfeed: 0.0,
            target_crossfeed: 0.0,
            cur_headroom_lin: 1.0,
            target_headroom_lin: 1.0,
            cur_pa_drive_lin: 1.0,
            target_pa_drive_lin: 1.0,
            limiter: LookaheadLimiter::new(sr),
            pa_ceiling_lin: 10.0_f32.powf(-0.5 / 20.0),
            safety_ceiling_lin: 10.0_f32.powf(-0.5 / 20.0),
            last_block_max_gr_db: 0.0,
            sub150_l: BiquadCascade::from_sos(sub150_sos.clone()),
            sub150_r: BiquadCascade::from_sos(sub150_sos),
            kick_hp_l: BiquadCascade::from_sos(kick_hp_sos.clone()),
            kick_hp_r: BiquadCascade::from_sos(kick_hp_sos),
            kick_lp_l: BiquadCascade::from_sos(kick_lp_sos.clone()),
            kick_lp_r: BiquadCascade::from_sos(kick_lp_sos),
            harsh_hp_l: BiquadCascade::from_sos(harsh_hp_sos.clone()),
            harsh_hp_r: BiquadCascade::from_sos(harsh_hp_sos),
            harsh_peak_l: BiquadCascade::from_sos(harsh_eq_sos.clone()),
            harsh_peak_r: BiquadCascade::from_sos(harsh_eq_sos),
            active_diag: DiagnosticMonitorMode::Full,
            prev_diag: DiagnosticMonitorMode::Full,
            diag_xfade_pos: xfade_15ms,
            diag_xfade_len: xfade_15ms,
        };
        sim.set_params(ClubStageParams::default());
        sim
    }

    /// Constant processing latency in samples (lookahead limiter delay).
    pub fn latency_samples(&self) -> usize {
        self.limiter.w - 1
    }

    /// Load a new Stereo Impulse Response into the alternate slot and trigger a 25 ms clickless crossfade!
    pub fn load_ir(&mut self, ir_l: &[f32], ir_r: &[f32]) {
        let next_slot = 1 - self.active_slot;
        self.slots[next_slot].load_ir(ir_l, ir_r);
        let prev_had_ir = self.slots[self.active_slot].has_ir();
        self.active_slot = next_slot;
        if prev_had_ir && self.cur_sim_mix > 0.01 {
            self.ir_xfade_pos = 0;
        } else {
            self.ir_xfade_pos = self.ir_xfade_len;
        }
    }

    pub fn set_params(&mut self, params: ClubStageParams) {
        let nyq = 0.5 * self.sr;

        // Fixed 4-section Speaker Voicing EQ so filter state never reallocates mid-wave
        let mut eq_sos = Vec::with_capacity(4);
        for b in &params.eq_bands {
            if b.band_type == SpeakerEqBandType::Disabled || b.gain_db.abs() < 1e-3 {
                eq_sos.push(Sos::identity());
                continue;
            }
            let f = b.freq_hz.clamp(18.0, nyq * 0.94);
            let q = b.q.clamp(0.15, 18.0);
            let g = b.gain_db.clamp(-24.0, 24.0);
            match b.band_type {
                SpeakerEqBandType::Peaking => eq_sos.extend(design_peaking_sos(f, q, g, self.sr)),
                SpeakerEqBandType::LowShelf => eq_sos.extend(design_lowshelf_sos(f, q, g, self.sr)),
                SpeakerEqBandType::HighShelf => eq_sos.extend(design_highshelf_sos(f, q, g, self.sr)),
                SpeakerEqBandType::Disabled => eq_sos.push(Sos::identity()),
            }
        }
        self.eq_l.update_sos(eq_sos.clone());
        self.eq_r.update_sos(eq_sos);

        // Fixed 3-section Air / Tone cascade
        let air_shelf_db = params.air_shelf_db.clamp(-12.0, 0.0);
        let tone_db = params.tone_trim_db.clamp(-6.0, 3.0);
        let mut air_sos = Vec::with_capacity(3);
        air_sos.push(if air_shelf_db.abs() > 1e-3 {
            design_highshelf_sos(AIR_SHELF_HZ.min(nyq * 0.8), AIR_SHELF_Q, air_shelf_db, self.sr)[0]
        } else {
            Sos::identity()
        });
        air_sos.push(if params.air_lpf_hz >= 2500.0 && params.air_lpf_hz < 0.45 * self.sr {
            onepole_lowpass_sos(params.air_lpf_hz, self.sr)
        } else {
            Sos::identity()
        });
        air_sos.push(if tone_db.abs() > 1e-3 {
            design_highshelf_sos(TONE_SHELF_HZ.min(nyq * 0.8), TONE_SHELF_Q, tone_db, self.sr)[0]
        } else {
            Sos::identity()
        });
        self.air_l.update_sos(air_sos.clone());
        self.air_r.update_sos(air_sos);

        // Smooth continuous targets
        self.target_sim_mix = if params.sim_enabled { 1.0 } else { 0.0 };
        self.target_wet = params.wet_ratio.clamp(0.0, 1.0);
        self.target_makeup_lin = 10.0_f32.powf(params.makeup_gain_db.clamp(-30.0, 18.0) / 20.0);
        self.target_crossfeed = params.crossfeed.clamp(0.0, 0.35);
        self.target_headroom_lin = 10.0_f32.powf(params.headroom_db.clamp(-12.0, 0.0) / 20.0);
        self.target_pa_drive_lin = if params.pa_limiter_enabled {
            10.0_f32.powf(params.pa_drive_db.clamp(-12.0, 15.0) / 20.0)
        } else {
            1.0
        };
        self.pa_ceiling_lin = 10.0_f32.powf(params.pa_ceiling_db.clamp(-12.0, 0.0) / 20.0);
        self.safety_ceiling_lin = 10.0_f32.powf(params.safety_ceiling_db.clamp(-6.0, 0.0) / 20.0);

        if params.diagnostic_mode != self.active_diag {
            self.prev_diag = self.active_diag;
            self.active_diag = params.diagnostic_mode;
            self.diag_xfade_pos = 0;
        }

        self.params = params;
    }

    pub fn reset(&mut self) {
        self.slots[0].reset();
        self.slots[1].reset();
        self.eq_l.reset();
        self.eq_r.reset();
        self.air_l.reset();
        self.air_r.reset();
        self.cf_lpf_l.reset();
        self.cf_lpf_r.reset();
        self.cf_delay_l.fill(0.0);
        self.cf_delay_r.fill(0.0);
        self.cf_delay_pos = 0;
        self.sub150_l.reset();
        self.sub150_r.reset();
        self.kick_hp_l.reset();
        self.kick_hp_r.reset();
        self.kick_lp_l.reset();
        self.kick_lp_r.reset();
        self.harsh_hp_l.reset();
        self.harsh_hp_r.reset();
        self.harsh_peak_l.reset();
        self.harsh_peak_r.reset();
        self.limiter.reset();
        self.last_block_max_gr_db = 0.0;
        self.ir_xfade_pos = self.ir_xfade_len;
        self.diag_xfade_pos = self.diag_xfade_len;
    }

    /// Most recent block's peak limiter gain reduction in negative dB (0.0 if no limiting occurred).
    pub fn last_pa_gain_reduction_db(&self) -> f32 {
        self.last_block_max_gr_db
    }

    #[inline]
    fn eval_diagnostic_sample(
        mode: DiagnosticMonitorMode,
        l: f32,
        r: f32,
        sub_l: f32,
        sub_r: f32,
        kick_l: f32,
        kick_r: f32,
        harsh_l: f32,
        harsh_r: f32,
    ) -> (f32, f32) {
        match mode {
            DiagnosticMonitorMode::Full => (l, r),
            DiagnosticMonitorMode::SoloSub150 => (sub_l, sub_r),
            DiagnosticMonitorMode::KickSub30To120 => (kick_l, kick_r),
            DiagnosticMonitorMode::HarshnessFocus => (harsh_l, harsh_r),
            DiagnosticMonitorMode::MonoSum | DiagnosticMonitorMode::MidOnly => {
                let m = 0.5 * (l + r);
                (m, m)
            }
            DiagnosticMonitorMode::SideOnly => {
                let s = 0.5 * (l - r);
                (s, -s)
            }
        }
    }

    /// Process interleaved stereo `f32` audio in-place with zero heap allocations.
    /// Returns the peak limiter gain reduction (in dB, `<= 0.0`) observed during this block.
    pub fn process_interleaved_inplace(&mut self, interleaved: &mut [f32]) -> f32 {
        let sc = self.smooth_coeff;
        let pa_on = self.params.pa_limiter_enabled && self.params.sim_enabled;
        let safety_on = self.params.safety_limiter_enabled;
        let ceiling = match (pa_on, safety_on) {
            (true, true) => Some(self.pa_ceiling_lin.min(self.safety_ceiling_lin)),
            (true, false) => Some(self.pa_ceiling_lin),
            (false, true) => Some(self.safety_ceiling_lin),
            (false, false) => None,
        };
        let itd_len = self.cf_delay_l.len();
        let mut min_limiter_gain = 1.0_f32;

        for frame in interleaved.chunks_exact_mut(2) {
            self.cur_sim_mix += sc * (self.target_sim_mix - self.cur_sim_mix);
            self.cur_wet += sc * (self.target_wet - self.cur_wet);
            self.cur_makeup_lin += sc * (self.target_makeup_lin - self.cur_makeup_lin);
            self.cur_crossfeed += sc * (self.target_crossfeed - self.cur_crossfeed);
            self.cur_headroom_lin += sc * (self.target_headroom_lin - self.cur_headroom_lin);
            self.cur_pa_drive_lin += sc * (self.target_pa_drive_lin - self.cur_pa_drive_lin);

            // 1. Safe headroom pad (shared by bypass and simulation -> loudness-neutral A/B)
            let raw_l = frame[0] * self.cur_headroom_lin;
            let raw_r = frame[1] * self.cur_headroom_lin;

            let sim_mix = self.cur_sim_mix;
            let (mut out_l, mut out_r);

            if sim_mix > 1e-4 {
                // 2-4. Speaker voicing EQ -> air absorption -> tone trim
                let v_l = self.air_l.process(self.eq_l.process(raw_l as f64)) as f32;
                let v_r = self.air_r.process(self.eq_r.process(raw_r as f64)) as f32;

                // 5. Zero-latency convolution (dry/wet, 25 ms dual-IR crossfade when switching)
                let wet = self.cur_wet;
                let (mut sim_l, mut sim_r) = if wet > 1e-4 && self.slots[self.active_slot].has_ir() {
                    let (mut conv_l, mut conv_r) = self.slots[self.active_slot].process_stereo(v_l, v_r);
                    if self.ir_xfade_pos < self.ir_xfade_len {
                        let prev_slot = 1 - self.active_slot;
                        let (old_l, old_r) = self.slots[prev_slot].process_stereo(v_l, v_r);
                        let alpha = (self.ir_xfade_pos as f32) / (self.ir_xfade_len as f32);
                        let w_new = 0.5 * (1.0 - (PI as f32 * alpha).cos());
                        let w_old = 1.0 - w_new;
                        conv_l = old_l * w_old + conv_l * w_new;
                        conv_r = old_r * w_old + conv_r * w_new;
                        self.ir_xfade_pos += 1;
                    }
                    let dry = 1.0 - wet;
                    (v_l * dry + conv_l * wet, v_r * dry + conv_r * wet)
                } else {
                    (v_l, v_r)
                };

                // 6. Mono-neutral head-shadow crossfeed:
                //    out_L = L - cf*LP(L) + cf*delay(LP(R))  -> mono content stays flat at LF,
                //    contralateral ear receives only shadowed (LPF) + ITD-delayed energy.
                let cf = self.cur_crossfeed;
                let low_l = self.cf_lpf_l.process(sim_l as f64) as f32;
                let low_r = self.cf_lpf_r.process(sim_r as f64) as f32;
                let delayed_low_l = self.cf_delay_l[self.cf_delay_pos];
                let delayed_low_r = self.cf_delay_r[self.cf_delay_pos];
                self.cf_delay_l[self.cf_delay_pos] = low_l;
                self.cf_delay_r[self.cf_delay_pos] = low_r;
                self.cf_delay_pos = if self.cf_delay_pos + 1 == itd_len { 0 } else { self.cf_delay_pos + 1 };
                if cf > 1e-4 {
                    let nl = sim_l - cf * low_l + cf * delayed_low_r;
                    let nr = sim_r - cf * low_r + cf * delayed_low_l;
                    sim_l = nl;
                    sim_r = nr;
                }

                // 7. Makeup gain + PA drive (limiting happens in the shared output stage)
                let g = self.cur_makeup_lin * self.cur_pa_drive_lin;
                sim_l *= g;
                sim_r *= g;

                out_l = raw_l * (1.0 - sim_mix) + sim_l * sim_mix;
                out_r = raw_r * (1.0 - sim_mix) + sim_r * sim_mix;
            } else {
                out_l = raw_l;
                out_r = raw_r;
            }

            // 8. Diagnostic monitor filters
            let need_filters = self.active_diag != DiagnosticMonitorMode::Full
                || self.diag_xfade_pos < self.diag_xfade_len;

            if need_filters {
                let xf = self.diag_xfade_pos < self.diag_xfade_len;
                let need_sub = self.active_diag == DiagnosticMonitorMode::SoloSub150
                    || (xf && self.prev_diag == DiagnosticMonitorMode::SoloSub150);
                let (sub_l, sub_r) = if need_sub {
                    (
                        self.sub150_l.process(out_l as f64) as f32,
                        self.sub150_r.process(out_r as f64) as f32,
                    )
                } else {
                    (0.0, 0.0)
                };

                let need_kick = self.active_diag == DiagnosticMonitorMode::KickSub30To120
                    || (xf && self.prev_diag == DiagnosticMonitorMode::KickSub30To120);
                let (kick_l, kick_r) = if need_kick {
                    (
                        self.kick_lp_l.process(self.kick_hp_l.process(out_l as f64)) as f32,
                        self.kick_lp_r.process(self.kick_hp_r.process(out_r as f64)) as f32,
                    )
                } else {
                    (0.0, 0.0)
                };

                let need_harsh = self.active_diag == DiagnosticMonitorMode::HarshnessFocus
                    || (xf && self.prev_diag == DiagnosticMonitorMode::HarshnessFocus);
                let (harsh_l, harsh_r) = if need_harsh {
                    (
                        self.harsh_peak_l.process(self.harsh_hp_l.process(out_l as f64)) as f32,
                        self.harsh_peak_r.process(self.harsh_hp_r.process(out_r as f64)) as f32,
                    )
                } else {
                    (0.0, 0.0)
                };

                let (act_l, act_r) = Self::eval_diagnostic_sample(
                    self.active_diag, out_l, out_r, sub_l, sub_r, kick_l, kick_r, harsh_l, harsh_r,
                );

                if xf {
                    let (old_l, old_r) = Self::eval_diagnostic_sample(
                        self.prev_diag, out_l, out_r, sub_l, sub_r, kick_l, kick_r, harsh_l, harsh_r,
                    );
                    let alpha = (self.diag_xfade_pos as f32) / (self.diag_xfade_len as f32);
                    let w_new = 0.5 * (1.0 - (PI as f32 * alpha).cos());
                    let w_old = 1.0 - w_new;
                    out_l = old_l * w_old + act_l * w_new;
                    out_r = old_r * w_old + act_r * w_new;
                    self.diag_xfade_pos += 1;
                } else {
                    out_l = act_l;
                    out_r = act_r;
                }
            }

            // 9. Lookahead brickwall limiter (constant W-1 latency, always running)
            let (lim_l, lim_r, g) = self.limiter.process(out_l, out_r, ceiling);
            if g < min_limiter_gain {
                min_limiter_gain = g;
            }

            frame[0] = lim_l;
            frame[1] = lim_r;
        }

        let gr_db = if min_limiter_gain < 0.9999 {
            20.0 * min_limiter_gain.max(1e-4).log10()
        } else {
            0.0
        };
        self.last_block_max_gr_db = gr_db;
        gr_db
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_zero_latency_partitioned_convolver_matches_direct_convolution() {
        let mut planner = RealFftPlanner::<f32>::new();
        let r2c = planner.plan_fft_forward(FFT_SIZE);
        let c2r = planner.plan_fft_inverse(FFT_SIZE);
        let mut conv = ZeroLatencyChannelConvolver::new(r2c, c2r);

        let ir_len = 3700;
        let mut ir = vec![0.0_f32; ir_len];
        for (k, v) in ir.iter_mut().enumerate() {
            let t = k as f32 / 48000.0;
            *v = (-8.0 * t).exp() * ((k as f32 * 0.13).sin() * 0.25 + if k == 0 { 0.8 } else { 0.0 });
        }
        conv.load_ir(&ir);

        let sig_len = 5000;
        let mut x = vec![0.0_f32; sig_len];
        for (n, s) in x.iter_mut().enumerate() {
            *s = ((n as f32 * 0.071).sin() * 0.6) + ((n as f32 * 0.31).cos() * 0.3);
        }

        let mut y_fast = vec![0.0_f32; sig_len];
        for n in 0..sig_len {
            y_fast[n] = conv.process_sample(x[n]);
        }

        let mut max_err = 0.0_f32;
        for n in 0..sig_len {
            let mut ref_sum = 0.0_f32;
            let k_max = n.min(ir_len - 1);
            for k in 0..=k_max {
                ref_sum += ir[k] * x[n - k];
            }
            max_err = max_err.max((y_fast[n] - ref_sum).abs());
        }
        assert!(max_err < 1e-4, "Partitioned convolver diverged: max_err = {}", max_err);
    }

    #[test]
    fn test_clickless_mode_and_ir_transitions() {
        let mut sim = ClubStageSimulator::new(48000);
        let mut ir_a = vec![0.0_f32; 2048];
        let mut ir_b = vec![0.0_f32; 2048];
        ir_a[0] = 0.8;
        ir_b[24] = 0.7;
        sim.load_ir(&ir_a, &ir_a);

        let mut p = ClubStageParams::default();
        p.sim_enabled = true;
        p.wet_ratio = 0.35;
        p.crossfeed = 0.18;
        p.headroom_db = -3.0;
        p.air_shelf_db = -1.8;
        p.air_lpf_hz = 18700.0;
        sim.set_params(p);

        let total_frames = 4096;
        let mut buf = vec![0.0_f32; total_frames * 2];
        for i in 0..total_frames {
            let v = 0.5 * (2.0 * std::f32::consts::PI * 220.0 * (i as f32) / 48000.0).sin();
            buf[i * 2] = v;
            buf[i * 2 + 1] = v;
        }

        sim.process_interleaved_inplace(&mut buf[..2048]);
        sim.load_ir(&ir_b, &ir_b);
        p.diagnostic_mode = DiagnosticMonitorMode::MonoSum;
        p.pa_limiter_enabled = true;
        p.pa_drive_db = 3.0;
        p.tone_trim_db = -2.0;
        sim.set_params(p);
        sim.process_interleaved_inplace(&mut buf[2048..]);

        let mut max_step = 0.0_f32;
        for i in 1..total_frames {
            max_step = max_step.max((buf[i * 2] - buf[(i - 1) * 2]).abs());
        }
        assert!(max_step < 0.06, "Click across preset/diagnostic switch: max_step = {}", max_step);
    }

    #[test]
    fn test_lookahead_limiter_never_exceeds_safety_ceiling() {
        let mut sim = ClubStageSimulator::new(48000);
        let mut ir = vec![0.0_f32; 4096];
        for (k, v) in ir.iter_mut().enumerate() {
            *v = (-(k as f32) / 600.0).exp() * if k % 7 == 0 { 0.3 } else { -0.05 };
        }
        sim.load_ir(&ir, &ir);
        let mut p = ClubStageParams::default();
        p.sim_enabled = true;
        p.makeup_gain_db = 6.0; // deliberately hot
        p.eq_bands[0] = SpeakerEqBand { band_type: SpeakerEqBandType::LowShelf, freq_hz: 64.0, q: 0.68, gain_db: 6.0 };
        sim.set_params(p);

        let n = 48000;
        let mut buf = vec![0.0_f32; n * 2];
        let mut seed = 12345u32;
        for i in 0..n {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let noise = ((seed >> 9) as f32 / (1u32 << 23) as f32) * 2.0 - 1.0;
            let kick = if i % 11250 < 2000 { (i as f32 * 0.008).sin() * 0.98 } else { 0.0 };
            buf[i * 2] = (0.6 * noise + kick).clamp(-1.0, 1.0);
            buf[i * 2 + 1] = (0.6 * noise - kick).clamp(-1.0, 1.0);
        }
        let mut gr_min = 0.0_f32;
        for chunk in buf.chunks_mut(1024) {
            gr_min = gr_min.min(sim.process_interleaved_inplace(chunk));
        }
        let ceil = 10.0_f32.powf(-0.5 / 20.0);
        let peak = buf.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
        assert!(peak <= ceil + 1e-4, "Limiter overshoot: peak {} > ceiling {}", peak, ceil);
        assert!(gr_min < -1.0, "Expected limiting activity, got GR {}", gr_min);
    }

    #[test]
    fn test_crossfeed_is_mono_neutral_at_low_frequencies() {
        let mut sim = ClubStageSimulator::new(48000);
        let mut p = ClubStageParams::default();
        p.sim_enabled = true;
        p.wet_ratio = 0.0;
        p.crossfeed = 0.25;
        p.safety_limiter_enabled = false;
        sim.set_params(p);
        let n = 48000;
        let mut buf = vec![0.0_f32; n * 2];
        for i in 0..n {
            let v = 0.25 * (2.0 * std::f32::consts::PI * 80.0 * i as f32 / 48000.0).sin();
            buf[i * 2] = v;
            buf[i * 2 + 1] = v;
        }
        sim.process_interleaved_inplace(&mut buf);
        let tail = &buf[n..];
        let peak = tail.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
        let db = 20.0 * (peak / 0.25).log10();
        assert!(db.abs() < 0.25, "Mono 80 Hz level changed by crossfeed: {:.3} dB", db);
    }

    #[test]
    fn test_bypass_is_transparent_apart_from_constant_latency() {
        let mut sim = ClubStageSimulator::new(48000);
        let lat = sim.latency_samples();
        let n = 4000;
        let mut buf = vec![0.0_f32; n * 2];
        let src: Vec<f32> = (0..n).map(|i| 0.7 * (i as f32 * 0.05).sin()).collect();
        for i in 0..n {
            buf[i * 2] = src[i];
            buf[i * 2 + 1] = -src[i];
        }
        sim.process_interleaved_inplace(&mut buf);
        for i in lat..n {
            assert!((buf[i * 2] - src[i - lat]).abs() < 1e-6);
            assert!((buf[i * 2 + 1] + src[i - lat]).abs() < 1e-6);
        }
    }
}

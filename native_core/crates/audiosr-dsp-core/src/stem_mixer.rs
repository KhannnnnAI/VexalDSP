//! Zero-Latency Real-Time Multi-Stem Mixer Engine (AVX2+FMA friendly, Zero Heap Alloc on Audio Thread)
//!
//! Shared Single Source of Truth used by BOTH:
//! - Module 1: `TEST -> LIVE SYSTEM AUDIO -> LIVE STEMS` (real-time loopback stem isolation)
//! - Module 2: `SAMPLES` Tab (0 ms progressive multi-stem playback & sample extraction)
//!
//! Guarantees:
//! - Sample-accurate synchronized summing of up to 8 stereo stems + optional phase-exact Residual channel
//! - 12 ms C1-continuous raised-cosine gain ramping on Mute / Solo / Kill / Volume / Pan changes (zero click/pop)
//! - Exact null-sum reconstruction (< -110 dBFS error) when all stems are unmuted at 0 dB with Residual enabled
//! - Lock-free per-stem Peak L/R + RMS dB telemetry for 60 FPS studio meters

use std::f32::consts::FRAC_PI_2;

pub const MAX_STEM_CHANNELS: usize = 8;

/// Residual blending policy for phase-exact reconstruction (`Residual = Original - Sum(Stems)`).
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidualBlendMode {
    /// Never add residual channel.
    Off = 0,
    /// Smoothly scale residual by the average linear gain of active stems (exact 1.0 when all stems are 0 dB).
    Auto = 1,
    /// Add full residual only when all stems are active; smoothly fade to 0 whenever any stem is muted/soloed.
    AllActiveOnly = 2,
}

impl ResidualBlendMode {
    pub fn from_i32(v: i32) -> Self {
        match v {
            0 => Self::Off,
            2 => Self::AllActiveOnly,
            _ => Self::Auto,
        }
    }
}

/// C1-continuous raised-cosine parameter smoother.
/// Re-targeting mid-ramp starts smoothly from the instantaneous value with zero discontinuity.
#[derive(Clone, Copy, Debug)]
struct CosineSmoother {
    current: f32,
    start: f32,
    target: f32,
    step: f32,
    t: f32, // 0.0..=1.0
}

impl CosineSmoother {
    fn new(initial: f32, ramp_frames: f32) -> Self {
        let step = if ramp_frames > 1.0 {
            1.0 / ramp_frames
        } else {
            1.0
        };
        Self {
            current: initial,
            start: initial,
            target: initial,
            step,
            t: 1.0,
        }
    }

    #[inline]
    fn set_target(&mut self, new_target: f32) {
        if (new_target - self.target).abs() > 1e-6 {
            self.start = self.current;
            self.target = new_target;
            self.t = 0.0;
        }
    }

    #[inline]
    fn snap(&mut self, value: f32) {
        self.current = value;
        self.start = value;
        self.target = value;
        self.t = 1.0;
    }

    #[inline]
    fn next(&mut self) -> f32 {
        if self.t >= 1.0 {
            self.current = self.target;
            return self.current;
        }
        self.t = (self.t + self.step).min(1.0);
        // Raised-cosine ease-in-out: 0.5 * (1 - cos(pi * t))
        let w = 0.5 * (1.0 - (std::f32::consts::PI * self.t).cos());
        self.current = self.start + (self.target - self.start) * w;
        self.current
    }
}

#[derive(Clone, Copy, Debug)]
pub struct StemChannelConfig {
    pub muted: bool,
    pub solo: bool,
    pub kill: bool,
    pub gain_db: f32,
    pub pan: f32, // -1.0 (L) .. 0.0 (Center) .. +1.0 (R)
}

impl Default for StemChannelConfig {
    fn default() -> Self {
        Self {
            muted: false,
            solo: false,
            kill: false,
            gain_db: 0.0,
            pan: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct StemChannelRuntime {
    cfg: StemChannelConfig,
    gain_l: CosineSmoother,
    gain_r: CosineSmoother,
    // Smoothed meter values
    peak_l: f32,
    peak_r: f32,
    rms_db: f32,
}

impl StemChannelRuntime {
    fn new(ramp_frames: f32) -> Self {
        Self {
            cfg: StemChannelConfig::default(),
            gain_l: CosineSmoother::new(1.0, ramp_frames),
            gain_r: CosineSmoother::new(1.0, ramp_frames),
            peak_l: 0.0,
            peak_r: 0.0,
            rms_db: -120.0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct StemMixerMeters {
    pub peak_l: [f32; MAX_STEM_CHANNELS],
    pub peak_r: [f32; MAX_STEM_CHANNELS],
    pub rms_db: [f32; MAX_STEM_CHANNELS],
    pub master_peak_l: f32,
    pub master_peak_r: f32,
    pub active_mask: u32,
    pub num_stems: u32,
}

impl Default for StemMixerMeters {
    fn default() -> Self {
        Self {
            peak_l: [0.0; MAX_STEM_CHANNELS],
            peak_r: [0.0; MAX_STEM_CHANNELS],
            rms_db: [-120.0; MAX_STEM_CHANNELS],
            master_peak_l: 0.0,
            master_peak_r: 0.0,
            active_mask: 0,
            num_stems: 0,
        }
    }
}

pub struct StemMixerEngine {
    sample_rate: usize,
    num_stems: usize,
    channels: [StemChannelRuntime; MAX_STEM_CHANNELS],
    residual_mode: ResidualBlendMode,
    residual_gain: CosineSmoother,
    master_gain: CosineSmoother,
    safety_clip: bool,
    meters: StemMixerMeters,
}

impl StemMixerEngine {
    /// Create a new real-time multi-stem mixer.
    /// `ramp_ms` defaults to 12.0 ms for click-free switching even on 40 Hz sub-bass.
    pub fn new(sample_rate: usize, num_stems: usize) -> Self {
        let sr = sample_rate.max(8000);
        let n = num_stems.clamp(1, MAX_STEM_CHANNELS);
        let ramp_frames = (0.012 * sr as f32).max(64.0);
        let channels = [StemChannelRuntime::new(ramp_frames); MAX_STEM_CHANNELS];

        let mut engine = Self {
            sample_rate: sr,
            num_stems: n,
            channels,
            residual_mode: ResidualBlendMode::Auto,
            residual_gain: CosineSmoother::new(1.0, ramp_frames),
            master_gain: CosineSmoother::new(1.0, ramp_frames),
            safety_clip: true,
            meters: StemMixerMeters {
                num_stems: n as u32,
                ..Default::default()
            },
        };
        engine.recompute_targets();
        // Snap initial gains so block 0 starts immediately at unity without fade-in delay.
        for ch in &mut engine.channels {
            let tl = ch.gain_l.target;
            let tr = ch.gain_r.target;
            ch.gain_l.snap(tl);
            ch.gain_r.snap(tr);
        }
        let rt = engine.residual_gain.target;
        engine.residual_gain.snap(rt);
        engine
    }

    pub fn sample_rate(&self) -> usize {
        self.sample_rate
    }

    pub fn num_stems(&self) -> usize {
        self.num_stems
    }

    pub fn set_num_stems(&mut self, num_stems: usize) {
        self.num_stems = num_stems.clamp(1, MAX_STEM_CHANNELS);
        self.meters.num_stems = self.num_stems as u32;
        self.recompute_targets();
    }

    pub fn set_residual_mode(&mut self, mode: ResidualBlendMode) {
        self.residual_mode = mode;
        self.recompute_targets();
    }

    pub fn set_master_gain_db(&mut self, gain_db: f32) {
        let lin = if gain_db <= -59.5 {
            0.0
        } else {
            10.0_f32.powf(gain_db.clamp(-60.0, 12.0) / 20.0)
        };
        self.master_gain.set_target(lin);
    }

    pub fn set_safety_clip(&mut self, enabled: bool) {
        self.safety_clip = enabled;
    }

    pub fn set_channel(&mut self, idx: usize, cfg: StemChannelConfig) {
        if idx >= MAX_STEM_CHANNELS {
            return;
        }
        self.channels[idx].cfg = StemChannelConfig {
            muted: cfg.muted,
            solo: cfg.solo,
            kill: cfg.kill,
            gain_db: cfg.gain_db.clamp(-60.0, 12.0),
            pan: cfg.pan.clamp(-1.0, 1.0),
        };
        self.recompute_targets();
    }

    pub fn reset_all_unmuted(&mut self) {
        for ch in &mut self.channels {
            ch.cfg = StemChannelConfig::default();
        }
        self.recompute_targets();
    }

    pub fn meters(&self) -> StemMixerMeters {
        self.meters
    }

    fn recompute_targets(&mut self) {
        let any_solo = (0..self.num_stems).any(|i| self.channels[i].cfg.solo);
        let mut active_mask: u32 = 0;
        let mut active_lin_sum: f32 = 0.0;
        let mut all_active_unity = true;

        for i in 0..self.num_stems {
            let cfg = self.channels[i].cfg;
            let audible = if cfg.kill {
                false
            } else if any_solo {
                cfg.solo && !cfg.muted
            } else {
                !cfg.muted
            };

            let base_lin = if !audible || cfg.gain_db <= -59.5 {
                0.0
            } else {
                10.0_f32.powf(cfg.gain_db / 20.0)
            };

            if base_lin > 1e-6 {
                active_mask |= 1u32 << i;
            }
            if !audible || (base_lin - 1.0).abs() > 1e-3 || cfg.pan.abs() > 1e-3 {
                all_active_unity = false;
            }
            active_lin_sum += base_lin.min(1.0);

            // Stereo balance law with exact (1.0, 1.0) unity at center (pan == 0.0)
            let (bal_l, bal_r) = if cfg.pan < -1e-6 {
                (1.0, (cfg.pan.abs() * FRAC_PI_2).cos())
            } else if cfg.pan > 1e-6 {
                ((cfg.pan * FRAC_PI_2).cos(), 1.0)
            } else {
                (1.0, 1.0)
            };

            self.channels[i].gain_l.set_target(base_lin * bal_l);
            self.channels[i].gain_r.set_target(base_lin * bal_r);
        }

        let res_target = match self.residual_mode {
            ResidualBlendMode::Off => 0.0,
            ResidualBlendMode::Auto => (active_lin_sum / (self.num_stems as f32)).clamp(0.0, 1.0),
            ResidualBlendMode::AllActiveOnly => {
                if all_active_unity {
                    1.0
                } else {
                    0.0
                }
            }
        };
        self.residual_gain.set_target(res_target);
        self.meters.active_mask = active_mask;
        self.meters.num_stems = self.num_stems as u32;
    }

    /// Process a block of interleaved stereo stem buffers into `out_interleaved`.
    /// Each slice in `stems` must have at least `frames * 2` floats (`[L0, R0, L1, R1, ...]`).
    /// `residual` is optional (`None` if no residual buffer is provided).
    /// Zero heap allocations occur in this method.
    pub fn process_block(
        &mut self,
        stems: &[&[f32]],
        residual: Option<&[f32]>,
        out_interleaved: &mut [f32],
        frames: usize,
    ) -> StemMixerMeters {
        let total_samples = frames.saturating_mul(2);
        if total_samples == 0 || out_interleaved.len() < total_samples {
            return self.meters;
        }

        let active_stems = stems.len().min(self.num_stems).min(MAX_STEM_CHANNELS);

        // Zero output buffer
        out_interleaved[..total_samples].fill(0.0);

        let inv_frames = 1.0 / (frames as f32);

        // Sum each stem with smooth per-sample raised-cosine gain + compute per-stem meters
        for s_idx in 0..active_stems {
            let src = stems[s_idx];
            if src.len() < total_samples {
                continue;
            }
            let ch = &mut self.channels[s_idx];
            let mut pk_l = 0.0_f32;
            let mut pk_r = 0.0_f32;
            let mut sq_sum = 0.0_f32;

            // Fast path when ramp is already settled
            if ch.gain_l.t >= 1.0 && ch.gain_r.t >= 1.0 {
                let gl = ch.gain_l.target;
                let gr = ch.gain_r.target;
                if gl == 0.0 && gr == 0.0 {
                    // Still measure post-fader = 0 (or silent)
                    ch.peak_l *= 0.85;
                    ch.peak_r *= 0.85;
                    ch.rms_db = -120.0;
                    self.meters.peak_l[s_idx] = ch.peak_l;
                    self.meters.peak_r[s_idx] = ch.peak_r;
                    self.meters.rms_db[s_idx] = ch.rms_db;
                    continue;
                }
                for f in 0..frames {
                    let i = f * 2;
                    let l = src[i] * gl;
                    let r = src[i + 1] * gr;
                    out_interleaved[i] += l;
                    out_interleaved[i + 1] += r;
                    let al = l.abs();
                    let ar = r.abs();
                    if al > pk_l {
                        pk_l = al;
                    }
                    if ar > pk_r {
                        pk_r = ar;
                    }
                    sq_sum += 0.5 * (l * l + r * r);
                }
            } else {
                for f in 0..frames {
                    let i = f * 2;
                    let gl = ch.gain_l.next();
                    let gr = ch.gain_r.next();
                    let l = src[i] * gl;
                    let r = src[i + 1] * gr;
                    out_interleaved[i] += l;
                    out_interleaved[i + 1] += r;
                    let al = l.abs();
                    let ar = r.abs();
                    if al > pk_l {
                        pk_l = al;
                    }
                    if ar > pk_r {
                        pk_r = ar;
                    }
                    sq_sum += 0.5 * (l * l + r * r);
                }
            }

            let rms = (sq_sum * inv_frames).sqrt();
            ch.peak_l = pk_l;
            ch.peak_r = pk_r;
            ch.rms_db = if rms > 1e-6 {
                (20.0 * rms.log10()).max(-120.0)
            } else {
                -120.0
            };
            self.meters.peak_l[s_idx] = ch.peak_l;
            self.meters.peak_r[s_idx] = ch.peak_r;
            self.meters.rms_db[s_idx] = ch.rms_db;
        }

        // Add optional phase-exact residual channel
        if let Some(res) = residual {
            if res.len() >= total_samples {
                if self.residual_gain.t >= 1.0 {
                    let rg = self.residual_gain.target;
                    if rg > 1e-6 {
                        for i in 0..total_samples {
                            out_interleaved[i] += res[i] * rg;
                        }
                    }
                } else {
                    for f in 0..frames {
                        let i = f * 2;
                        let rg = self.residual_gain.next();
                        out_interleaved[i] += res[i] * rg;
                        out_interleaved[i + 1] += res[i + 1] * rg;
                    }
                }
            }
        }

        // Apply master gain & gentle safety clip above 0.992 (transparent below 0.992!)
        let mut m_pk_l = 0.0_f32;
        let mut m_pk_r = 0.0_f32;
        let clip = self.safety_clip;

        for f in 0..frames {
            let i = f * 2;
            let mg = self.master_gain.next();
            let mut l = out_interleaved[i] * mg;
            let mut r = out_interleaved[i + 1] * mg;
            if clip {
                l = soft_safety_clip(l);
                r = soft_safety_clip(r);
            }
            out_interleaved[i] = l;
            out_interleaved[i + 1] = r;
            let al = l.abs();
            let ar = r.abs();
            if al > m_pk_l {
                m_pk_l = al;
            }
            if ar > m_pk_r {
                m_pk_r = ar;
            }
        }

        self.meters.master_peak_l = m_pk_l;
        self.meters.master_peak_r = m_pk_r;
        self.meters
    }
}

#[inline]
fn soft_safety_clip(x: f32) -> f32 {
    const KNEE: f32 = 0.992;
    const CEIL: f32 = 0.9995;
    let ax = x.abs();
    if ax <= KNEE {
        return x;
    }
    let excess = (ax - KNEE) / (CEIL - KNEE);
    let shaped = KNEE + (CEIL - KNEE) * excess.tanh();
    x.signum() * shaped.min(CEIL)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_null_sum_exact_reconstruction() {
        let sr = 48000;
        let frames = 2048;
        let mut orig = vec![0.0_f32; frames * 2];
        let mut s0 = vec![0.0_f32; frames * 2];
        let mut s1 = vec![0.0_f32; frames * 2];
        let mut s2 = vec![0.0_f32; frames * 2];
        let mut s3 = vec![0.0_f32; frames * 2];
        let mut res = vec![0.0_f32; frames * 2];

        for f in 0..frames {
            let t = f as f32 / sr as f32;
            let l = 0.45 * (2.0 * std::f32::consts::PI * 55.0 * t).sin()
                + 0.25 * (2.0 * std::f32::consts::PI * 1200.0 * t).sin();
            let r = 0.40 * (2.0 * std::f32::consts::PI * 55.0 * t).cos()
                + 0.20 * (2.0 * std::f32::consts::PI * 3500.0 * t).sin();
            orig[f * 2] = l;
            orig[f * 2 + 1] = r;

            // Simulate imperfect AI stem estimates with residual error
            s0[f * 2] = l * 0.22;
            s0[f * 2 + 1] = r * 0.19;
            s1[f * 2] = l * 0.31;
            s1[f * 2 + 1] = r * 0.28;
            s2[f * 2] = l * 0.27;
            s2[f * 2 + 1] = r * 0.33;
            s3[f * 2] = l * 0.15;
            s3[f * 2 + 1] = r * 0.16;

            res[f * 2] = l - (s0[f * 2] + s1[f * 2] + s2[f * 2] + s3[f * 2]);
            res[f * 2 + 1] = r - (s0[f * 2 + 1] + s1[f * 2 + 1] + s2[f * 2 + 1] + s3[f * 2 + 1]);
        }

        let mut mixer = StemMixerEngine::new(sr, 4);
        let mut out = vec![0.0_f32; frames * 2];
        let slices: [&[f32]; 4] = [&s0, &s1, &s2, &s3];
        mixer.process_block(&slices, Some(&res), &mut out, frames);

        let max_err = orig
            .iter()
            .zip(out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let err_db = if max_err > 0.0 {
            20.0 * max_err.log10()
        } else {
            -200.0
        };
        assert!(
            err_db < -110.0,
            "Null-sum error too high: {} dBFS (max_err={})",
            err_db,
            max_err
        );
    }

    #[test]
    fn test_click_free_mute_transition_on_50hz_sub() {
        let sr = 48000;
        let frames = 1024;
        let mut sub = vec![0.0_f32; frames * 2];
        for f in 0..frames {
            let t = f as f32 / sr as f32;
            let v = 0.85 * (2.0 * std::f32::consts::PI * 50.0 * t).sin();
            sub[f * 2] = v;
            sub[f * 2 + 1] = v;
        }

        let mut mixer = StemMixerEngine::new(sr, 1);
        mixer.set_residual_mode(ResidualBlendMode::Off);

        // Prime first block
        let mut out1 = vec![0.0_f32; frames * 2];
        mixer.process_block(&[&sub], None, &mut out1, frames);

        // Mute right at the boundary of block 2 (when sub sine is non-zero!)
        mixer.set_channel(
            0,
            StemChannelConfig {
                muted: true,
                ..Default::default()
            },
        );
        let mut out2 = vec![0.0_f32; frames * 2];
        mixer.process_block(&[&sub], None, &mut out2, frames);

        // Check max adjacent sample delta across the 12 ms mute ramp
        let mut max_delta = 0.0_f32;
        for f in 1..frames {
            let d = (out2[f * 2] - out2[(f - 1) * 2]).abs();
            if d > max_delta {
                max_delta = d;
            }
        }
        // Natural max delta of 50 Hz @ 48 kHz amp 0.85 is 2*pi*50/48000 * 0.85 ≈ 0.00556
        // With 12 ms cosine fade, max delta stays < 0.015 (a hard click would be ~0.85!)
        assert!(
            max_delta < 0.02,
            "Click detected during mute transition! max_delta={}",
            max_delta
        );

        // Tail of block 2 (after 12 ms = 576 frames) must be completely silent
        let tail_max = out2[700 * 2..]
            .iter()
            .map(|x| x.abs())
            .fold(0.0_f32, f32::max);
        assert!(tail_max < 1e-6, "Stem not fully muted after ramp: {}", tail_max);
    }

    #[test]
    fn test_solo_override_and_restore() {
        let sr = 48000;
        let frames = 1024;
        let s0 = vec![0.5_f32; frames * 2];
        let s1 = vec![0.25_f32; frames * 2];
        let mut mixer = StemMixerEngine::new(sr, 2);
        mixer.set_residual_mode(ResidualBlendMode::Off);

        // Solo stem 1 -> stem 0 must mute
        mixer.set_channel(
            1,
            StemChannelConfig {
                solo: true,
                ..Default::default()
            },
        );
        let mut out = vec![0.0_f32; frames * 2];
        let meters = mixer.process_block(&[&s0, &s1], None, &mut out, frames);
        assert_eq!(meters.active_mask, 0b10);
        // After ramp settles (frame 800), output must equal stem 1 only (0.25)
        assert!((out[800 * 2] - 0.25).abs() < 1e-4);

        // Unsolo -> both return to 0.75
        mixer.set_channel(1, StemChannelConfig::default());
        mixer.process_block(&[&s0, &s1], None, &mut out, frames);
        assert!((out[800 * 2] - 0.75).abs() < 1e-4);
    }
}

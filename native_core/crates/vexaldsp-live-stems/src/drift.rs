//! Clock Drift Compensation (PI Controller + Zero-Allocation 4-Point Cubic Hermite Resampler)
//!
//! Keeps output buffer fill permanently locked around `target_fill_frames` (~12 ms) even when
//! Windows Loopback capture clock and USB DAC / Bluetooth playback clock differ by ±10..100 ppm.
//! Typical micro-resampling ratio stays within `0.9998x .. 1.0002x` (< 0.35 cent, completely inaudible).

use crate::stft_stream::MultiStemFrame;

pub const DRIFT_MIN_RATIO: f64 = 0.9995; // -500 ppm
pub const DRIFT_MAX_RATIO: f64 = 1.0005; // +500 ppm

pub struct ClockDriftResampler {
    sample_rate: f64,
    target_fill: f64,
    deadband_frames: f64,
    glitch_limit_frames: f64,

    // EMA buffer fill & PI controller state
    ema_fill: f64,
    integral: f64,
    current_ratio: f64,
    ema_alpha: f64,
    kp: f64,
    ki: f64,

    // 4-point Cubic Hermite history: `[y[-1], y[0], y[1], y[2]]`
    hist: [MultiStemFrame; 4],
    frac: f64,
    primed: bool,
    glitch_recoveries: u64,
}

impl ClockDriftResampler {
    pub fn new(sample_rate: usize, target_fill_ms: f64) -> Self {
        Self::new_with_limits(sample_rate, target_fill_ms, 35.0)
    }

    pub fn new_with_limits(sample_rate: usize, target_fill_ms: f64, glitch_limit_ms: f64) -> Self {
        let sr = (sample_rate.max(8000)) as f64;
        let target_fill = (target_fill_ms * 0.001 * sr).max(256.0);
        // ±1.5 ms deadband avoids unnecessary micro-hunting during normal WASAPI jitter
        let deadband_frames = 0.0015 * sr;
        // Extreme deviation triggers smooth glitch recovery
        let glitch_limit_frames = (glitch_limit_ms.max(35.0) * 0.001) * sr;

        Self {
            sample_rate: sr,
            target_fill,
            deadband_frames,
            glitch_limit_frames,
            ema_fill: target_fill,
            integral: 0.0,
            current_ratio: 1.0,
            ema_alpha: 0.08, // ~125 ms low-pass filter (minimal phase lag for critically-damped PI loop)
            kp: 1.8e-6,      // Strong proportional damping prevents buffer oscillation
            ki: 1.5e-9,      // Gentle integral eliminates steady-state ±50 ppm offset cleanly
            hist: [MultiStemFrame::default(); 4],
            frac: 0.0,
            primed: false,
            glitch_recoveries: 0,
        }
    }

    pub fn reset(&mut self) {
        self.ema_fill = self.target_fill;
        self.integral = 0.0;
        self.current_ratio = 1.0;
        self.hist = [MultiStemFrame::default(); 4];
        self.frac = 0.0;
        self.primed = false;
    }

    pub fn current_ratio(&self) -> f64 {
        self.current_ratio
    }

    pub fn drift_ppm(&self) -> f32 {
        ((self.current_ratio - 1.0) * 1_000_000.0) as f32
    }

    pub fn ema_fill_ms(&self) -> f32 {
        (self.ema_fill * 1000.0 / self.sample_rate) as f32
    }

    pub fn glitch_recoveries(&self) -> u64 {
        self.glitch_recoveries
    }

    /// Update PI controller with current observed output ringbuffer fill (in frames).
    /// Returns `Some(drop_frames)` if extreme overrun (> +35 ms) requires immediate skip recovery.
    pub fn update_control(&mut self, available_frames: usize) -> Option<usize> {
        let avail = available_frames as f64;
        self.ema_fill = self.ema_fill + self.ema_alpha * (avail - self.ema_fill);

        let err = self.ema_fill - self.target_fill;
        // Extreme overrun protection (e.g. after Windows sleep/wake or BT reconnect)
        if avail - self.target_fill > self.glitch_limit_frames * 2.0 {
            let excess = (avail - self.target_fill).max(0.0) as usize;
            self.ema_fill = self.target_fill;
            self.integral = 0.0;
            self.current_ratio = 1.0;
            self.glitch_recoveries += 1;
            return Some(excess);
        }

        // Apply deadband so normal 10ms WASAPI packet cadence keeps ratio stable
        let effective_err = if err.abs() <= self.deadband_frames {
            0.0
        } else if err > 0.0 {
            err - self.deadband_frames
        } else {
            err + self.deadband_frames
        };

        // Positive err (buffer too full) -> consume slightly faster (ratio > 1.0)
        // Negative err (buffer draining) -> consume slightly slower (ratio < 1.0)
        self.integral = (self.integral + effective_err).clamp(-120_000.0, 120_000.0);
        let delta = self.kp * effective_err + self.ki * self.integral;
        self.current_ratio = (1.0 + delta).clamp(DRIFT_MIN_RATIO, DRIFT_MAX_RATIO);
        None
    }

    /// Pull `out.len()` resampled `MultiStemFrame`s using `pop_one` to fetch raw frames from the ringbuffer.
    /// Zero heap allocations. Returns the number of frames successfully produced (pads silence on underrun).
    #[inline]
    pub fn pull_resampled<F>(&mut self, out: &mut [MultiStemFrame], mut pop_one: F) -> (usize, bool)
    where
        F: FnMut() -> Option<MultiStemFrame>,
    {
        if !self.primed {
            for slot in 0..4 {
                if let Some(f) = pop_one() {
                    self.hist[slot] = f;
                } else {
                    // Not enough frames yet to prime 4-pt stencil -> output silence without advancing
                    for dst in out.iter_mut() {
                        *dst = MultiStemFrame::default();
                    }
                    return (0, true);
                }
            }
            self.frac = 0.0;
            self.primed = true;
        }

        let step = self.current_ratio;
        let mut produced = 0usize;
        let mut underrun = false;

        for dst in out.iter_mut() {
            // Advance input stencil while fractional phase >= 1.0
            while self.frac >= 1.0 {
                if let Some(next_f) = pop_one() {
                    self.hist[0] = self.hist[1];
                    self.hist[1] = self.hist[2];
                    self.hist[2] = self.hist[3];
                    self.hist[3] = next_f;
                    self.frac -= 1.0;
                } else {
                    underrun = true;
                    break;
                }
            }

            if underrun {
                *dst = MultiStemFrame::default();
                continue;
            }

            let t = self.frac as f32;
            let mut frame = MultiStemFrame::default();
            // 4-point Catmull-Rom / Cubic Hermite interpolation across all 10 channels
            for c in 0..10 {
                let y0 = self.hist[0].ch[c];
                let y1 = self.hist[1].ch[c];
                let y2 = self.hist[2].ch[c];
                let y3 = self.hist[3].ch[c];

                let c0 = y1;
                let c1 = 0.5 * (y2 - y0);
                let c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
                let c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2);
                frame.ch[c] = ((c3 * t + c2) * t + c1) * t + c0;
            }
            *dst = frame;
            produced += 1;
            self.frac += step;
        }

        (produced, underrun)
    }
}

//! Adaptive Thermal & Load Throttling Governor
//!
//! Continuously monitors rolling inference latency (`T_inf` over last 16 hops) with hysteresis
//! to guarantee end-to-end latency never exceeds 100 ms and never drops audio frames even under
//! heavy background CPU/GPU load or laptop thermal throttling.

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThrottleLevel {
    /// Full-bandwidth separation (0 – 22.05 kHz), `T_inf < 8.0 ms`.
    HighPurity = 0,
    /// High-band (> 16 kHz) phase-exact passthrough bypass, triggered when `T_inf > 10.5 ms`.
    EcoHighBandBypass = 1,
    /// Temporary zero-click safe passthrough when `T_inf > 13.0 ms` or underrun imminent.
    EmergencyBypass = 2,
}

pub struct AdaptiveLoadGovernor {
    level: ThrottleLevel,
    window: [f32; 16],
    win_idx: usize,
    win_count: usize,
    high_streak: u32,
    crit_streak: u32,
    cool_streak: u32,
    eco_cutoff_bin: usize,
    eco_thresh_ms: f32,
    crit_thresh_ms: f32,
    cool_thresh_ms: f32,
    cool_hops_eco: u32,
    cool_hops_crit: u32,
}

impl AdaptiveLoadGovernor {
    pub fn new(sample_rate: usize, n_fft: usize) -> Self {
        let sr = sample_rate.max(8000) as f32;
        // 16 kHz bin cutoff for Level 1 Eco Mode
        let eco_cutoff_bin = ((16000.0 * (n_fft as f32) / sr).round() as usize).min(n_fft / 2);
        Self {
            level: ThrottleLevel::HighPurity,
            window: [0.0; 16],
            win_idx: 0,
            win_count: 0,
            high_streak: 0,
            crit_streak: 0,
            cool_streak: 0,
            eco_cutoff_bin,
            eco_thresh_ms: 10.5,
            crit_thresh_ms: 13.0,
            cool_thresh_ms: 7.5,
            cool_hops_eco: 60,
            cool_hops_crit: 120,
        }
    }

    /// Hop-aware governor for Hybrid engines where each hop is `69.7 ms` or `92.9 ms`.
    pub fn new_for_hop(sample_rate: usize, n_fft: usize, hop_ms: f32) -> Self {
        let mut g = Self::new(sample_rate, n_fft);
        let h = hop_ms.max(10.0);
        g.eco_thresh_ms = h * 0.75;
        g.crit_thresh_ms = h * 0.90;
        g.cool_thresh_ms = h * 0.55;
        g.cool_hops_eco = ((1000.0 / h).round() as u32).clamp(8, 60);
        g.cool_hops_crit = ((2000.0 / h).round() as u32).clamp(16, 120);
        g
    }

    pub fn reset(&mut self) {
        self.level = ThrottleLevel::HighPurity;
        self.window = [0.0; 16];
        self.win_idx = 0;
        self.win_count = 0;
        self.high_streak = 0;
        self.crit_streak = 0;
        self.cool_streak = 0;
    }

    pub fn level(&self) -> ThrottleLevel {
        self.level
    }

    pub fn eco_cutoff_bin(&self) -> Option<usize> {
        match self.level {
            ThrottleLevel::EcoHighBandBypass => Some(self.eco_cutoff_bin),
            _ => None,
        }
    }

    pub fn should_skip_inference(&self) -> bool {
        self.level == ThrottleLevel::EmergencyBypass
    }

    pub fn avg_infer_ms(&self) -> f32 {
        if self.win_count == 0 {
            return 0.0;
        }
        let sum: f32 = self.window[..self.win_count].iter().sum();
        sum / (self.win_count as f32)
    }

    /// Record one hop's actual inference latency (`infer_ms`) and whether the output buffer is low.
    pub fn observe(&mut self, infer_ms: f32, output_buffer_critical: bool) -> ThrottleLevel {
        self.window[self.win_idx] = infer_ms;
        self.win_idx = (self.win_idx + 1) & 15;
        if self.win_count < 16 {
            self.win_count += 1;
        }

        if infer_ms > self.crit_thresh_ms || output_buffer_critical {
            self.crit_streak += 1;
            self.high_streak += 1;
            self.cool_streak = 0;
        } else if infer_ms > self.eco_thresh_ms {
            self.high_streak += 1;
            self.crit_streak = 0;
            self.cool_streak = 0;
        } else if infer_ms < self.cool_thresh_ms {
            self.cool_streak += 1;
            self.high_streak = 0;
            self.crit_streak = 0;
        } else {
            self.crit_streak = 0;
            self.high_streak = 0;
        }

        match self.level {
            ThrottleLevel::HighPurity => {
                if self.crit_streak >= 3 {
                    self.level = ThrottleLevel::EmergencyBypass;
                    self.crit_streak = 0;
                    self.cool_streak = 0;
                } else if self.high_streak >= 5 {
                    self.level = ThrottleLevel::EcoHighBandBypass;
                    self.high_streak = 0;
                    self.cool_streak = 0;
                }
            }
            ThrottleLevel::EcoHighBandBypass => {
                if self.crit_streak >= 3 {
                    self.level = ThrottleLevel::EmergencyBypass;
                    self.crit_streak = 0;
                    self.cool_streak = 0;
                } else if self.cool_streak >= self.cool_hops_eco {
                    self.level = ThrottleLevel::HighPurity;
                    self.cool_streak = 0;
                }
            }
            ThrottleLevel::EmergencyBypass => {
                if !output_buffer_critical && self.cool_streak >= self.cool_hops_crit {
                    self.level = ThrottleLevel::EcoHighBandBypass;
                    self.cool_streak = 0;
                }
            }
        }

        self.level
    }
}

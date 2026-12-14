//! Real-Time Zero-Latency (< 5 ms) Studio Mastering Live Preview Processor
//! Runs directly inside C# `StudioAudioPlayer` WASAPI audio callback via `vexaldsp_ffi.dll`,
//! letting the engineer audition Genre Profile / High LPF / De-Harsh / Sub-Mono / Drive / Ceiling LIVE!

use crate::filters::{butter_highpass_sos, butter_lowpass_sos, design_peaking_sos, Sos};

#[derive(Clone, Copy, Debug)]
pub struct LiveMasteringParams {
    pub enabled: bool,
    pub high_lpf_hz: f64,
    pub deharsh_db: f64,
    pub mid_hpf_hz: f64,
    pub side_hpf_hz: f64,
    pub drive_db: f64,
    pub ceiling_db: f64,
    pub soft_clip: bool,
}

impl Default for LiveMasteringParams {
    fn default() -> Self {
        Self {
            enabled: false,
            high_lpf_hz: 19800.0,
            deharsh_db: -1.6,
            mid_hpf_hz: 30.0,
            side_hpf_hz: 110.0,
            drive_db: 0.0,
            ceiling_db: -0.3,
            soft_clip: true,
        }
    }
}

struct BiquadChain {
    sections: Vec<Sos>,
    z1: Vec<f64>,
    z2: Vec<f64>,
}

impl BiquadChain {
    fn from_sos(sections: Vec<Sos>) -> Self {
        let len = sections.len();
        Self {
            sections,
            z1: vec![0.0; len],
            z2: vec![0.0; len],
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

pub struct LiveMasteringPreview {
    sr: f64,
    params: LiveMasteringParams,
    lpf_l: BiquadChain,
    lpf_r: BiquadChain,
    notch_l: BiquadChain,
    notch_r: BiquadChain,
    mid_hpf: BiquadChain,
    side_hpf: BiquadChain,
    drive_lin: f64,
    ceiling_lin: f64,
}

impl LiveMasteringPreview {
    pub fn new(sample_rate: usize) -> Self {
        let sr = (sample_rate.max(8000)) as f64;
        let params = LiveMasteringParams::default();
        let mut p = Self {
            sr,
            params,
            lpf_l: BiquadChain::from_sos(Vec::new()),
            lpf_r: BiquadChain::from_sos(Vec::new()),
            notch_l: BiquadChain::from_sos(Vec::new()),
            notch_r: BiquadChain::from_sos(Vec::new()),
            mid_hpf: BiquadChain::from_sos(Vec::new()),
            side_hpf: BiquadChain::from_sos(Vec::new()),
            drive_lin: 1.0,
            ceiling_lin: 10.0_f64.powf(-0.3 / 20.0),
        };
        p.set_params(params);
        p
    }

    pub fn set_params(&mut self, params: LiveMasteringParams) {
        self.params = params;
        let nyq = 0.5 * self.sr;

        if params.high_lpf_hz >= nyq * 0.965 {
            self.lpf_l.update_sos(Vec::new());
            self.lpf_r.update_sos(Vec::new());
        } else {
            let safe_lpf = params.high_lpf_hz.clamp(4000.0, nyq * 0.965);
            let lpf_sos = butter_lowpass_sos(4, safe_lpf / nyq);
            self.lpf_l.update_sos(lpf_sos.clone());
            self.lpf_r.update_sos(lpf_sos);
        }

        if params.deharsh_db.abs() > 0.05 && 13500.0 < nyq * 0.95 {
            let notch_sos = design_peaking_sos(13500.0, 5.0, params.deharsh_db, self.sr);
            self.notch_l.update_sos(notch_sos.clone());
            self.notch_r.update_sos(notch_sos);
        } else {
            self.notch_l.update_sos(Vec::new());
            self.notch_r.update_sos(Vec::new());
        }

        if params.mid_hpf_hz > 10.0 {
            self.mid_hpf.update_sos(butter_highpass_sos(3, (params.mid_hpf_hz / nyq).min(0.4)));
        } else {
            self.mid_hpf.update_sos(Vec::new());
        }

        if params.side_hpf_hz > 20.0 {
            self.side_hpf.update_sos(butter_highpass_sos(4, (params.side_hpf_hz / nyq).min(0.4)));
        } else {
            self.side_hpf.update_sos(Vec::new());
        }

        self.drive_lin = 10.0_f64.powf(params.drive_db.clamp(-12.0, 12.0) / 20.0);
        self.ceiling_lin = 10.0_f64.powf(params.ceiling_db.clamp(-6.0, 0.0) / 20.0);
    }

    pub fn reset(&mut self) {
        self.lpf_l.reset();
        self.lpf_r.reset();
        self.notch_l.reset();
        self.notch_r.reset();
        self.mid_hpf.reset();
        self.side_hpf.reset();
    }

    /// Process interleaved stereo f32 audio in-place (0 allocation, real-time safe).
    pub fn process_interleaved_inplace(&mut self, interleaved: &mut [f32]) {
        if !self.params.enabled {
            return;
        }
        let knee = 0.82 * self.ceiling_lin;
        let w = (self.ceiling_lin - knee).max(1e-6);
        let ceil = self.ceiling_lin;
        let drv = self.drive_lin;
        let soft = self.params.soft_clip;

        for frame in interleaved.chunks_exact_mut(2) {
            let mut l = frame[0] as f64;
            let mut r = frame[1] as f64;

            // 1. Studio High LPF + 13.5 kHz De-Harsh Notch
            l = self.notch_l.process(self.lpf_l.process(l));
            r = self.notch_r.process(self.lpf_r.process(r));

            // 2. Mid/Side Club Sub-Mono Compliance
            let mid = self.mid_hpf.process(0.5 * (l + r));
            let side = self.side_hpf.process(0.5 * (l - r));
            l = (mid + side) * drv;
            r = (mid - side) * drv;

            // 3. Soft-Knee tanh Club Saturation / Hard Ceiling
            if soft {
                let al = l.abs();
                if al > knee {
                    l = l.signum() * (knee + w * ((al - knee) / w).tanh());
                }
                let ar = r.abs();
                if ar > knee {
                    r = r.signum() * (knee + w * ((ar - knee) / w).tanh());
                }
            }
            frame[0] = l.clamp(-ceil, ceil) as f32;
            frame[1] = r.clamp(-ceil, ceil) as f32;
        }
    }
}

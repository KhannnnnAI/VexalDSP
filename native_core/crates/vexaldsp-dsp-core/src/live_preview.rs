//! Real-Time Zero-Latency (< 5 ms) Studio Mastering Live Preview Processor
//! Runs directly inside C# `StudioAudioPlayer` WASAPI audio callback via `vexaldsp_ffi.dll`,
//! mirroring the rendered Master chain:
//! 1. Minimum-Phase Genre LPF + 13.5 kHz De-Harsh Notch + 16.0 kHz Air-Slope High-Shelf
//! 2. Minimum-Phase LR4 Mid/Side Sub-Bass Centering (22 Hz Mid HPF + 130 Hz Side HPF)
//! 3. Zero-Allocation 3–12 kHz Tube/Tape Even-Harmonic Exciter (`0.32*x^2 - 0.05*x^3` + DC Blocker)
//! 4. Coupled Soft-Knee Clipper (`ceiling + clip_split_db`) + Single-Pass Peak Limiter (`release_ms`)

use crate::filters::{
    butter_bandpass_sos, butter_lowpass_sos, design_highshelf_sos, design_peaking_sos,
    lr4_highpass_sos, Sos,
};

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
    pub air_shelf_db: f64,
    pub exciter_mix: f64,
    pub clip_split_db: f64,
    pub release_ms: f64,
}

impl Default for LiveMasteringParams {
    fn default() -> Self {
        Self {
            enabled: false,
            high_lpf_hz: 19500.0,
            deharsh_db: -1.6,
            mid_hpf_hz: 22.0,
            side_hpf_hz: 130.0,
            drive_db: 0.0,
            ceiling_db: -1.0,
            soft_clip: true,
            air_shelf_db: -1.2,
            exciter_mix: 0.12,
            clip_split_db: 2.6,
            release_ms: 32.0,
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
    shelf_l: BiquadChain,
    shelf_r: BiquadChain,
    mid_hpf: BiquadChain,
    side_hpf: BiquadChain,
    exc_bp_l: BiquadChain,
    exc_bp_r: BiquadChain,
    exc_dc_x_l: f64,
    exc_dc_y_l: f64,
    exc_dc_x_r: f64,
    exc_dc_y_r: f64,
    exciter_mix: f64,
    drive_lin: f64,
    ceiling_lin: f64,
    clip_ceil_lin: f64,
    lim_gain: f64,
    lim_alpha_rel: f64,
}

impl LiveMasteringPreview {
    pub fn new(sample_rate: usize) -> Self {
        let sr = (sample_rate.max(8000)) as f64;
        let params = LiveMasteringParams::default();
        let nyq = 0.5 * sr;
        let exc_sos = if nyq > 13000.0 {
            butter_bandpass_sos(2, 3000.0 / nyq, 12000.0_f64.min(nyq * 0.85) / nyq)
        } else {
            Vec::new()
        };
        let mut p = Self {
            sr,
            params,
            lpf_l: BiquadChain::from_sos(Vec::new()),
            lpf_r: BiquadChain::from_sos(Vec::new()),
            notch_l: BiquadChain::from_sos(Vec::new()),
            notch_r: BiquadChain::from_sos(Vec::new()),
            shelf_l: BiquadChain::from_sos(Vec::new()),
            shelf_r: BiquadChain::from_sos(Vec::new()),
            mid_hpf: BiquadChain::from_sos(Vec::new()),
            side_hpf: BiquadChain::from_sos(Vec::new()),
            exc_bp_l: BiquadChain::from_sos(exc_sos.clone()),
            exc_bp_r: BiquadChain::from_sos(exc_sos),
            exc_dc_x_l: 0.0,
            exc_dc_y_l: 0.0,
            exc_dc_x_r: 0.0,
            exc_dc_y_r: 0.0,
            exciter_mix: 0.12,
            drive_lin: 1.0,
            ceiling_lin: 10.0_f64.powf(-1.0 / 20.0),
            clip_ceil_lin: 10.0_f64.powf(1.6 / 20.0),
            lim_gain: 1.0,
            lim_alpha_rel: (-1.0 / (0.032 * sr).max(1.0)).exp(),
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
            let order = if safe_lpf <= 20000.0 { 2 } else { 4 };
            let lpf_sos = butter_lowpass_sos(order, safe_lpf / nyq);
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

        if params.air_shelf_db.abs() > 0.05 && 16000.0 < nyq * 0.92 && params.high_lpf_hz < nyq * 0.965 {
            let shelf_sos = design_highshelf_sos(16000.0, 0.707, params.air_shelf_db.clamp(-8.0, 4.0), self.sr);
            self.shelf_l.update_sos(shelf_sos.clone());
            self.shelf_r.update_sos(shelf_sos);
        } else {
            self.shelf_l.update_sos(Vec::new());
            self.shelf_r.update_sos(Vec::new());
        }

        if params.mid_hpf_hz > 10.0 {
            self.mid_hpf.update_sos(lr4_highpass_sos((params.mid_hpf_hz / nyq).min(0.4)));
        } else {
            self.mid_hpf.update_sos(Vec::new());
        }

        if params.side_hpf_hz > 20.0 {
            self.side_hpf.update_sos(lr4_highpass_sos((params.side_hpf_hz / nyq).min(0.4)));
        } else {
            self.side_hpf.update_sos(Vec::new());
        }

        self.exciter_mix = params.exciter_mix.clamp(0.0, 0.25);
        self.drive_lin = 10.0_f64.powf(params.drive_db.clamp(-12.0, 12.0) / 20.0);
        let ceil_db = params.ceiling_db.clamp(-6.0, 0.0);
        self.ceiling_lin = 10.0_f64.powf(ceil_db / 20.0);
        let split_db = params.clip_split_db.clamp(0.2, 6.0);
        self.clip_ceil_lin = 10.0_f64.powf((ceil_db + split_db) / 20.0);
        let rel_s = (params.release_ms.clamp(5.0, 120.0) * 0.001).max(0.005);
        self.lim_alpha_rel = (-1.0 / (rel_s * self.sr).max(1.0)).exp();
    }

    pub fn reset(&mut self) {
        self.lpf_l.reset();
        self.lpf_r.reset();
        self.notch_l.reset();
        self.notch_r.reset();
        self.shelf_l.reset();
        self.shelf_r.reset();
        self.mid_hpf.reset();
        self.side_hpf.reset();
        self.exc_bp_l.reset();
        self.exc_bp_r.reset();
        self.exc_dc_x_l = 0.0;
        self.exc_dc_y_l = 0.0;
        self.exc_dc_x_r = 0.0;
        self.exc_dc_y_r = 0.0;
        self.lim_gain = 1.0;
    }

    /// Process interleaved stereo f32 audio in-place (0 allocation, real-time safe < 1 ms).
    pub fn process_interleaved_inplace(&mut self, interleaved: &mut [f32]) {
        if !self.params.enabled {
            return;
        }
        let clip_ceil = self.clip_ceil_lin;
        let clip_knee = 0.92 * clip_ceil;
        let clip_w = (clip_ceil - clip_knee).max(1e-6);
        let ceil = self.ceiling_lin;
        let drv = self.drive_lin;
        let soft = self.params.soft_clip;
        let exc_mix = self.exciter_mix;
        let alpha_rel = self.lim_alpha_rel;
        let one_m_rel = 1.0 - alpha_rel;

        for frame in interleaved.chunks_exact_mut(2) {
            let mut l = frame[0] as f64;
            let mut r = frame[1] as f64;

            // 1. Minimum-Phase Genre LPF + 13.5 kHz De-Harsh Notch + 16 kHz Air High-Shelf
            l = self.shelf_l.process(self.notch_l.process(self.lpf_l.process(l)));
            r = self.shelf_r.process(self.notch_r.process(self.lpf_r.process(r)));

            // 2. Minimum-Phase LR4 Mid/Side Club Sub-Mono Compliance
            let mid = self.mid_hpf.process(0.5 * (l + r));
            let side = self.side_hpf.process(0.5 * (l - r));
            l = mid + side;
            r = mid - side;

            // 3. Zero-Allocation Tube/Tape Even-Harmonic Exciter (3–12 kHz + 1-pole DC blocker)
            if exc_mix > 1e-4 {
                let bl = self.exc_bp_l.process(l).clamp(-1.5, 1.5);
                let br = self.exc_bp_r.process(r).clamp(-1.5, 1.5);
                let hl_raw = 0.32 * bl * bl - 0.05 * bl * bl * bl;
                let hr_raw = 0.32 * br * br - 0.05 * br * br * br;
                let hl = hl_raw - self.exc_dc_x_l + 0.995 * self.exc_dc_y_l;
                self.exc_dc_x_l = hl_raw;
                self.exc_dc_y_l = hl;
                let hr = hr_raw - self.exc_dc_x_r + 0.995 * self.exc_dc_y_r;
                self.exc_dc_x_r = hr_raw;
                self.exc_dc_y_r = hr;
                l += exc_mix * hl;
                r += exc_mix * hr;
            }

            l *= drv;
            r *= drv;

            // 4. Coupled Soft-Knee Clipper (ceiling + clip_split_db)
            if soft {
                let al = l.abs();
                if al > clip_knee {
                    l = l.signum() * (clip_knee + clip_w * ((al - clip_knee) / clip_w).tanh());
                }
                let ar = r.abs();
                if ar > clip_knee {
                    r = r.signum() * (clip_knee + clip_w * ((ar - clip_knee) / clip_w).tanh());
                }
            }

            // 5. Single-Pass Stereo-Linked Peak Limiter with matched `release_ms`
            let pk = l.abs().max(r.abs());
            let target_g = if pk > ceil { ceil / pk } else { 1.0 };
            if target_g < self.lim_gain {
                self.lim_gain = target_g;
            } else {
                self.lim_gain = alpha_rel * self.lim_gain + one_m_rel * target_g;
            }
            let g = self.lim_gain.min(target_g);
            frame[0] = (l * g).clamp(-ceil, ceil) as f32;
            frame[1] = (r * g).clamp(-ceil, ceil) as f32;
        }
    }
}

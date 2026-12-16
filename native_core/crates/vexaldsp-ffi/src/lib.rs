//! C-ABI FFI DLL (`vexaldsp_ffi.dll`) for C# Avalonia 12 (.NET 10 `[LibraryImport]`)
//! Exposes zero-GC, SIMD-accelerated real-time engines directly to the C# UI:
//! 1. `EbuR128RealtimeMeter` (exact parity with Python Backend EBU R128 + 4x True Peak)
//! 2. `RealtimeFftEngine` (2-in-1 complex FFT up to 65536 pts @ 60-120 FPS, 0 GC alloc)
//! 3. `StereoWaveformAnalyzer` (native Symphonia decode + 2048-bin multiband waveform in < 80 ms)
//! 4. `LiveMasteringPreview` (zero-latency real-time Genre/LPF/De-Harsh/Sub-Mono/Clipper auditioning)

use vexaldsp_dsp_core::analyzer_rt::RealtimeFftEngine;
use vexaldsp_dsp_core::club_stage_sim::{
    ClubStageParams, ClubStageSimulator, DiagnosticMonitorMode, SpeakerEqBand, SpeakerEqBandType,
};
use vexaldsp_dsp_core::ebur128::EbuR128RealtimeMeter;
use vexaldsp_dsp_core::live_preview::{LiveMasteringParams, LiveMasteringPreview};
use vexaldsp_dsp_core::stem_mixer::{
    ResidualBlendMode, StemChannelConfig, StemMixerEngine, StemMixerMeters, MAX_STEM_CHANNELS,
};
use vexaldsp_dsp_core::waveform::compute_stereo_waveform_from_file;
use vexaldsp_live_stems::{EpPreference, LiveEngineMode, LiveEngineTelemetry, RealtimeStemEngine};
use std::ffi::CStr;
use std::os::raw::c_char;
use std::path::Path;
use std::slice;

// =========================================================================
// 0. ENGINE CAPABILITIES TELEMETRY
// =========================================================================

#[no_mangle]
pub unsafe extern "C" fn vexaldsp_engine_info(out_buf: *mut u8, max_len: usize) -> usize {
    if out_buf.is_null() || max_len == 0 {
        return 0;
    }
    let info = vexaldsp_dsp_core::engine_capabilities();
    let bytes = info.as_bytes();
    let copy_len = bytes.len().min(max_len - 1);
    std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf, copy_len);
    *out_buf.add(copy_len) = 0;
    copy_len
}

// =========================================================================
// 1. REAL-TIME EBU R128 + 4x TRUE PEAK METER
// =========================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct FfiLoudnessSnapshot {
    pub momentary_lufs: f32,
    pub short_term_lufs: f32,
    pub integrated_lufs: f32,
    pub rms_fast_db: f32,
    pub block_true_peak_l: f32,
    pub block_true_peak_r: f32,
    pub session_max_true_peak: f32,
}

#[no_mangle]
pub extern "C" fn ebu_meter_create(sample_rate: i32) -> *mut EbuR128RealtimeMeter {
    let meter = EbuR128RealtimeMeter::new(sample_rate.max(8000) as usize);
    Box::into_raw(Box::new(meter))
}

#[no_mangle]
pub unsafe extern "C" fn ebu_meter_destroy(ptr: *mut EbuR128RealtimeMeter) {
    if !ptr.is_null() {
        drop(Box::from_raw(ptr));
    }
}

#[no_mangle]
pub unsafe extern "C" fn ebu_meter_reset(ptr: *mut EbuR128RealtimeMeter) {
    if let Some(m) = ptr.as_mut() {
        m.reset();
    }
}

#[no_mangle]
pub unsafe extern "C" fn ebu_meter_reset_integrated(ptr: *mut EbuR128RealtimeMeter) {
    if let Some(m) = ptr.as_mut() {
        m.reset_integrated_and_max_tp();
    }
}

/// Process a batch of interleaved stereo samples `[L0, R0, L1, R1, ...]` of `frames` frames.
/// Returns maximum 4x True Peak encountered in this batch.
#[no_mangle]
pub unsafe extern "C" fn ebu_meter_process_interleaved(
    ptr: *mut EbuR128RealtimeMeter,
    interleaved: *const f32,
    frames: i32,
) -> f32 {
    let Some(m) = ptr.as_mut() else { return 0.0; };
    if interleaved.is_null() || frames <= 0 {
        return 0.0;
    }
    let data = slice::from_raw_parts(interleaved, (frames as usize) * 2);
    let mut max_tp = 0.0_f32;
    for pair in data.chunks_exact(2) {
        let tp = m.process_sample(pair[0], pair[1]);
        if tp > max_tp {
            max_tp = tp;
        }
    }
    max_tp
}

/// Process a single stereo sample `(l, r)`, returning instantaneous 4x True Peak.
#[no_mangle]
pub unsafe extern "C" fn ebu_meter_process_sample(
    ptr: *mut EbuR128RealtimeMeter,
    l: f32,
    r: f32,
) -> f32 {
    match ptr.as_mut() {
        Some(m) => m.process_sample(l, r),
        None => 0.0,
    }
}

#[no_mangle]
pub unsafe extern "C" fn ebu_meter_snapshot(
    ptr: *mut EbuR128RealtimeMeter,
    out: *mut FfiLoudnessSnapshot,
) -> i32 {
    let (Some(m), Some(dst)) = (ptr.as_mut(), out.as_mut()) else {
        return 0;
    };
    let s = m.snapshot_and_clear_block_tp();
    *dst = FfiLoudnessSnapshot {
        momentary_lufs: s.momentary_lufs,
        short_term_lufs: s.short_term_lufs,
        integrated_lufs: s.integrated_lufs,
        rms_fast_db: s.rms_fast_db,
        block_true_peak_l: s.block_true_peak_l,
        block_true_peak_r: s.block_true_peak_r,
        session_max_true_peak: s.session_max_true_peak,
    };
    1
}

// =========================================================================
// 2. REAL-TIME 65536-PT 2-IN-1 FFT ENGINE
// =========================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct FfiFftSummary {
    pub peak_freq_hz: f64,
    pub peak_db: f32,
    pub spectral_centroid_norm: f32,
}

#[no_mangle]
pub extern "C" fn rt_fft_create(sample_rate: i32) -> *mut RealtimeFftEngine {
    let eng = RealtimeFftEngine::new(sample_rate.max(8000) as usize);
    Box::into_raw(Box::new(eng))
}

#[no_mangle]
pub unsafe extern "C" fn rt_fft_destroy(ptr: *mut RealtimeFftEngine) {
    if !ptr.is_null() {
        drop(Box::from_raw(ptr));
    }
}

#[no_mangle]
pub unsafe extern "C" fn rt_fft_compute_2in1(
    ptr: *mut RealtimeFftEngine,
    ring_l: *const f32,
    ring_r: *const f32,
    ring_len: i32,
    ring_write: i32,
    fft_len: i32,
    out_comb_db: *mut f32,
    out_mid_db: *mut f32,
    out_side_db: *mut f32,
    out_left_db: *mut f32,
    out_right_db: *mut f32,
    out_summary: *mut FfiFftSummary,
) -> i32 {
    let Some(eng) = ptr.as_mut() else { return 0; };
    if ring_l.is_null()
        || ring_r.is_null()
        || out_comb_db.is_null()
        || out_mid_db.is_null()
        || out_side_db.is_null()
        || out_left_db.is_null()
        || out_right_db.is_null()
        || ring_len <= 0
        || fft_len <= 0
    {
        return 0;
    }
    let rlen = ring_len as usize;
    let flen = fft_len as usize;
    let half = flen / 2;

    let rl = slice::from_raw_parts(ring_l, rlen);
    let rr = slice::from_raw_parts(ring_r, rlen);
    let comb = slice::from_raw_parts_mut(out_comb_db, half);
    let mid = slice::from_raw_parts_mut(out_mid_db, half);
    let side = slice::from_raw_parts_mut(out_side_db, half);
    let left = slice::from_raw_parts_mut(out_left_db, half);
    let right = slice::from_raw_parts_mut(out_right_db, half);

    let (pf, pdb, cent) = eng.compute_2in1_magnitudes(
        rl,
        rr,
        ring_write.max(0) as usize,
        flen,
        comb,
        mid,
        side,
        left,
        right,
    );
    if let Some(s) = out_summary.as_mut() {
        *s = FfiFftSummary {
            peak_freq_hz: pf,
            peak_db: pdb,
            spectral_centroid_norm: cent,
        };
    }
    1
}

// =========================================================================
// 3. ULTRA-FAST FULL-TRACK MULTIBAND STEREO WAVEFORM
// =========================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct FfiWaveformMeta {
    pub sample_rate: i32,
    pub bins: i32,
    pub duration_sec: f64,
}

#[no_mangle]
pub unsafe extern "C" fn waveform_compute_file(
    file_path_utf8: *const c_char,
    requested_bins: i32,
    out_min_l: *mut f32,
    out_max_l: *mut f32,
    out_rms_l: *mut f32,
    out_tone_l: *mut f32,
    out_min_r: *mut f32,
    out_max_r: *mut f32,
    out_rms_r: *mut f32,
    out_tone_r: *mut f32,
    out_meta: *mut FfiWaveformMeta,
) -> i32 {
    if file_path_utf8.is_null()
        || out_min_l.is_null()
        || out_max_l.is_null()
        || out_rms_l.is_null()
        || out_tone_l.is_null()
        || out_min_r.is_null()
        || out_max_r.is_null()
        || out_rms_r.is_null()
        || out_tone_r.is_null()
        || out_meta.is_null()
        || requested_bins < 128
    {
        return 0;
    }
    let Ok(path_str) = CStr::from_ptr(file_path_utf8).to_str() else {
        return 0;
    };
    let Ok(res) = compute_stereo_waveform_from_file(Path::new(path_str), requested_bins as usize) else {
        return 0;
    };
    let n = res.bins.min(requested_bins as usize);
    std::ptr::copy_nonoverlapping(res.min_l.as_ptr(), out_min_l, n);
    std::ptr::copy_nonoverlapping(res.max_l.as_ptr(), out_max_l, n);
    std::ptr::copy_nonoverlapping(res.rms_l.as_ptr(), out_rms_l, n);
    std::ptr::copy_nonoverlapping(res.tone_l.as_ptr(), out_tone_l, n);
    std::ptr::copy_nonoverlapping(res.min_r.as_ptr(), out_min_r, n);
    std::ptr::copy_nonoverlapping(res.max_r.as_ptr(), out_max_r, n);
    std::ptr::copy_nonoverlapping(res.rms_r.as_ptr(), out_rms_r, n);
    std::ptr::copy_nonoverlapping(res.tone_r.as_ptr(), out_tone_r, n);
    *out_meta = FfiWaveformMeta {
        sample_rate: res.sample_rate as i32,
        bins: n as i32,
        duration_sec: res.duration_sec,
    };
    1
}

// =========================================================================
// 4. REAL-TIME LIVE MASTERING PREVIEW PROCESSOR
// =========================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FfiLiveMasteringParams {
    pub enabled: i32,
    pub high_lpf_hz: f64,
    pub deharsh_db: f64,
    pub mid_hpf_hz: f64,
    pub side_hpf_hz: f64,
    pub drive_db: f64,
    pub ceiling_db: f64,
    pub soft_clip: i32,
    pub pad: i32,
    pub air_shelf_db: f64,
    pub exciter_mix: f64,
    pub clip_split_db: f64,
    pub release_ms: f64,
}

#[no_mangle]
pub extern "C" fn live_preview_create(sample_rate: i32) -> *mut LiveMasteringPreview {
    let p = LiveMasteringPreview::new(sample_rate.max(8000) as usize);
    Box::into_raw(Box::new(p))
}

#[no_mangle]
pub unsafe extern "C" fn live_preview_destroy(ptr: *mut LiveMasteringPreview) {
    if !ptr.is_null() {
        drop(Box::from_raw(ptr));
    }
}

#[no_mangle]
pub unsafe extern "C" fn live_preview_set_params(
    ptr: *mut LiveMasteringPreview,
    params: FfiLiveMasteringParams,
) {
    if let Some(p) = ptr.as_mut() {
        p.set_params(LiveMasteringParams {
            enabled: params.enabled != 0,
            high_lpf_hz: params.high_lpf_hz,
            deharsh_db: params.deharsh_db,
            mid_hpf_hz: params.mid_hpf_hz,
            side_hpf_hz: params.side_hpf_hz,
            drive_db: params.drive_db,
            ceiling_db: params.ceiling_db,
            soft_clip: params.soft_clip != 0,
            air_shelf_db: params.air_shelf_db,
            exciter_mix: params.exciter_mix,
            clip_split_db: if params.clip_split_db > 0.05 { params.clip_split_db } else { 2.6 },
            release_ms: if params.release_ms > 1.0 { params.release_ms } else { 32.0 },
        });
    }
}

#[no_mangle]
pub unsafe extern "C" fn live_preview_reset(ptr: *mut LiveMasteringPreview) {
    if let Some(p) = ptr.as_mut() {
        p.reset();
    }
}

#[no_mangle]
pub unsafe extern "C" fn live_preview_process_interleaved(
    ptr: *mut LiveMasteringPreview,
    interleaved: *mut f32,
    frames: i32,
) {
    let Some(p) = ptr.as_mut() else { return; };
    if interleaved.is_null() || frames <= 0 {
        return;
    }
    let slice = slice::from_raw_parts_mut(interleaved, (frames as usize) * 2);
    p.process_interleaved_inplace(slice);
}

// =========================================================================
// 5. REAL-TIME CLUB & STAGE SPEAKER / VENUE ACOUSTIC SIMULATOR
// =========================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct FfiSpeakerEqBand {
    pub band_type: i32, // 0=Off, 1=Peaking, 2=LowShelf, 3=HighShelf
    pub _pad: i32,
    pub freq_hz: f64,
    pub q: f64,
    pub gain_db: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FfiClubStageParams {
    pub sim_enabled: i32,
    pub diagnostic_mode: i32, // 0=Full, 1=SoloSub150, 2=KickSub30_120, 3=HarshnessFocus, 4=MonoSum, 5=Mid, 6=Side
    pub wet_ratio: f32,
    pub makeup_gain_db: f32,
    pub crossfeed: f32,
    pub pa_limiter_enabled: i32,
    pub pa_drive_db: f32,
    pub pa_ceiling_db: f32,
    pub air_lpf_hz: f64,
    pub eq0: FfiSpeakerEqBand,
    pub eq1: FfiSpeakerEqBand,
    pub eq2: FfiSpeakerEqBand,
    pub eq3: FfiSpeakerEqBand,
    // ---- v3 additions (appended to keep the leading layout stable) ----
    pub air_shelf_db: f64,
    pub tone_trim_db: f64,
    pub headroom_db: f32,
    pub safety_limiter_enabled: i32,
    pub safety_ceiling_db: f32,
    pub _pad: i32,
}

impl FfiSpeakerEqBand {
    fn to_core(self) -> SpeakerEqBand {
        SpeakerEqBand {
            band_type: SpeakerEqBandType::from_i32(self.band_type),
            freq_hz: self.freq_hz,
            q: self.q,
            gain_db: self.gain_db,
        }
    }
}

#[no_mangle]
pub extern "C" fn club_sim_create(sample_rate: i32) -> *mut ClubStageSimulator {
    let sim = ClubStageSimulator::new(sample_rate.max(8000) as usize);
    Box::into_raw(Box::new(sim))
}

#[no_mangle]
pub unsafe extern "C" fn club_sim_destroy(ptr: *mut ClubStageSimulator) {
    if !ptr.is_null() {
        drop(Box::from_raw(ptr));
    }
}

#[no_mangle]
pub unsafe extern "C" fn club_sim_reset(ptr: *mut ClubStageSimulator) {
    if let Some(sim) = ptr.as_mut() {
        sim.reset();
    }
}

#[no_mangle]
pub unsafe extern "C" fn club_sim_load_ir(
    ptr: *mut ClubStageSimulator,
    ir_left: *const f32,
    ir_right: *const f32,
    ir_frames: i32,
) -> i32 {
    let Some(sim) = ptr.as_mut() else { return 0; };
    if ir_left.is_null() || ir_right.is_null() || ir_frames <= 0 {
        sim.load_ir(&[], &[]);
        return 0;
    }
    let len = ir_frames as usize;
    let l = slice::from_raw_parts(ir_left, len);
    let r = slice::from_raw_parts(ir_right, len);
    sim.load_ir(l, r);
    1
}

#[no_mangle]
pub unsafe extern "C" fn club_sim_set_params(
    ptr: *mut ClubStageSimulator,
    params: FfiClubStageParams,
) {
    if let Some(sim) = ptr.as_mut() {
        sim.set_params(ClubStageParams {
            sim_enabled: params.sim_enabled != 0,
            wet_ratio: params.wet_ratio,
            makeup_gain_db: params.makeup_gain_db,
            crossfeed: params.crossfeed,
            air_lpf_hz: params.air_lpf_hz,
            air_shelf_db: params.air_shelf_db,
            tone_trim_db: params.tone_trim_db,
            headroom_db: params.headroom_db,
            pa_limiter_enabled: params.pa_limiter_enabled != 0,
            pa_drive_db: params.pa_drive_db,
            pa_ceiling_db: params.pa_ceiling_db,
            safety_limiter_enabled: params.safety_limiter_enabled != 0,
            safety_ceiling_db: params.safety_ceiling_db,
            diagnostic_mode: DiagnosticMonitorMode::from_i32(params.diagnostic_mode),
            eq_bands: [
                params.eq0.to_core(),
                params.eq1.to_core(),
                params.eq2.to_core(),
                params.eq3.to_core(),
            ],
        });
    }
}

/// Process interleaved stereo `f32` audio in-place.
/// Returns the peak Stage PA Limiter gain reduction in dB (`<= 0.0`) for this audio block.
#[no_mangle]
pub unsafe extern "C" fn club_sim_process_interleaved(
    ptr: *mut ClubStageSimulator,
    interleaved: *mut f32,
    frames: i32,
) -> f32 {
    let Some(sim) = ptr.as_mut() else { return 0.0; };
    if interleaved.is_null() || frames <= 0 {
        return 0.0;
    }
    let slice = slice::from_raw_parts_mut(interleaved, (frames as usize) * 2);
    sim.process_interleaved_inplace(slice)
}

// =========================================================================
// 6. REAL-TIME MULTI-STEM MIXER ENGINE (ZERO-CLICK 12ms COSINE RAMP)
// =========================================================================

#[no_mangle]
pub extern "C" fn stem_mixer_create(sample_rate: i32, num_stems: i32) -> *mut StemMixerEngine {
    let engine = StemMixerEngine::new(
        sample_rate.max(8000) as usize,
        num_stems.clamp(1, MAX_STEM_CHANNELS as i32) as usize,
    );
    Box::into_raw(Box::new(engine))
}

#[no_mangle]
pub unsafe extern "C" fn stem_mixer_destroy(ptr: *mut StemMixerEngine) {
    if !ptr.is_null() {
        drop(Box::from_raw(ptr));
    }
}

#[no_mangle]
pub unsafe extern "C" fn stem_mixer_set_num_stems(ptr: *mut StemMixerEngine, num_stems: i32) {
    if let Some(m) = ptr.as_mut() {
        m.set_num_stems(num_stems.clamp(1, MAX_STEM_CHANNELS as i32) as usize);
    }
}

#[no_mangle]
pub unsafe extern "C" fn stem_mixer_set_channel(
    ptr: *mut StemMixerEngine,
    idx: i32,
    muted: i32,
    solo: i32,
    kill: i32,
    gain_db: f32,
    pan: f32,
) {
    if let Some(m) = ptr.as_mut() {
        if idx >= 0 && (idx as usize) < MAX_STEM_CHANNELS {
            m.set_channel(
                idx as usize,
                StemChannelConfig {
                    muted: muted != 0,
                    solo: solo != 0,
                    kill: kill != 0,
                    gain_db,
                    pan,
                },
            );
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn stem_mixer_set_residual_mode(ptr: *mut StemMixerEngine, mode: i32) {
    if let Some(m) = ptr.as_mut() {
        m.set_residual_mode(ResidualBlendMode::from_i32(mode));
    }
}

#[no_mangle]
pub unsafe extern "C" fn stem_mixer_set_master_gain_db(ptr: *mut StemMixerEngine, gain_db: f32) {
    if let Some(m) = ptr.as_mut() {
        m.set_master_gain_db(gain_db);
    }
}

#[no_mangle]
pub unsafe extern "C" fn stem_mixer_reset_all(ptr: *mut StemMixerEngine) {
    if let Some(m) = ptr.as_mut() {
        m.reset_all_unmuted();
    }
}

/// Mix `num_stems` interleaved stereo stem buffers (and optional `residual_ptr`) into `out_interleaved`.
/// Zero heap allocations; writes 60 FPS per-stem Peak/RMS telemetry to `out_meters` if non-null.
#[no_mangle]
pub unsafe extern "C" fn stem_mixer_process(
    ptr: *mut StemMixerEngine,
    stem_ptrs: *const *const f32,
    num_stems: i32,
    residual_ptr: *const f32,
    out_interleaved: *mut f32,
    frames: i32,
    out_meters: *mut StemMixerMeters,
) -> i32 {
    let Some(m) = ptr.as_mut() else { return 0; };
    if stem_ptrs.is_null() || out_interleaved.is_null() || frames <= 0 || num_stems <= 0 {
        return 0;
    }

    let n = (num_stems as usize).min(MAX_STEM_CHANNELS);
    let total_samples = (frames as usize) * 2;
    let empty: &[f32] = &[];
    let mut slices: [&[f32]; MAX_STEM_CHANNELS] = [empty; MAX_STEM_CHANNELS];

    for i in 0..n {
        let p = *stem_ptrs.add(i);
        if !p.is_null() {
            slices[i] = slice::from_raw_parts(p, total_samples);
        }
    }

    let residual = if !residual_ptr.is_null() {
        Some(slice::from_raw_parts(residual_ptr, total_samples))
    } else {
        None
    };

    let out_slice = slice::from_raw_parts_mut(out_interleaved, total_samples);
    let meters = m.process_block(&slices[..n], residual, out_slice, frames as usize);
    if !out_meters.is_null() {
        *out_meters = meters;
    }
    1
}

// =========================================================================
// 7. REAL-TIME (< 100 ms) CAUSAL ONNX LIVE STEM ENGINE
// =========================================================================

/// Create and start the in-process 3-thread real-time stem separation engine.
/// - `model_path_utf8`: path to Causal ONNX model (empty string or null = STFT/iSTFT Identity Passthrough)
/// - `ep_mode`: `0=Auto (DirectML->CUDA->CPU)`, `1=DirectML`, `2=CUDA`, `3=CPU`
/// - `dml_device_id`: DirectML GPU adapter index (`0` = primary GPU, `1` = secondary/iGPU)
/// - `sample_rate`: capture/render sample rate (e.g. `44100` or `48000`)
/// - `n_fft`: `0` -> default `2048`
/// - `hop_size`: `0` -> default `512`
#[no_mangle]
pub unsafe extern "C" fn live_engine_create(
    model_path_utf8: *const c_char,
    ep_mode: i32,
    dml_device_id: i32,
    sample_rate: i32,
    n_fft: i32,
    hop_size: i32,
) -> *mut RealtimeStemEngine {
    let model_path = if !model_path_utf8.is_null() {
        CStr::from_ptr(model_path_utf8)
            .to_str()
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(Path::new)
    } else {
        None
    };

    match RealtimeStemEngine::create(
        model_path,
        EpPreference::from_i32(ep_mode),
        dml_device_id.max(0),
        sample_rate.max(8000) as usize,
        n_fft.max(0) as usize,
        hop_size.max(0) as usize,
    ) {
        Ok(engine) => Box::into_raw(Box::new(engine)),
        Err(e) => {
            eprintln!("[vexaldsp_ffi] live_engine_create failed: {e}");
            std::ptr::null_mut()
        }
    }
}

/// Create and start the 3-thread **Hybrid HQ Engine** (`1 = 2-Stem HQ Fast ~135ms`,
/// `2 = 4-Stem Cascaded Hybrid HQ ~148ms` fusing `MDX-HQ3 dim_t=32` + `Band-SCNet Causal 2.60M`).
#[no_mangle]
pub unsafe extern "C" fn live_hybrid_engine_create(
    mdx_model_path_utf8: *const c_char,
    scnet_model_path_utf8: *const c_char,
    hybrid_mode: i32,
    ep_mode: i32,
    dml_device_id: i32,
    sample_rate: i32,
) -> *mut RealtimeStemEngine {
    let mdx_path = if !mdx_model_path_utf8.is_null() {
        CStr::from_ptr(mdx_model_path_utf8)
            .to_str()
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(Path::new)
    } else {
        None
    };

    let scnet_path = if !scnet_model_path_utf8.is_null() {
        CStr::from_ptr(scnet_model_path_utf8)
            .to_str()
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(Path::new)
    } else {
        None
    };

    match RealtimeStemEngine::create_hybrid(
        mdx_path,
        scnet_path,
        LiveEngineMode::from_i32(hybrid_mode),
        EpPreference::from_i32(ep_mode),
        dml_device_id.max(0),
        sample_rate.max(8000) as usize,
    ) {
        Ok(engine) => Box::into_raw(Box::new(engine)),
        Err(e) => {
            eprintln!("[vexaldsp_ffi] live_hybrid_engine_create failed: {e}");
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn live_engine_destroy(ptr: *mut RealtimeStemEngine) {
    if !ptr.is_null() {
        drop(Box::from_raw(ptr));
    }
}

/// Push interleaved stereo float32 frames from Capture thread (zero heap allocations).
#[no_mangle]
pub unsafe extern "C" fn live_engine_push_input(
    ptr: *mut RealtimeStemEngine,
    interleaved: *const f32,
    frames: i32,
) -> i32 {
    let Some(eng) = ptr.as_ref() else { return 0; };
    if interleaved.is_null() || frames <= 0 {
        return 0;
    }
    let data = slice::from_raw_parts(interleaved, (frames as usize) * 2);
    eng.push_input_interleaved(data) as i32
}

/// Pull mixed & clock-drift-compensated stereo float32 frames on Render thread (zero heap allocations).
#[no_mangle]
pub unsafe extern "C" fn live_engine_pull_output(
    ptr: *mut RealtimeStemEngine,
    out_interleaved: *mut f32,
    frames: i32,
) -> i32 {
    let Some(eng) = ptr.as_ref() else { return 0; };
    if out_interleaved.is_null() || frames <= 0 {
        return 0;
    }
    let data = slice::from_raw_parts_mut(out_interleaved, (frames as usize) * 2);
    eng.pull_output_interleaved(data) as i32
}

#[no_mangle]
pub unsafe extern "C" fn live_engine_set_stem_params(
    ptr: *mut RealtimeStemEngine,
    idx: i32,
    muted: i32,
    solo: i32,
    kill: i32,
    gain_db: f32,
    pan: f32,
) {
    if let Some(eng) = ptr.as_ref() {
        if idx >= 0 {
            eng.set_stem_params(
                idx as usize,
                StemChannelConfig {
                    muted: muted != 0,
                    solo: solo != 0,
                    kill: kill != 0,
                    gain_db,
                    pan,
                },
            );
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn live_engine_set_master_gain_db(
    ptr: *mut RealtimeStemEngine,
    gain_db: f32,
) {
    if let Some(eng) = ptr.as_ref() {
        eng.set_master_gain_db(gain_db);
    }
}

#[no_mangle]
pub unsafe extern "C" fn live_engine_set_residual_mode(
    ptr: *mut RealtimeStemEngine,
    mode: i32,
) {
    if let Some(eng) = ptr.as_ref() {
        eng.set_residual_mode(ResidualBlendMode::from_i32(mode));
    }
}

#[no_mangle]
pub unsafe extern "C" fn live_engine_reset_all(ptr: *mut RealtimeStemEngine) {
    if let Some(eng) = ptr.as_ref() {
        eng.reset_all_stems();
    }
}

#[no_mangle]
pub unsafe extern "C" fn live_engine_get_telemetry(
    ptr: *mut RealtimeStemEngine,
    out_telemetry: *mut LiveEngineTelemetry,
) -> i32 {
    let (Some(eng), Some(dst)) = (ptr.as_ref(), out_telemetry.as_mut()) else {
        return 0;
    };
    *dst = eng.telemetry();
    1
}

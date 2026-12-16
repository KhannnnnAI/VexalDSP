//! PyO3 Native Python Extension (`vexaldsp_native`)
//! Exposes `vexaldsp-dsp-core` to Python with zero-copy NumPy input views and full GIL release (`py.allow_threads`).

use vexaldsp_dsp_core::{ebur128, fusion, inspector, mastering};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use std::path::Path;

/// Helper: fast deinterleave of stereo (N, 2) f64 into planar L, R Vec<f64>.
fn split_stereo_f64(arr: &PyReadonlyArray2<'_, f64>) -> PyResult<(Vec<f64>, Vec<f64>)> {
    let view = arr.as_array();
    let shape = view.shape();
    if shape.len() != 2 || shape[1] < 2 {
        return Err(PyRuntimeError::new_err("Expected 2D stereo array of shape (N, 2)"));
    }
    let n = shape[0];
    let cols = shape[1];
    if let Some(slice) = view.as_slice() {
        let mut l = vec![0.0_f64; n];
        let mut r = vec![0.0_f64; n];
        if cols == 2 {
            l.par_iter_mut()
                .zip(r.par_iter_mut())
                .zip(slice.par_chunks_exact(2))
                .for_each(|((dl, dr), pair)| {
                    *dl = pair[0];
                    *dr = pair[1];
                });
        } else {
            l.par_iter_mut()
                .zip(r.par_iter_mut())
                .zip(slice.par_chunks_exact(cols))
                .for_each(|((dl, dr), row)| {
                    *dl = row[0];
                    *dr = row[1];
                });
        }
        return Ok((l, r));
    }
    let mut l = Vec::with_capacity(n);
    let mut r = Vec::with_capacity(n);
    for i in 0..n {
        l.push(view[[i, 0]]);
        r.push(view[[i, 1]]);
    }
    Ok((l, r))
}

fn split_stereo_f32(arr: &PyReadonlyArray2<'_, f32>) -> PyResult<(Vec<f32>, Vec<f32>)> {
    let view = arr.as_array();
    let shape = view.shape();
    if shape.len() != 2 || shape[1] < 2 {
        return Err(PyRuntimeError::new_err("Expected 2D stereo float32 array of shape (N, 2)"));
    }
    let n = shape[0];
    let cols = shape[1];
    if let Some(slice) = view.as_slice() {
        let mut l = vec![0.0_f32; n];
        let mut r = vec![0.0_f32; n];
        if cols == 2 {
            l.par_iter_mut()
                .zip(r.par_iter_mut())
                .zip(slice.par_chunks_exact(2))
                .for_each(|((dl, dr), pair)| {
                    *dl = pair[0];
                    *dr = pair[1];
                });
        } else {
            l.par_iter_mut()
                .zip(r.par_iter_mut())
                .zip(slice.par_chunks_exact(cols))
                .for_each(|((dl, dr), row)| {
                    *dl = row[0];
                    *dr = row[1];
                });
        }
        return Ok((l, r));
    }
    let mut l = Vec::with_capacity(n);
    let mut r = Vec::with_capacity(n);
    for i in 0..n {
        l.push(view[[i, 0]]);
        r.push(view[[i, 1]]);
    }
    Ok((l, r))
}

fn join_stereo_f64<'py>(py: Python<'py>, l: Vec<f64>, r: Vec<f64>) -> Bound<'py, PyArray2<f64>> {
    let n = l.len().min(r.len());
    let flat = py.allow_threads(move || {
        let mut out = vec![0.0_f64; n * 2];
        out.par_chunks_exact_mut(2)
            .zip(l[..n].par_iter().zip(r[..n].par_iter()))
            .for_each(|(dst, (&lv, &rv))| {
                dst[0] = lv;
                dst[1] = rv;
            });
        out
    });
    PyArray1::from_vec_bound(py, flat)
        .reshape([n, 2])
        .expect("reshape (N,2)")
}

fn join_stereo_f32<'py>(py: Python<'py>, l: Vec<f32>, r: Vec<f32>) -> Bound<'py, PyArray2<f32>> {
    let n = l.len().min(r.len());
    let flat = py.allow_threads(move || {
        let mut out = vec![0.0_f32; n * 2];
        out.par_chunks_exact_mut(2)
            .zip(l[..n].par_iter().zip(r[..n].par_iter()))
            .for_each(|(dst, (&lv, &rv))| {
                dst[0] = lv;
                dst[1] = rv;
            });
        out
    });
    PyArray1::from_vec_bound(py, flat)
        .reshape([n, 2])
        .expect("reshape (N,2)")
}

#[pyfunction]
fn engine_info() -> String {
    vexaldsp_dsp_core::engine_capabilities()
}

// =========================================================================
// PHASE 1: EDM MASTERING & EBU R128 METERING
// =========================================================================

#[pyfunction]
fn measure_lufs_and_drop(
    py: Python<'_>,
    audio: PyReadonlyArray2<'_, f64>,
    sr: usize,
) -> PyResult<(f64, f64)> {
    let (l, r) = split_stereo_f64(&audio)?;
    Ok(py.allow_threads(move || ebur128::measure_lufs_and_drop_short_term(&l, &r, sr)))
}

#[pyfunction]
fn measure_true_peak_4x<'py>(
    py: Python<'py>,
    audio: PyReadonlyArray2<'_, f64>,
) -> PyResult<(Bound<'py, PyArray1<f64>>, f64)> {
    let (l, r) = split_stereo_f64(&audio)?;
    let (env, max_tp) = py.allow_threads(move || ebur128::measure_true_peak_4x_per_sample(&l, &r));
    Ok((env.into_pyarray_bound(py), max_tp))
}

#[pyfunction]
#[pyo3(signature = (high_audio, sr=48000, cutoff=21800.0, deharsh_db=-1.5, transient_boost=0.18, crossover_freq=10000.0, air_slope_db=-3.5))]
fn clean_high_artifacts<'py>(
    py: Python<'py>,
    high_audio: PyReadonlyArray2<'_, f64>,
    sr: usize,
    cutoff: f64,
    deharsh_db: f64,
    transient_boost: f64,
    crossover_freq: f64,
    air_slope_db: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (hl, hr) = split_stereo_f64(&high_audio)?;
    let (ol, or) = py.allow_threads(move || {
        mastering::clean_high_artifacts(
            &hl,
            &hr,
            sr,
            cutoff,
            deharsh_db,
            transient_boost,
            crossover_freq,
            air_slope_db,
        )
    });
    Ok(join_stereo_f64(py, ol, or))
}

#[pyfunction]
#[pyo3(signature = (original_audio, sr_audio, crossover_freq=10000.0, sr=48000, numtaps=1025, clean_artifacts=true, high_cutoff=21800.0, air_slope_db=-3.5, deharsh_db=-1.5, transient_boost=0.18))]
#[allow(clippy::too_many_arguments)]
fn linear_phase_crossover_merge<'py>(
    py: Python<'py>,
    original_audio: PyReadonlyArray2<'_, f64>,
    sr_audio: PyReadonlyArray2<'_, f64>,
    crossover_freq: f64,
    sr: usize,
    numtaps: usize,
    clean_artifacts: bool,
    high_cutoff: f64,
    air_slope_db: f64,
    deharsh_db: f64,
    transient_boost: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (ol, or) = split_stereo_f64(&original_audio)?;
    let (sl, sr_v) = split_stereo_f64(&sr_audio)?;
    let (out_l, out_r) = py.allow_threads(move || {
        mastering::linear_phase_crossover_merge(
            &ol,
            &or,
            &sl,
            &sr_v,
            crossover_freq,
            sr,
            numtaps,
            clean_artifacts,
            high_cutoff,
            air_slope_db,
            deharsh_db,
            transient_boost,
        )
    });
    Ok(join_stereo_f64(py, out_l, out_r))
}

#[pyfunction]
#[pyo3(signature = (audio, sr=48000, mid_hpf=30.0, side_hpf=110.0))]
fn enforce_club_sub_mono<'py>(
    py: Python<'py>,
    audio: PyReadonlyArray2<'_, f64>,
    sr: usize,
    mid_hpf: f64,
    side_hpf: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (l, r) = split_stereo_f64(&audio)?;
    let (out_l, out_r) = py.allow_threads(move || {
        mastering::enforce_club_sub_mono(&l, &r, sr, mid_hpf, side_hpf)
    });
    Ok(join_stereo_f64(py, out_l, out_r))
}

#[pyfunction]
#[pyo3(signature = (audio, target_lufs=-8.5, ceiling_dbtp=-1.00, sr=48000, max_boost_db=18.0, true_peak_mode="strict_true_peak", max_tp_ceiling_dbtp=2.50, mastering_standard=None, post_lpf_hz=None))]
#[allow(clippy::too_many_arguments)]
fn apply_club_limiting<'py>(
    py: Python<'py>,
    audio: PyReadonlyArray2<'_, f64>,
    target_lufs: f64,
    ceiling_dbtp: f64,
    sr: usize,
    max_boost_db: f64,
    true_peak_mode: &str,
    max_tp_ceiling_dbtp: f64,
    mastering_standard: Option<&str>,
    post_lpf_hz: Option<f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (l, r) = split_stereo_f64(&audio)?;
    let resolved_std = match mastering_standard {
        Some(s) if !s.trim().is_empty() => s.trim().to_ascii_lowercase(),
        _ => {
            if true_peak_mode == "anyma_club" {
                "anyma_club".to_string()
            } else if target_lufs <= -9.5 {
                "streaming".to_string()
            } else if target_lufs >= -6.0 {
                "stage".to_string()
            } else {
                "club".to_string()
            }
        }
    };
    let (out_l, out_r) = py.allow_threads(move || {
        mastering::apply_calibrated_mastering(
            &l,
            &r,
            target_lufs,
            ceiling_dbtp,
            sr,
            max_boost_db,
            &resolved_std,
            post_lpf_hz,
            max_tp_ceiling_dbtp,
        )
    });
    Ok(join_stereo_f64(py, out_l, out_r))
}

#[pyfunction]
#[pyo3(signature = (audio, sr=48000, hpf_hz=22.0, lpf_hz=None, side_hpf_hz=130.0, balance_lr=true))]
fn apply_pre_master_cleanup<'py>(
    py: Python<'py>,
    audio: PyReadonlyArray2<'_, f64>,
    sr: usize,
    hpf_hz: f64,
    lpf_hz: Option<f64>,
    side_hpf_hz: f64,
    balance_lr: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (l, r) = split_stereo_f64(&audio)?;
    let (ol, or) = py.allow_threads(move || {
        mastering::apply_pre_master_cleanup(&l, &r, sr, hpf_hz, lpf_hz, side_hpf_hz, balance_lr)
    });
    Ok(join_stereo_f64(py, ol, or))
}

#[pyfunction]
#[pyo3(signature = (audio, sr=48000, max_cut_db=2.2))]
fn apply_midrange_dynamic_deresonance<'py>(
    py: Python<'py>,
    audio: PyReadonlyArray2<'_, f64>,
    sr: usize,
    max_cut_db: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (l, r) = split_stereo_f64(&audio)?;
    let (ol, or) = py.allow_threads(move || {
        mastering::apply_midrange_dynamic_deresonance(&l, &r, sr, max_cut_db)
    });
    Ok(join_stereo_f64(py, ol, or))
}

#[pyfunction]
#[pyo3(signature = (audio, sr=48000, wet_mix=0.12))]
fn apply_analog_harmonic_exciter<'py>(
    py: Python<'py>,
    audio: PyReadonlyArray2<'_, f64>,
    sr: usize,
    wet_mix: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (l, r) = split_stereo_f64(&audio)?;
    let (ol, or) = py.allow_threads(move || {
        mastering::apply_analog_harmonic_exciter(&l, &r, sr, wet_mix)
    });
    Ok(join_stereo_f64(py, ol, or))
}

#[pyfunction]
#[pyo3(signature = (audio, sr=48000, attack_boost_db=1.5))]
fn apply_low_mid_transient_shaper<'py>(
    py: Python<'py>,
    audio: PyReadonlyArray2<'_, f64>,
    sr: usize,
    attack_boost_db: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (l, r) = split_stereo_f64(&audio)?;
    let (ol, or) = py.allow_threads(move || {
        mastering::apply_low_mid_transient_shaper(&l, &r, sr, attack_boost_db)
    });
    Ok(join_stereo_f64(py, ol, or))
}

#[pyfunction]
#[pyo3(signature = (audio, sr=48000, rms_threshold_db=-65.0, peak_threshold_db=-58.0, keep_tail_sec=1.5, min_excess_silence_sec=2.0, fade_out_ms=50.0, beat_sec=None))]
#[allow(clippy::too_many_arguments)]
fn trim_trailing_silence<'py>(
    py: Python<'py>,
    audio: PyReadonlyArray2<'_, f64>,
    sr: usize,
    rms_threshold_db: f64,
    peak_threshold_db: f64,
    keep_tail_sec: f64,
    min_excess_silence_sec: f64,
    fade_out_ms: f64,
    beat_sec: Option<f64>,
) -> PyResult<(Bound<'py, PyArray2<f64>>, f64)> {
    let (l, r) = split_stereo_f64(&audio)?;
    let (ol, or, trimmed_sec) = py.allow_threads(move || {
        mastering::trim_trailing_silence(
            &l,
            &r,
            sr,
            rms_threshold_db,
            peak_threshold_db,
            keep_tail_sec,
            min_excess_silence_sec,
            fade_out_ms,
            beat_sec,
        )
    });
    Ok((join_stereo_f64(py, ol, or), trimmed_sec))
}

#[pyfunction]
#[pyo3(signature = (audio, sr=48000, rms_threshold_db=-65.0, peak_threshold_db=-58.0, keep_tail_sec=1.5, min_excess_silence_sec=2.0, beat_sec=None))]
#[allow(clippy::too_many_arguments)]
fn find_trailing_silence_trim_len(
    py: Python<'_>,
    audio: PyReadonlyArray2<'_, f64>,
    sr: usize,
    rms_threshold_db: f64,
    peak_threshold_db: f64,
    keep_tail_sec: f64,
    min_excess_silence_sec: f64,
    beat_sec: Option<f64>,
) -> PyResult<(usize, f64, f64)> {
    let (l, r) = split_stereo_f64(&audio)?;
    Ok(py.allow_threads(move || {
        mastering::find_trailing_silence_trim_len(
            &l,
            &r,
            sr,
            rms_threshold_db,
            peak_threshold_db,
            keep_tail_sec,
            min_excess_silence_sec,
            beat_sec,
        )
    }))
}

#[pyfunction]
#[pyo3(signature = (audio, sr=48000, mid_hpf=30.0, side_hpf=120.0, min_sub_corr=0.90, max_mono_loss_db=0.35, min_full_corr=0.55))]
#[allow(clippy::too_many_arguments)]
fn apply_adaptive_phase_guard<'py>(
    py: Python<'py>,
    audio: PyReadonlyArray2<'_, f64>,
    sr: usize,
    mid_hpf: f64,
    side_hpf: f64,
    min_sub_corr: f64,
    max_mono_loss_db: f64,
    min_full_corr: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (l, r) = split_stereo_f64(&audio)?;
    let (out_l, out_r) = py.allow_threads(move || {
        mastering::apply_adaptive_phase_guard(
            &l,
            &r,
            sr,
            mid_hpf,
            side_hpf,
            min_sub_corr,
            max_mono_loss_db,
            min_full_corr,
        )
    });
    Ok(join_stereo_f64(py, out_l, out_r))
}

#[pyfunction]
#[pyo3(signature = (audio, sr=48000, max_ratio_db=-7.8, orig_ratio_db=None, max_delta_db=2.8))]
fn apply_ai_hf_ratio_guard<'py>(
    py: Python<'py>,
    audio: PyReadonlyArray2<'_, f64>,
    sr: usize,
    max_ratio_db: f64,
    orig_ratio_db: Option<f64>,
    max_delta_db: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (l, r) = split_stereo_f64(&audio)?;
    let (out_l, out_r) = py.allow_threads(move || {
        mastering::apply_ai_hf_ratio_guard(&l, &r, sr, max_ratio_db, orig_ratio_db, max_delta_db)
    });
    Ok(join_stereo_f64(py, out_l, out_r))
}

#[pyfunction]
#[pyo3(signature = (audio, sr=48000))]
fn measure_ai_hf_ratio_db(
    py: Python<'_>,
    audio: PyReadonlyArray2<'_, f64>,
    sr: usize,
) -> PyResult<(f64, f64, f64)> {
    let (l, r) = split_stereo_f64(&audio)?;
    Ok(py.allow_threads(move || mastering::measure_ai_hf_ratio_db(&l, &r, sr)))
}

#[pyfunction]
#[pyo3(signature = (channel, peak_thresh=20000))]
fn fast_break_flat_runs<'py>(
    py: Python<'py>,
    channel: PyReadonlyArray1<'_, i32>,
    peak_thresh: i32,
) -> PyResult<Bound<'py, PyArray1<i32>>> {
    let mut data = channel.as_slice()?.to_vec();
    py.allow_threads(|| mastering::fast_break_flat_runs(&mut data, peak_thresh));
    Ok(data.into_pyarray_bound(py))
}

fn qc_metrics_to_pydict<'py>(py: Python<'py>, qc: &mastering::QcMetrics) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new_bound(py);
    d.set_item("peak_amplitude_db", qc.peak_amplitude_db)?;
    d.set_item("clipped_samples_l", qc.clipped_samples_l)?;
    d.set_item("clipped_samples_r", qc.clipped_samples_r)?;
    d.set_item("true_peak_dbtp", qc.true_peak_dbtp)?;
    d.set_item("max_rms_db", qc.max_rms_db)?;
    d.set_item("min_rms_db", qc.min_rms_db)?;
    d.set_item("crest_factor_db", qc.crest_factor_db)?;
    d.set_item("integrated_lufs", qc.integrated_lufs)?;
    d.set_item("drop_short_term_lufs", qc.drop_short_term_lufs)?;
    d.set_item("sub_phase_correlation", qc.sub_phase_correlation)?;
    d.set_item("mono_sub_loss_db", qc.mono_sub_loss_db)?;
    d.set_item("side_sub_dbfs", qc.side_sub_dbfs)?;
    d.set_item("ultrasonic_22k_dbfs", qc.ultrasonic_22k_dbfs)?;
    d.set_item("low_end_phase_lock", qc.low_end_phase_lock)?;
    d.set_item("output_ceiling_khz", qc.output_ceiling_khz)?;
    d.set_item("orig_ceiling_khz", qc.orig_ceiling_khz)?;
    d.set_item("band_10_16_dbfs", qc.band_10_16_dbfs)?;
    d.set_item("band_16_21_dbfs", qc.band_16_21_dbfs)?;
    d.set_item("orig_16_21_dbfs", qc.orig_16_21_dbfs)?;
    d.set_item("high_air_gain_db", qc.high_air_gain_db)?;
    d.set_item("high_10_16_lr_corr", qc.high_10_16_lr_corr)?;
    d.set_item("high_16_21_lr_corr", qc.high_16_21_lr_corr)?;
    d.set_item("dc_offset_l_pct", qc.dc_offset_l_pct)?;
    d.set_item("dc_offset_r_pct", qc.dc_offset_r_pct)?;
    d.set_item("avg_rms_l_db", qc.avg_rms_l_db)?;
    d.set_item("avg_rms_r_db", qc.avg_rms_r_db)?;
    d.set_item("lr_rms_diff_db", qc.lr_rms_diff_db)?;
    d.set_item("dr_used_l_db", qc.dr_used_l_db)?;
    d.set_item("dr_used_r_db", qc.dr_used_r_db)?;
    d.set_item("lr_dr_diff_db", qc.lr_dr_diff_db)?;
    d.set_item("qc_passed", qc.qc_passed)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (audio, sr=48000, orig_audio=None))]
fn measure_qc_metrics<'py>(
    py: Python<'py>,
    audio: PyReadonlyArray2<'_, f64>,
    sr: usize,
    orig_audio: Option<PyReadonlyArray2<'_, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let (l, r) = split_stereo_f64(&audio)?;
    let orig_opt = match orig_audio {
        Some(oa) => Some(split_stereo_f64(&oa)?),
        None => None,
    };
    let qc = py.allow_threads(move || {
        let orig_ref = orig_opt.as_ref().map(|(ol, or)| (ol.as_slice(), or.as_slice()));
        mastering::measure_qc_metrics(&l, &r, sr, orig_ref)
    });
    qc_metrics_to_pydict(py, &qc)
}

#[pyfunction]
#[pyo3(signature = (
    orig_audio,
    sr_audio,
    sr=48000,
    export_sr=48000,
    pcm16_quantize=false,
    crossover_freq=10000.0,
    high_lpf_cutoff=19500.0,
    air_slope_db=-5.0,
    deharsh_db=-1.6,
    transient_boost=0.18,
    mid_hpf=22.0,
    side_hpf=130.0,
    target_lufs=-8.5,
    ceiling_dbtp=-1.00,
    enable_limiting=true,
    mastering_standard="club",
    trim_silence=true,
    beat_sec=None,
    max_boost_db=18.0
))]
#[allow(clippy::too_many_arguments)]
fn run_mastering_chain_native<'py>(
    py: Python<'py>,
    orig_audio: PyReadonlyArray2<'_, f64>,
    sr_audio: PyReadonlyArray2<'_, f64>,
    sr: usize,
    export_sr: usize,
    pcm16_quantize: bool,
    crossover_freq: f64,
    high_lpf_cutoff: f64,
    air_slope_db: f64,
    deharsh_db: f64,
    transient_boost: f64,
    mid_hpf: f64,
    side_hpf: f64,
    target_lufs: f64,
    ceiling_dbtp: f64,
    enable_limiting: bool,
    mastering_standard: &str,
    trim_silence: bool,
    beat_sec: Option<f64>,
    max_boost_db: f64,
) -> PyResult<(Bound<'py, PyArray2<f64>>, f64, f64, Bound<'py, PyDict>)> {
    let (ol, or) = split_stereo_f64(&orig_audio)?;
    let (sl, sr_v) = split_stereo_f64(&sr_audio)?;
    let cfg = mastering::MasteringChainConfig {
        sr,
        export_sr,
        pcm16_quantize,
        crossover_freq,
        high_lpf_cutoff,
        air_slope_db,
        deharsh_db,
        transient_boost,
        mid_hpf,
        side_hpf,
        target_lufs,
        ceiling_dbtp,
        enable_limiting,
        mastering_standard: mastering_standard.to_string(),
        trim_silence,
        beat_sec,
        max_boost_db,
    };
    let res = py
        .allow_threads(move || mastering::run_mastering_chain(&ol, &or, &sl, &sr_v, &cfg))
        .map_err(PyRuntimeError::new_err)?;
    let qc_dict = qc_metrics_to_pydict(py, &res.qc)?;
    let out_arr = join_stereo_f64(py, res.left, res.right);
    Ok((out_arr, res.trimmed_sec, res.orig_dur_sec, qc_dict))
}

#[pyfunction]
#[pyo3(signature = (
    input_audio,
    orig_audio=None,
    sr=48000,
    export_sr=48000,
    pcm16_quantize=false,
    target_standard="club",
    high_lpf_cutoff=19500.0,
    trim_silence=true
))]
#[allow(clippy::too_many_arguments)]
fn run_autofix_chain_native<'py>(
    py: Python<'py>,
    input_audio: PyReadonlyArray2<'_, f64>,
    orig_audio: Option<PyReadonlyArray2<'_, f64>>,
    sr: usize,
    export_sr: usize,
    pcm16_quantize: bool,
    target_standard: &str,
    high_lpf_cutoff: f64,
    trim_silence: bool,
) -> PyResult<(Bound<'py, PyArray2<f64>>, f64, f64, Bound<'py, PyDict>)> {
    let (il, ir) = split_stereo_f64(&input_audio)?;
    let orig_opt = match orig_audio {
        Some(oa) => Some(split_stereo_f64(&oa)?),
        None => None,
    };
    let std_str = target_standard.to_string();
    let res = py
        .allow_threads(move || {
            let orig_ref = orig_opt.as_ref().map(|(ol, or)| (ol.as_slice(), or.as_slice()));
            mastering::run_autofix_chain(
                &il,
                &ir,
                orig_ref,
                sr,
                export_sr,
                pcm16_quantize,
                &std_str,
                high_lpf_cutoff,
                trim_silence,
            )
        })
        .map_err(PyRuntimeError::new_err)?;
    let qc_dict = qc_metrics_to_pydict(py, &res.qc)?;
    let out_arr = join_stereo_f64(py, res.left, res.right);
    Ok((out_arr, res.trimmed_sec, res.orig_dur_sec, qc_dict))
}

// =========================================================================
// PHASE 2: HYBRID VISUAL-AUDIO FUSION & INSPECTOR
// =========================================================================

#[pyfunction]
#[pyo3(signature = (hq_stereo, vis_stereo, sr=48000))]
fn find_coarse_offset_samples(
    py: Python<'_>,
    hq_stereo: PyReadonlyArray2<'_, f32>,
    vis_stereo: PyReadonlyArray2<'_, f32>,
    sr: usize,
) -> PyResult<(i64, f64)> {
    let (hl, hr) = split_stereo_f32(&hq_stereo)?;
    let (vl, vr) = split_stereo_f32(&vis_stereo)?;
    Ok(py.allow_threads(move || fusion::find_coarse_offset_samples(&hl, &hr, &vl, &vr, sr)))
}

#[pyfunction]
#[pyo3(signature = (hq_aligned, vis_aligned, has_hq, has_vis, sr=48000))]
fn sub_sample_phase_lock<'py>(
    py: Python<'py>,
    hq_aligned: PyReadonlyArray2<'_, f32>,
    vis_aligned: PyReadonlyArray2<'_, f32>,
    has_hq: PyReadonlyArray1<'_, bool>,
    has_vis: PyReadonlyArray1<'_, bool>,
    sr: usize,
) -> PyResult<(Bound<'py, PyArray2<f32>>, f64)> {
    let (hl, hr) = split_stereo_f32(&hq_aligned)?;
    let (vl, vr) = split_stereo_f32(&vis_aligned)?;
    let h_hq = has_hq.as_slice()?.to_vec();
    let h_vis = has_vis.as_slice()?.to_vec();
    let (ll, lr, corr) = py.allow_threads(move || {
        fusion::sub_sample_phase_lock(&hl, &hr, &vl, &vr, &h_hq, &h_vis, sr)
    });
    Ok((join_stereo_f32(py, ll, lr), corr))
}

#[pyfunction]
#[pyo3(signature = (hq_aligned, vis_aligned, shared_mask, sr=48000, sfx_sensitivity=0.65, sub_policy="smart_breakdown", vis_ceiling_hz=16000.0))]
#[allow(clippy::too_many_arguments)]
fn extract_visual_sfx_residual<'py>(
    py: Python<'py>,
    hq_aligned: PyReadonlyArray2<'_, f32>,
    vis_aligned: PyReadonlyArray2<'_, f32>,
    shared_mask: PyReadonlyArray1<'_, bool>,
    sr: usize,
    sfx_sensitivity: f64,
    sub_policy: &str,
    vis_ceiling_hz: f64,
) -> PyResult<(Bound<'py, PyArray2<f32>>, Vec<(usize, usize)>)> {
    let (hl, hr) = split_stereo_f32(&hq_aligned)?;
    let (vl, vr) = split_stereo_f32(&vis_aligned)?;
    let sm = shared_mask.as_slice()?.to_vec();
    let pol = sub_policy.to_string();
    let (ol, or, clusters) = py.allow_threads(move || {
        fusion::extract_visual_sfx_residual(&hl, &hr, &vl, &vr, &sm, sr, sfx_sensitivity, &pol, vis_ceiling_hz)
    });
    Ok((join_stereo_f32(py, ol, or), clusters))
}

#[pyfunction]
#[pyo3(signature = (hq_base, sfx_layer, unmask_depth=0.18, sr=48000))]
fn apply_dynamic_spectral_unmasking<'py>(
    py: Python<'py>,
    hq_base: PyReadonlyArray2<'_, f32>,
    sfx_layer: PyReadonlyArray2<'_, f32>,
    unmask_depth: f64,
    sr: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let (hl, hr) = split_stereo_f32(&hq_base)?;
    let (sl, sr_v) = split_stereo_f32(&sfx_layer)?;
    let (ol, or) = py.allow_threads(move || {
        fusion::apply_dynamic_spectral_unmasking(&hl, &hr, &sl, &sr_v, unmask_depth, sr)
    });
    Ok(join_stereo_f32(py, ol, or))
}

#[pyfunction]
fn detect_spectral_ceiling_file(py: Python<'_>, path: &str) -> PyResult<(f64, usize, usize, usize, f64)> {
    let p = path.to_string();
    py.allow_threads(move || inspector::detect_spectral_ceiling_from_file(Path::new(&p)))
        .map_err(PyRuntimeError::new_err)
}

#[pyfunction]
fn decode_audio_stereo<'py>(
    py: Python<'py>,
    path: &str,
) -> PyResult<(Bound<'py, PyArray2<f32>>, usize, usize, usize, f64)> {
    let p = path.to_string();
    let dec = py
        .allow_threads(move || inspector::decode_audio_file(Path::new(&p)))
        .map_err(PyRuntimeError::new_err)?;
    let sr = dec.sample_rate;
    let ch = dec.original_channels;
    let bps = dec.bits_per_sample;
    let dur = dec.duration_sec;
    Ok((join_stereo_f32(py, dec.left, dec.right), sr, ch, bps, dur))
}

#[pyfunction]
fn resample_stereo_f64<'py>(
    py: Python<'py>,
    audio: PyReadonlyArray2<'_, f64>,
    src_sr: usize,
    dst_sr: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (l, r) = split_stereo_f64(&audio)?;
    let (ol, or) = py
        .allow_threads(move || inspector::resample_stereo_f64(&l, &r, src_sr, dst_sr))
        .map_err(PyRuntimeError::new_err)?;
    Ok(join_stereo_f64(py, ol, or))
}

#[pyfunction]
fn measure_spectral_ceiling_mono(
    py: Python<'_>,
    mono: PyReadonlyArray1<'_, f64>,
    sr: usize,
    max_sec: usize,
) -> PyResult<f64> {
    let data = mono.as_slice()?.to_vec();
    Ok(py.allow_threads(move || mastering::measure_spectral_ceiling_hz(&data, sr, max_sec)))
}

#[pymodule]
fn vexaldsp_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(engine_info, m)?)?;
    m.add_function(wrap_pyfunction!(measure_lufs_and_drop, m)?)?;
    m.add_function(wrap_pyfunction!(measure_true_peak_4x, m)?)?;
    m.add_function(wrap_pyfunction!(clean_high_artifacts, m)?)?;
    m.add_function(wrap_pyfunction!(linear_phase_crossover_merge, m)?)?;
    m.add_function(wrap_pyfunction!(enforce_club_sub_mono, m)?)?;
    m.add_function(wrap_pyfunction!(apply_adaptive_phase_guard, m)?)?;
    m.add_function(wrap_pyfunction!(apply_ai_hf_ratio_guard, m)?)?;
    m.add_function(wrap_pyfunction!(measure_ai_hf_ratio_db, m)?)?;
    m.add_function(wrap_pyfunction!(apply_club_limiting, m)?)?;
    m.add_function(wrap_pyfunction!(apply_pre_master_cleanup, m)?)?;
    m.add_function(wrap_pyfunction!(apply_midrange_dynamic_deresonance, m)?)?;
    m.add_function(wrap_pyfunction!(apply_analog_harmonic_exciter, m)?)?;
    m.add_function(wrap_pyfunction!(apply_low_mid_transient_shaper, m)?)?;
    m.add_function(wrap_pyfunction!(trim_trailing_silence, m)?)?;
    m.add_function(wrap_pyfunction!(find_trailing_silence_trim_len, m)?)?;
    m.add_function(wrap_pyfunction!(fast_break_flat_runs, m)?)?;
    m.add_function(wrap_pyfunction!(measure_qc_metrics, m)?)?;
    m.add_function(wrap_pyfunction!(run_mastering_chain_native, m)?)?;
    m.add_function(wrap_pyfunction!(run_autofix_chain_native, m)?)?;
    m.add_function(wrap_pyfunction!(find_coarse_offset_samples, m)?)?;
    m.add_function(wrap_pyfunction!(sub_sample_phase_lock, m)?)?;
    m.add_function(wrap_pyfunction!(extract_visual_sfx_residual, m)?)?;
    m.add_function(wrap_pyfunction!(apply_dynamic_spectral_unmasking, m)?)?;
    m.add_function(wrap_pyfunction!(detect_spectral_ceiling_file, m)?)?;
    m.add_function(wrap_pyfunction!(decode_audio_stereo, m)?)?;
    m.add_function(wrap_pyfunction!(resample_stereo_f64, m)?)?;
    m.add_function(wrap_pyfunction!(measure_spectral_ceiling_mono, m)?)?;
    Ok(())
}

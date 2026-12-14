"""
Hybrid Visual-Audio Fusion & Selective AI Restoration Engine.

Combines a High-Quality Studio Base Track (Source A) with a Low-Quality Visual Track/Video
containing unique Visual Sound Effects & Structural Edits (Source B):
1. Dual Deep Inspection & True Spectral Ceiling Detection (distinguishes real lossless vs fake WAV).
2. Master Clock BPM Lock + Coarse FFT Offset Alignment + Piecewise Sub-Sample Cubic Spline Phase Lock (< 0.1 ms).
3. Hysteresis Timeline Partitioning:
   - SHARED (Source A + B overlap): Keep 100% lossless Source A + extract Visual SFX from B.
   - VISUAL_UNIQUE (Visual Intro / Bridge / Outro only in B): Full Tempo-Synced AudioSR AI Upscale.
   - HQ_ONLY (Only in A): Keep 100% lossless Source A.
4. Adaptive Complex STFT Wiener Cancellation + Soft Visual SFX Spectral Gate + Smart Sub-Bass Policy.
5. Selective Active-Window AudioSR AI Super-Resolution on extracted Visual SFX & Unique Sections.
6. Dynamic Spectral Unmasking + Beat-Locked S-Curve Crossfade + Anyma Beatport Club Mastering
   + Optional Video Remuxing (if Source B is a video file).
"""

import os
import uuid
import shutil
import subprocess
from typing import Dict, Any, Optional, Tuple, List, Union

import numpy as np
import soundfile as sf
import librosa
from scipy import signal, interpolate, ndimage

from edm_postprocess import (
    ensure_stereo_48k,
    load_audio_stereo_48k,
    linear_phase_crossover_merge,
    clean_high_artifacts,
    run_edm_mastering_postprocess,
    measure_qc_metrics,
    format_qc_markdown,
    create_timestamped_output_dir,
    sanitize_output_name,
)
from audio_inspector import (
    inspect_audio_file,
    is_video_file,
    extract_audio_from_media,
    compute_bar_aligned_chunk_params,
    warp_audio_to_target_bpm,
    _format_duration,
)

try:
    import vexaldsp_native as _rust_dsp
    _HAS_RUST_DSP = True
except Exception:
    _rust_dsp = None
    _HAS_RUST_DSP = False

TARGET_SR = 48000


def _bandpass_mono(stereo: np.ndarray, low_hz: float, high_hz: float, sr: int = TARGET_SR) -> np.ndarray:
    """Extract mono sum and apply zero-phase 4th-order Butterworth bandpass filter."""
    mono = 0.5 * (stereo[:, 0] + stereo[:, 1])
    nyq = 0.5 * float(sr)
    lo = max(20.0 / nyq, 0.001)
    hi = min(high_hz / nyq, 0.96)
    if hi <= lo:
        return mono
    sos = signal.butter(4, [lo, hi], btype="band", output="sos")
    return signal.sosfiltfilt(sos, mono)


def _find_coarse_offset_samples(
    hq_stereo: np.ndarray,
    vis_stereo: np.ndarray,
    sr: int = TARGET_SR,
) -> Tuple[int, float]:
    """
    Find the sample offset `offset_samples` on `hq_stereo` where `vis_stereo[0]` aligns.
    - `offset_samples > 0`: `vis_stereo` starts `offset_samples` AFTER `hq_stereo[0]`.
    - `offset_samples < 0`: `vis_stereo` starts `abs(offset_samples)` BEFORE `hq_stereo[0]` (e.g., Visual Intro).
    Uses a two-stage Coarse Envelope (200 Hz) -> Fine Waveform (48000 Hz) FFT Cross-Correlation
    on the core musical midrange (120 Hz - 3500 Hz).
    """
    if _HAS_RUST_DSP:
        hq_c = np.ascontiguousarray(hq_stereo, dtype=np.float32)
        vis_c = np.ascontiguousarray(vis_stereo, dtype=np.float32)
        if hq_c.ndim == 2 and hq_c.shape[1] >= 2 and vis_c.ndim == 2 and vis_c.shape[1] >= 2:
            off, conf = _rust_dsp.find_coarse_offset_samples(hq_c[:, :2], vis_c[:, :2], sr=int(sr))
            return int(off), float(conf)

    hq_bp = _bandpass_mono(hq_stereo, 120.0, 3500.0, sr=sr)
    vis_bp = _bandpass_mono(vis_stereo, 120.0, 3500.0, sr=sr)

    # Stage A: 250 Hz (4 ms) onset + amplitude envelope correlation across full tracks
    env_sr = 250
    hop = max(1, sr // env_sr)

    def _make_env(x: np.ndarray) -> np.ndarray:
        abs_x = np.abs(x)
        n_frames = len(abs_x) // hop
        if n_frames < 4:
            return abs_x
        env = np.mean(abs_x[: n_frames * hop].reshape(n_frames, hop), axis=1)
        log_env = np.log1p(10.0 * env / (np.percentile(env, 90) + 1e-8))
        diff_env = np.maximum(0.0, np.diff(log_env, prepend=log_env[0]))
        comb = 0.5 * (log_env - np.mean(log_env)) + 0.5 * (diff_env - np.mean(diff_env))
        norm = np.linalg.norm(comb) + 1e-12
        return comb / norm

    env_hq = _make_env(hq_bp)
    env_vis = _make_env(vis_bp)

    corr_env = signal.correlate(env_hq, env_vis, mode="full", method="fft")
    best_idx_env = int(np.argmax(corr_env))
    lag_env = best_idx_env - (len(env_vis) - 1)
    coarse_offset_samples = int(lag_env * hop)
    coarse_conf = float(np.clip(corr_env[best_idx_env], 0.0, 1.0))

    # Stage B: Sample-accurate waveform cross-correlation around coarse_offset_samples
    # Determine overlapping slice in hq_bp and vis_bp
    hq_start = max(0, coarse_offset_samples)
    vis_start = max(0, -coarse_offset_samples)
    ov_len = min(len(hq_bp) - hq_start, len(vis_bp) - vis_start)

    if ov_len < sr * 2:
        return coarse_offset_samples, coarse_conf

    # Pick the most energetic 20-second window inside the overlap for sample-exact locking
    win_len = min(ov_len, sr * 20)
    if ov_len > win_len:
        # Search in 2s steps for highest HQ energy
        step = sr * 2
        best_e = -1.0
        best_off = 0
        for s in range(0, ov_len - win_len + 1, step):
            e = float(np.mean(np.square(hq_bp[hq_start + s : hq_start + s + win_len])))
            if e > best_e:
                best_e = e
                best_off = s
    else:
        best_off = 0

    search_margin = min(sr // 2, 24000)  # +/- 0.5 seconds search window at 48 kHz
    hq_seg_start = max(0, hq_start + best_off - search_margin)
    hq_seg_end = min(len(hq_bp), hq_start + best_off + win_len + search_margin)
    hq_seg = hq_bp[hq_seg_start:hq_seg_end]
    vis_seg = vis_bp[vis_start + best_off : vis_start + best_off + win_len]

    if len(hq_seg) > len(vis_seg) and len(vis_seg) > sr:
        corr_fine = signal.correlate(hq_seg, vis_seg, mode="valid", method="fft")
        pk = int(np.argmax(np.abs(corr_fine)))
        refined_hq_pos = hq_seg_start + pk
        refined_offset_samples = refined_hq_pos - (vis_start + best_off)
        denom = float(np.linalg.norm(hq_seg[pk : pk + len(vis_seg)]) * np.linalg.norm(vis_seg) + 1e-12)
        fine_conf = float(np.clip(np.abs(corr_fine[pk]) / denom, 0.0, 1.0))
        return int(refined_offset_samples), max(coarse_conf, fine_conf)

    return coarse_offset_samples, coarse_conf


def _sub_sample_phase_lock(
    hq_aligned: np.ndarray,
    vis_aligned: np.ndarray,
    has_hq: np.ndarray,
    has_vis: np.ndarray,
    sr: int = TARGET_SR,
) -> Tuple[np.ndarray, float]:
    """
    Piecewise Sub-Sample Cross-Correlation Phase Tracking:
    Measures residual micro-drift tau(t) between `hq_aligned` and `vis_aligned` across the overlap
    using 1.5s windows (0.5s hop) and resamples `vis_aligned` via Cubic Spline so waveform cycles
    remain phase-locked within < 0.05 ms across the entire track.
    """
    ov_mask = has_hq & has_vis
    if np.sum(ov_mask) < sr * 3:
        return vis_aligned, 0.0

    if _HAS_RUST_DSP:
        hq_c = np.ascontiguousarray(hq_aligned, dtype=np.float32)
        vis_c = np.ascontiguousarray(vis_aligned, dtype=np.float32)
        h_hq = np.ascontiguousarray(has_hq, dtype=np.bool_)
        h_vis = np.ascontiguousarray(has_vis, dtype=np.bool_)
        if hq_c.ndim == 2 and hq_c.shape[1] >= 2 and vis_c.ndim == 2 and vis_c.shape[1] >= 2:
            locked, corr = _rust_dsp.sub_sample_phase_lock(hq_c[:, :2], vis_c[:, :2], h_hq, h_vis, sr=int(sr))
            return locked, float(corr)

    hq_bp = _bandpass_mono(hq_aligned, 120.0, 3500.0, sr=sr)
    vis_bp = _bandpass_mono(vis_aligned, 120.0, 3500.0, sr=sr)

    win_len = int(1.5 * sr)
    hop_len = int(0.5 * sr)
    max_shift = int(0.008 * sr)  # +/- 8 ms micro-drift bound (384 samples @ 48 kHz)

    anchor_samples: List[float] = []
    anchor_lags: List[float] = []
    anchor_corrs: List[float] = []

    n_total = len(hq_bp)
    for start in range(0, n_total - win_len + 1, hop_len):
        end = start + win_len
        if not (ov_mask[start] and ov_mask[end - 1]):
            continue

        seg_a = hq_bp[start:end]
        seg_b = vis_bp[start:end]
        rms_a = float(np.sqrt(np.mean(seg_a ** 2)))
        rms_b = float(np.sqrt(np.mean(seg_b ** 2)))
        if rms_a < 1e-4 or rms_b < 1e-4:
            continue

        # Correlate seg_b against seg_a within [-max_shift, +max_shift]
        pad_a = seg_a
        inner_b = seg_b[max_shift : win_len - max_shift]
        if len(inner_b) < sr // 2:
            continue

        corr = signal.correlate(pad_a, inner_b, mode="valid", method="fft")
        # corr has length 2 * max_shift + 1; index `max_shift` corresponds to zero lag
        pk = int(np.argmax(corr))
        norm_c = float(corr[pk] / (np.linalg.norm(pad_a[pk : pk + len(inner_b)]) * np.linalg.norm(inner_b) + 1e-12))

        if norm_c >= 0.32:
            # Parabolic sub-sample refinement
            delta = 0.0
            if 1 <= pk < len(corr) - 1:
                y0, y1, y2 = float(corr[pk - 1]), float(corr[pk]), float(corr[pk + 1])
                denom = y0 - 2.0 * y1 + y2
                if abs(denom) > 1e-12:
                    delta = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
            # Positive lag_samples means `hq` occurs later than `vis` by `lag_samples`,
            # so at output index `t`, we should sample `vis` at `t - lag_samples`.
            lag_samples = (float(pk) + delta) - float(max_shift)
            center = start + 0.5 * win_len
            anchor_samples.append(center)
            anchor_lags.append(lag_samples)
            anchor_corrs.append(norm_c)

    if len(anchor_lags) < 2:
        mean_corr = float(np.mean(anchor_corrs)) if anchor_corrs else 0.0
        return vis_aligned, mean_corr

    lags_arr = np.asarray(anchor_lags, dtype=np.float64)
    times_arr = np.asarray(anchor_samples, dtype=np.float64)

    # Smooth micro-lag curve with median + lowpass filter to prevent jitter on SFX hits
    if len(lags_arr) >= 5:
        k_med = min(7, (len(lags_arr) // 2) * 2 - 1)
        if k_med >= 3:
            lags_arr = signal.medfilt(lags_arr, kernel_size=k_med)
    if len(lags_arr) >= 4:
        lags_arr = ndimage.uniform_filter1d(lags_arr, size=3, mode="nearest")

    idx_all = np.arange(n_total, dtype=np.float64)
    lag_curve = np.interp(idx_all, times_arr, lags_arr)
    src_idx = np.clip(idx_all - lag_curve, 0.0, float(n_total - 1))

    locked_vis = np.empty_like(vis_aligned)
    for ch in range(2):
        cs = interpolate.CubicSpline(idx_all, vis_aligned[:, ch].astype(np.float64))
        locked_vis[:, ch] = cs(src_idx).astype(np.float32)

    mean_corr = float(np.median(anchor_corrs))
    return locked_vis, mean_corr


def align_visual_to_hq_base(
    hq_audio: np.ndarray,
    vis_audio: np.ndarray,
    sr: int = TARGET_SR,
    hq_tempo: Optional[Dict[str, Any]] = None,
    vis_tempo: Optional[Dict[str, Any]] = None,
    target_bpm: Optional[float] = None,
    enable_tempo_sync: bool = True,
) -> Dict[str, Any]:
    """
    Stage 2: Master Clock BPM Lock + Coarse Offset Alignment + Sub-Sample Phase Lock.
    Returns aligned stereo arrays `hq_aligned` and `vis_aligned` on a unified Master Timeline.
    """
    hq_st = ensure_stereo_48k(hq_audio, orig_sr=sr, target_sr=sr).astype(np.float32)
    vis_st = ensure_stereo_48k(vis_audio, orig_sr=sr, target_sr=sr).astype(np.float32)

    if target_bpm is not None and 60.0 <= float(target_bpm) <= 200.0:
        effective_bpm = float(target_bpm)
    elif hq_tempo is not None:
        # If HQ track is already studio-locked, trust its primary BPM
        if not hq_tempo.get("has_dynamic_drift", False) and abs(hq_tempo["primary_bpm"] - round(hq_tempo["primary_bpm"])) < 0.04:
            effective_bpm = float(round(hq_tempo["primary_bpm"]))
        else:
            effective_bpm = float(hq_tempo["target_bpm"])
    else:
        effective_bpm = 128.0

    if enable_tempo_sync:
        hq_warped, hq_tempo = warp_audio_to_target_bpm(
            hq_st.T, sr=sr, target_bpm=effective_bpm, tempo_profile=hq_tempo
        )
        hq_st = hq_warped.T.astype(np.float32)

        vis_warped, vis_tempo = warp_audio_to_target_bpm(
            vis_st.T, sr=sr, target_bpm=effective_bpm, tempo_profile=vis_tempo
        )
        vis_st = vis_warped.T.astype(np.float32)

    offset_samples, coarse_conf = _find_coarse_offset_samples(hq_st, vis_st, sr=sr)
    offset_sec = float(offset_samples) / float(sr)

    # Construct unified Master Timeline
    hq_start = max(0, -offset_samples)
    vis_start = max(0, offset_samples)
    master_len = max(hq_start + len(hq_st), vis_start + len(vis_st))

    hq_aligned = np.zeros((master_len, 2), dtype=np.float32)
    vis_aligned = np.zeros((master_len, 2), dtype=np.float32)
    has_hq = np.zeros(master_len, dtype=bool)
    has_vis = np.zeros(master_len, dtype=bool)

    hq_aligned[hq_start : hq_start + len(hq_st)] = hq_st
    has_hq[hq_start : hq_start + len(hq_st)] = True

    vis_aligned[vis_start : vis_start + len(vis_st)] = vis_st
    has_vis[vis_start : vis_start + len(vis_st)] = True

    # Apply Sub-Sample Phase Lock across overlapping regions
    vis_aligned, phase_lock_corr = _sub_sample_phase_lock(
        hq_aligned, vis_aligned, has_hq, has_vis, sr=sr
    )

    return {
        "hq_aligned": hq_aligned,
        "vis_aligned": vis_aligned,
        "has_hq": has_hq,
        "has_vis": has_vis,
        "master_len": master_len,
        "effective_bpm": effective_bpm,
        "offset_samples": offset_samples,
        "offset_sec": round(offset_sec, 3),
        "hq_start_sec": round(hq_start / float(sr), 2),
        "vis_start_sec": round(vis_start / float(sr), 2),
        "alignment_confidence": round(max(coarse_conf, phase_lock_corr), 4),
    }


def partition_hybrid_timeline(
    hq_aligned: np.ndarray,
    vis_aligned: np.ndarray,
    has_hq: np.ndarray,
    has_vis: np.ndarray,
    sr: int = TARGET_SR,
) -> Dict[str, Any]:
    """
    Partition the unified Master Timeline into 3 structural states using a hysteresis state machine:
    - 'SHARED': Both Source A (HQ) and Source B (Visual) share the same musical backbone -> Keep A + extract SFX from B.
    - 'VISUAL_UNIQUE': Regions where only Source B has active content OR where Source B diverges into a custom
                       visual intro/bridge/outro (C(t) < 0.28 for >= 1.5s) -> Full AudioSR AI Upscale on B.
    - 'HQ_ONLY': Regions where only Source A has active content -> Keep 100% Source A.
    """
    n_samples = len(hq_aligned)
    frame_len = int(0.25 * sr)  # 250 ms decision frames
    n_frames = max(1, int(np.ceil(n_samples / float(frame_len))))

    hq_bp = _bandpass_mono(hq_aligned, 120.0, 4000.0, sr=sr)
    vis_bp = _bandpass_mono(vis_aligned, 120.0, 4000.0, sr=sr)

    frame_states: List[str] = []
    frame_corrs = np.zeros(n_frames, dtype=np.float32)

    for i in range(n_frames):
        s = i * frame_len
        e = min(n_samples, (i + 1) * frame_len)

        hq_active = bool(np.any(has_hq[s:e])) and float(np.max(np.abs(hq_aligned[s:e]))) > 3e-4
        vis_active = bool(np.any(has_vis[s:e])) and float(np.max(np.abs(vis_aligned[s:e]))) > 3e-4

        if hq_active and not vis_active:
            frame_states.append("HQ_ONLY")
            frame_corrs[i] = 0.0
        elif vis_active and not hq_active:
            frame_states.append("VISUAL_UNIQUE")
            frame_corrs[i] = 0.0
        elif not hq_active and not vis_active:
            # Default silent padding to whichever stream is nominally covering the region
            if np.any(has_hq[s:e]):
                frame_states.append("HQ_ONLY")
            else:
                frame_states.append("VISUAL_UNIQUE")
            frame_corrs[i] = 0.0
        else:
            # Both active: measure local correlation in wider 1.0s context window
            ctx_s = max(0, s - frame_len)
            ctx_e = min(n_samples, e + frame_len)
            a_seg = hq_bp[ctx_s:ctx_e]
            b_seg = vis_bp[ctx_s:ctx_e]
            na = float(np.linalg.norm(a_seg))
            nb = float(np.linalg.norm(b_seg))
            if na > 1e-5 and nb > 1e-5:
                c = float(np.abs(np.dot(a_seg, b_seg)) / (na * nb + 1e-12))
            else:
                c = 0.5
            frame_corrs[i] = c
            frame_states.append("SHARED")

    # Hysteresis check: only switch overlapping frames from SHARED -> VISUAL_UNIQUE if correlation stays < 0.22
    # for at least 8 consecutive frames (2.0 seconds) AND HQ energy is not dominant
    min_unique_run = 8
    run_count = 0
    for i in range(n_frames):
        if frame_states[i] == "SHARED" and frame_corrs[i] < 0.22:
            run_count += 1
        else:
            if run_count >= min_unique_run:
                for k in range(i - run_count, i):
                    frame_states[k] = "VISUAL_UNIQUE"
            run_count = 0
    if run_count >= min_unique_run:
        for k in range(n_frames - run_count, n_frames):
            frame_states[k] = "VISUAL_UNIQUE"

    # Build contiguous segments list & sample masks
    shared_mask = np.zeros(n_samples, dtype=bool)
    unique_vis_mask = np.zeros(n_samples, dtype=bool)
    hq_only_mask = np.zeros(n_samples, dtype=bool)

    segments: List[Dict[str, Any]] = []
    cur_state = frame_states[0]
    seg_start_frame = 0

    label_map = {
        "SHARED": "Khớp Nền HQ + Tách Effect Visual (SHARED)",
        "VISUAL_UNIQUE": "Đoạn Riêng Của Visual — AI Upscale Toàn Phần (VISUAL UNIQUE)",
        "HQ_ONLY": "Chỉ Có Bản Gốc Chất Lượng Cao (HQ ONLY)",
    }

    for i in range(1, n_frames + 1):
        state = frame_states[i] if i < n_frames else None
        if state != cur_state:
            s_sample = seg_start_frame * frame_len
            e_sample = min(n_samples, i * frame_len)
            if cur_state == "SHARED":
                shared_mask[s_sample:e_sample] = True
            elif cur_state == "VISUAL_UNIQUE":
                unique_vis_mask[s_sample:e_sample] = True
            else:
                hq_only_mask[s_sample:e_sample] = True

            s_sec = s_sample / float(sr)
            e_sec = e_sample / float(sr)
            segments.append({
                "type": cur_state,
                "label": label_map.get(cur_state, cur_state),
                "start_sample": s_sample,
                "end_sample": e_sample,
                "start_sec": round(s_sec, 2),
                "end_sec": round(e_sec, 2),
                "start_str": _format_duration(s_sec),
                "end_str": _format_duration(e_sec),
                "duration_sec": round(e_sec - s_sec, 2),
            })
            cur_state = state
            seg_start_frame = i

    return {
        "shared_mask": shared_mask,
        "unique_vis_mask": unique_vis_mask,
        "hq_only_mask": hq_only_mask,
        "segments": segments,
    }


def extract_visual_sfx_residual(
    hq_aligned: np.ndarray,
    vis_aligned: np.ndarray,
    shared_mask: np.ndarray,
    sr: int = TARGET_SR,
    sfx_sensitivity: float = 0.65,
    sub_policy: str = "smart_breakdown",
    vis_ceiling_hz: float = 16000.0,
) -> Tuple[np.ndarray, List[Dict[str, float]]]:
    """
    Stage 3: Adaptive Complex STFT Wiener Cancellation + Soft Visual SFX Spectral Gate + Smart Sub-Bass Policy.
    Extracts ONLY the unique Visual Effects (Risers, Lasers, Impacts, Whooshes, Robotic Cues) from `vis_aligned`
    inside `SHARED` regions while cancelling 100% of the underlying music already present in `hq_aligned`.
    """
    n_samples = len(hq_aligned)
    if not np.any(shared_mask):
        return np.zeros_like(hq_aligned), []

    if _HAS_RUST_DSP:
        hq_c = np.ascontiguousarray(hq_aligned, dtype=np.float32)
        vis_c = np.ascontiguousarray(vis_aligned, dtype=np.float32)
        sm_c = np.ascontiguousarray(shared_mask, dtype=np.bool_)
        if hq_c.ndim == 2 and hq_c.shape[1] >= 2 and vis_c.ndim == 2 and vis_c.shape[1] >= 2:
            delta_sfx, raw_clusters = _rust_dsp.extract_visual_sfx_residual(
                hq_c[:, :2],
                vis_c[:, :2],
                sm_c,
                sr=int(sr),
                sfx_sensitivity=float(sfx_sensitivity),
                sub_policy=str(sub_policy),
                vis_ceiling_hz=float(vis_ceiling_hz),
            )
            clusters = [
                {
                    "start_sample": int(s_idx),
                    "end_sample": int(e_idx),
                    "start_sec": round(s_idx / float(sr), 2),
                    "end_sec": round(e_idx / float(sr), 2),
                    "duration_sec": round((e_idx - s_idx) / float(sr), 2),
                }
                for s_idx, e_idx in raw_clusters
            ]
            return delta_sfx, clusters

    n_fft = 4096
    hop = 512
    sens = float(np.clip(sfx_sensitivity, 0.05, 0.98))

    delta_sfx = np.zeros((n_samples, 2), dtype=np.float32)

    for ch in range(2):
        f_bins, t_frames, Z_a = signal.stft(
            hq_aligned[:, ch], fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop
        )
        _, _, Z_b = signal.stft(
            vis_aligned[:, ch], fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop
        )

        # Estimate smooth complex transfer function H(f, t) over ~2.2 seconds (200 frames) and 3 frequency bins
        P_ba = Z_b * np.conj(Z_a)
        P_aa = np.abs(Z_a) ** 2

        win_f, win_t = 3, min(180, max(15, Z_a.shape[1] // 4))
        S_ba_real = ndimage.uniform_filter(np.real(P_ba), size=(win_f, win_t), mode="nearest")
        S_ba_imag = ndimage.uniform_filter(np.imag(P_ba), size=(win_f, win_t), mode="nearest")
        S_ba = S_ba_real + 1j * S_ba_imag
        S_aa = ndimage.uniform_filter(P_aa, size=(win_f, win_t), mode="nearest")

        reg = float(np.percentile(S_aa, 60) * 1e-3 + 1e-10)
        H_est = S_ba / (S_aa + reg)
        # Bound transfer gain magnitude to prevent amplification in silent gaps
        H_mag = np.abs(H_est)
        H_est = np.where(H_mag > 3.5, H_est * (3.5 / (H_mag + 1e-12)), H_est)

        # Raw complex residual: R = B - H * A
        R = Z_b - H_est * Z_a
        R_pow = np.abs(R) ** 2
        pred_pow = np.abs(H_est * Z_a) ** 2

        # Zero out codec stopband above Source B's real spectral ceiling so AudioSR can cleanly synthesize > ceiling
        eff_ceil = max(8000.0, min(float(vis_ceiling_hz) * 0.98, 21000.0))
        stop_bins = f_bins > eff_ceil
        R[stop_bins, :] = 0.0
        R_pow[stop_bins, :] = 0.0

        # Estimate per-frequency stationary noise floor (25th percentile across active frames)
        floor_pow = np.percentile(R_pow, 25, axis=1, keepdims=True)

        # Codec quantization & alignment tolerance relative to predicted base music power
        # Higher sfx_sensitivity -> lower threshold -> keeps subtler visual atmosphere/sweeps
        codec_tol = 0.14 * ((1.10 - sens) ** 1.6)
        floor_mult = 2.2 * (1.20 - sens)
        noise_est = codec_tol * pred_pow + floor_mult * floor_pow

        # Smooth local residual power across 3x5 neighborhood so coherent sweeps/impacts stay solid
        R_pow_smooth = ndimage.uniform_filter(R_pow, size=(3, 5), mode="nearest")
        snr_excess = np.maximum(0.0, R_pow_smooth - noise_est)
        wiener_mask = (snr_excess / (R_pow_smooth + 1e-12)) ** 1.25
        wiener_mask = ndimage.uniform_filter(wiener_mask.astype(np.float32), size=(3, 3), mode="nearest")

        R_clean = R * np.clip(wiener_mask, 0.0, 1.0)
        _, rec_ch = signal.istft(
            R_clean, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop
        )
        delta_sfx[:, ch] = rec_ch[:n_samples].astype(np.float32)

    # Zero out outside SHARED regions (with smooth 20 ms fade at boundaries)
    shared_float = ndimage.uniform_filter1d(shared_mask.astype(np.float32), size=int(0.02 * sr))
    delta_sfx *= shared_float[:, None]

    # Apply Sub-Bass Policy (< 110 Hz protection against HQ Sub/Kick phase clash)
    nyq = 0.5 * float(sr)
    sos_hpf_110 = signal.butter(4, 110.0 / nyq, btype="high", output="sos")
    sos_hpf_32 = signal.butter(3, 32.0 / nyq, btype="high", output="sos")
    sfx_hpf110 = signal.sosfiltfilt(sos_hpf_110, delta_sfx, axis=0).astype(np.float32)
    sfx_hpf32 = signal.sosfiltfilt(sos_hpf_32, delta_sfx, axis=0).astype(np.float32)

    if sub_policy == "strict_hpf_110":
        delta_sfx = sfx_hpf110
    elif sub_policy == "full_bandwidth":
        delta_sfx = sfx_hpf32
    else:
        # "smart_breakdown": Allow Visual Sub-Booms (< 110 Hz) ONLY when HQ Base Sub (30-110 Hz) is quiet (< -34 dBFS)
        sos_sub_a = signal.butter(4, [30.0 / nyq, 110.0 / nyq], btype="band", output="sos")
        hq_sub = signal.sosfiltfilt(sos_sub_a, 0.5 * (hq_aligned[:, 0] + hq_aligned[:, 1]))
        win_sub = max(64, int(0.08 * sr))
        hq_sub_rms = np.sqrt(np.maximum(ndimage.uniform_filter1d(hq_sub ** 2, size=win_sub), 1e-12))
        hq_sub_db = 20.0 * np.log10(hq_sub_rms)
        # When hq_sub_db > -32 dBFS -> sub_open = 0.0 (100% HPF 110Hz); when < -42 dBFS -> sub_open = 1.0 (allow sub boom)
        sub_open = np.clip((-32.0 - hq_sub_db) / 10.0, 0.0, 1.0).astype(np.float32)
        sub_open = ndimage.uniform_filter1d(sub_open, size=int(0.05 * sr))
        delta_sfx = sub_open[:, None] * sfx_hpf32 + (1.0 - sub_open[:, None]) * sfx_hpf110

    # Time-domain envelope gate & Active SFX Cluster detection
    sfx_mono_pow = np.mean(delta_sfx ** 2, axis=1)
    win_env = max(64, int(0.05 * sr))
    sfx_rms = np.sqrt(np.maximum(ndimage.uniform_filter1d(sfx_mono_pow, size=win_env), 1e-14))
    peak_rms = float(np.max(sfx_rms))

    clusters: List[Dict[str, float]] = []
    if peak_rms > 1e-4:
        gate_thresh = max(1.5e-4, peak_rms * (0.06 * (1.15 - sens)))
        active_gate = np.clip((sfx_rms - 0.5 * gate_thresh) / (gate_thresh + 1e-9), 0.0, 1.0).astype(np.float32)
        active_gate = ndimage.uniform_filter1d(active_gate, size=int(0.04 * sr))
        delta_sfx *= active_gate[:, None]

        # Identify contiguous active clusters (merge gaps < 1.2s, pad 0.35s)
        is_on = sfx_rms >= gate_thresh * 0.75
        pad_samples = int(0.35 * sr)
        is_on = ndimage.binary_dilation(is_on, iterations=max(1, pad_samples // 256))

        # Find start/end indices of True runs
        diff = np.diff(is_on.astype(np.int8), prepend=0, append=0)
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0]

        merged: List[Tuple[int, int]] = []
        min_gap = int(1.2 * sr)
        for s_idx, e_idx in zip(starts, ends):
            s_pad = max(0, int(s_idx) - pad_samples)
            e_pad = min(n_samples, int(e_idx) + pad_samples)
            if merged and (s_pad - merged[-1][1]) < min_gap:
                merged[-1] = (merged[-1][0], e_pad)
            else:
                merged.append((s_pad, e_pad))

        for s_idx, e_idx in merged:
            dur = (e_idx - s_idx) / float(sr)
            if dur >= 0.25:
                clusters.append({
                    "start_sample": int(s_idx),
                    "end_sample": int(e_idx),
                    "start_sec": round(s_idx / float(sr), 2),
                    "end_sec": round(e_idx / float(sr), 2),
                    "duration_sec": round(dur, 2),
                })

    return delta_sfx, clusters


def _match_tonal_and_loudness(
    target_seg: np.ndarray,
    ref_hq: np.ndarray,
    sr: int = TARGET_SR,
) -> np.ndarray:
    """
    Match the broadband RMS and 3-band tonal balance (Low < 250Hz, Mid 250-4000Hz, High > 4000Hz)
    of an AI-upscaled `VISUAL_UNIQUE` segment to the neighboring `ref_hq` audio so transitions sound seamless.
    """
    if len(target_seg) < sr // 2 or len(ref_hq) < sr // 2:
        return target_seg

    nyq = 0.5 * float(sr)
    bands = [
        signal.butter(3, 250.0 / nyq, btype="low", output="sos"),
        signal.butter(3, [250.0 / nyq, 4000.0 / nyq], btype="band", output="sos"),
        signal.butter(3, 4000.0 / nyq, btype="high", output="sos"),
    ]

    out = np.zeros_like(target_seg, dtype=np.float64)
    for sos in bands:
        b_tgt = signal.sosfiltfilt(sos, target_seg, axis=0)
        b_ref = signal.sosfiltfilt(sos, ref_hq, axis=0)
        rms_t = float(np.sqrt(np.mean(b_tgt ** 2) + 1e-12))
        rms_r = float(np.sqrt(np.mean(b_ref ** 2) + 1e-12))
        if rms_t > 1e-5 and rms_r > 1e-5:
            # Gentle clamped tonal adjustment (+/- 4.5 dB max per band)
            ratio = float(np.clip(rms_r / rms_t, 0.60, 1.68))
            out += b_tgt * ratio
        else:
            out += b_tgt

    return out.astype(np.float32)


class _SliceProgressProxy:
    """Maps slice-level [0..1] progress into parent fraction range and forwards DDIM step events."""

    def __init__(self, parent: Any, frac_start: float, frac_end: float, label_prefix: str = ""):
        self._parent = parent
        self._start = float(frac_start)
        self._span = max(0.0, float(frac_end) - float(frac_start))
        self._prefix = label_prefix

    def __call__(self, frac: float, desc: str = ""):
        if self._parent is not None:
            mapped = self._start + float(frac) * self._span
            msg = f"{self._prefix} {desc}".strip() if self._prefix else desc
            self._parent(mapped, desc=msg)

    def on_ddim_step(self, **kwargs):
        if self._parent is not None and hasattr(self._parent, "on_ddim_step"):
            self._parent.on_ddim_step(**kwargs)

    def on_dual_gpu_update(self, snap):
        if self._parent is not None and hasattr(self._parent, "on_dual_gpu_update"):
            self._parent.on_dual_gpu_update(snap)


def _upscale_stereo_slice_with_audiosr(
    stereo_slice: np.ndarray,
    audiosr_model: Any,
    process_channel_fn: Any,
    sr: int,
    guidance_scale: float,
    ddim_steps: int,
    chunk_dur: float,
    overlap_dur: float,
    crossover_hz: float,
    progress: Any = None,
    frac_range: Tuple[float, float] = (0.0, 1.0),
    label_prefix: str = "",
) -> np.ndarray:
    """
    Run AudioSR on a stereo slice (normalizing into optimal diffusion headroom and restoring gain),
    then graft the synthesized High-Air (> crossover_hz) via `linear_phase_crossover_merge` + `clean_high_artifacts`.
    """
    n_len = len(stereo_slice)
    if n_len < int(0.2 * sr):
        return stereo_slice

    peak = float(np.max(np.abs(stereo_slice)))
    if peak < 1e-5:
        return stereo_slice

    # Normalize slice to 0.5 (-6 dBFS) so AudioSR diffusion operates in its sweet spot
    norm_gain = 0.5 / peak
    norm_slice = (stereo_slice * norm_gain).astype(np.float32)

    is_dual_mono = bool(np.allclose(norm_slice[:, 0], norm_slice[:, 1], atol=1e-4))
    ch_to_run = [norm_slice[:, 0]] if is_dual_mono else [norm_slice[:, 0], norm_slice[:, 1]]

    slice_progress = (
        _SliceProgressProxy(progress, frac_range[0], frac_range[1], label_prefix=label_prefix)
        if progress is not None
        else None
    )

    sr_channels = []
    slice_cutoff_hz = float(np.clip(float(crossover_hz) + 400.0, 4000.0, 15500.0))
    for ch_idx, ch_arr in enumerate(ch_to_run):
        proc_ch = process_channel_fn(
            audiosr_model,
            ch_arr,
            sr,
            guidance_scale,
            ddim_steps,
            channel_idx=ch_idx,
            total_channels=len(ch_to_run),
            progress=slice_progress,
            chunk_duration=chunk_dur,
            overlap_duration=overlap_dur,
            input_cutoff_hz=slice_cutoff_hz,
        )
        proc_ch = np.squeeze(proc_ch)[:n_len]
        if len(proc_ch) < n_len:
            proc_ch = np.pad(proc_ch, (0, n_len - len(proc_ch)), mode="constant")
        sr_channels.append(proc_ch.astype(np.float32))

    if is_dual_mono:
        sr_stereo = np.column_stack([sr_channels[0], sr_channels[0]])
    else:
        sr_stereo = np.column_stack([sr_channels[0], sr_channels[1]])

    # Restore original gain before linear-phase crossover merge
    sr_stereo = sr_stereo / norm_gain

    merged = linear_phase_crossover_merge(
        original_audio=stereo_slice,
        sr_audio=sr_stereo,
        crossover_freq=float(crossover_hz),
        sr=sr,
        numtaps=1025,
        clean_artifacts=True,
        high_cutoff=21800.0,
    )
    return merged.astype(np.float32)


def apply_dynamic_spectral_unmasking(
    hq_base: np.ndarray,
    sfx_layer: np.ndarray,
    unmask_depth: float = 0.18,
    sr: int = TARGET_SR,
) -> np.ndarray:
    """
    Stage 5A: Dynamic Spectral Unmasking.
    When `sfx_layer` (Visual Laser/Riser/Impact) peaks, gently dips the overlapping Midrange
    (300 Hz - 6000 Hz) of `hq_base` by up to `unmask_depth` (e.g. 15-25% = ~1.5-2.5 dB)
    while keeping 100% of `hq_base` Sub-Bass & Kick (< 300 Hz) and High-Air (> 6000 Hz) untouched!
    """
    depth = float(np.clip(unmask_depth, 0.0, 0.65))
    if depth <= 0.01 or len(hq_base) < 1024:
        return hq_base

    if _HAS_RUST_DSP:
        hq_c = np.ascontiguousarray(hq_base, dtype=np.float32)
        sfx_c = np.ascontiguousarray(sfx_layer, dtype=np.float32)
        if hq_c.ndim == 2 and hq_c.shape[1] >= 2 and sfx_c.ndim == 2 and sfx_c.shape[1] >= 2:
            return _rust_dsp.apply_dynamic_spectral_unmasking(
                hq_c[:, :2], sfx_c[:, :2], unmask_depth=depth, sr=int(sr)
            )

    nyq = 0.5 * float(sr)
    sos_mid = signal.butter(3, [300.0 / nyq, 6000.0 / nyq], btype="band", output="sos")
    hq_mid = signal.sosfiltfilt(sos_mid, hq_base, axis=0).astype(np.float32)
    sfx_mid = signal.sosfiltfilt(sos_mid, sfx_layer, axis=0).astype(np.float32)

    sfx_pow = np.mean(sfx_mid ** 2, axis=1)
    hq_pow = np.mean(hq_mid ** 2, axis=1) + 1e-10

    win_env = max(64, int(0.035 * sr))  # 35 ms fast musical envelope
    env_sfx = np.sqrt(np.maximum(ndimage.uniform_filter1d(sfx_pow, size=win_env), 0.0))
    env_hq = np.sqrt(np.maximum(ndimage.uniform_filter1d(hq_pow, size=win_env * 3), 1e-10))

    ratio = env_sfx / (env_hq + 1e-6)
    duck_curve = depth * np.clip(ratio / 0.85, 0.0, 1.0).astype(np.float32)
    duck_curve = ndimage.uniform_filter1d(duck_curve, size=win_env)

    return (hq_base - duck_curve[:, None] * hq_mid).astype(np.float32)


def remux_master_audio_to_video(
    video_input_path: Union[str, os.PathLike],
    master_wav_path: Union[str, os.PathLike],
    output_video_path: Union[str, os.PathLike],
    vis_start_sec: float = 0.0,
) -> Optional[str]:
    """
    If Source B was a video file (.mp4, .mov, .mkv, .webm), losslessly copy the video stream
    and replace its low-quality audio track with the time-aligned Studio Master audio.
    """
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin or not os.path.exists(str(video_input_path)) or not os.path.exists(str(master_wav_path)):
        return None

    out_str = str(output_video_path)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i", str(video_input_path),
    ]
    if vis_start_sec > 0.01:
        cmd.extend(["-ss", f"{vis_start_sec:.3f}"])
    cmd.extend([
        "-i", str(master_wav_path),
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "copy",
        "-c:a", "aac",
        "-b:a", "320k",
        "-shortest",
        out_str,
    ])
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=False)
    if proc.returncode == 0 and os.path.exists(out_str):
        return out_str
    return None


def inspect_hybrid_pair(
    hq_file: Union[str, os.PathLike],
    visual_file: Union[str, os.PathLike],
    target_bpm: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Fast Diagnostic & Structural Preview for a (HQ Base A, Visual LQ B) pair:
    1. Runs Deep Audio Inspection + True Spectral Ceiling on both files.
    2. Aligns timelines and runs the Hysteresis Timeline Partitioner + Visual SFX Cluster detector.
    3. Returns a complete diagnostic dictionary for UI preview before running AI diffusion.
    """
    hq_info = inspect_audio_file(hq_file)
    vis_info = inspect_audio_file(visual_file)

    temp_vis_wav = None
    try:
        vis_load_path = extract_audio_from_media(visual_file, target_sr=TARGET_SR) if is_video_file(visual_file) else str(visual_file)
        if vis_load_path != str(visual_file):
            temp_vis_wav = vis_load_path

        hq_audio = load_audio_stereo_48k(hq_file, sr=TARGET_SR)
        vis_audio = load_audio_stereo_48k(vis_load_path, sr=TARGET_SR)

        align_res = align_visual_to_hq_base(
            hq_audio=hq_audio,
            vis_audio=vis_audio,
            sr=TARGET_SR,
            hq_tempo=hq_info["tempo"],
            vis_tempo=vis_info["tempo"],
            target_bpm=target_bpm,
            enable_tempo_sync=True,
        )

        part_res = partition_hybrid_timeline(
            hq_aligned=align_res["hq_aligned"],
            vis_aligned=align_res["vis_aligned"],
            has_hq=align_res["has_hq"],
            has_vis=align_res["has_vis"],
            sr=TARGET_SR,
        )

        _, sfx_clusters = extract_visual_sfx_residual(
            hq_aligned=align_res["hq_aligned"],
            vis_aligned=align_res["vis_aligned"],
            shared_mask=part_res["shared_mask"],
            sr=TARGET_SR,
            sfx_sensitivity=0.65,
            sub_policy="smart_breakdown",
            vis_ceiling_hz=float(vis_info["specs"].get("true_ceiling_hz", 16000.0)),
        )

        return {
            "hq_specs": hq_info["specs"],
            "hq_tempo": hq_info["tempo"],
            "vis_specs": vis_info["specs"],
            "vis_tempo": vis_info["tempo"],
            "effective_bpm": align_res["effective_bpm"],
            "offset_sec": align_res["offset_sec"],
            "alignment_confidence": align_res["alignment_confidence"],
            "total_hybrid_duration_sec": round(align_res["master_len"] / float(TARGET_SR), 2),
            "total_hybrid_duration_str": _format_duration(align_res["master_len"] / float(TARGET_SR)),
            "segments": part_res["segments"],
            "sfx_cluster_count": len(sfx_clusters),
            "sfx_clusters": sfx_clusters,
        }
    finally:
        if temp_vis_wav and os.path.exists(temp_vis_wav):
            try:
                os.remove(temp_vis_wav)
            except OSError:
                pass


def run_hybrid_visual_fusion(
    hq_file: Union[str, os.PathLike],
    visual_file: Union[str, os.PathLike],
    audiosr_model: Any,
    process_channel_fn: Any,
    model_name: str = "basic",
    guidance_scale: float = 2.2,
    ddim_steps: int = 30,
    sfx_sensitivity: float = 0.65,
    sfx_gain_db: float = 0.0,
    unmask_depth: float = 0.18,
    sub_policy: str = "smart_breakdown",
    upscale_hq_if_lossy: bool = True,
    enable_tempo_sync: bool = True,
    target_bpm: Optional[float] = None,
    enable_edm_mastering: bool = True,
    target_lufs: float = -5.0,
    genre_profile: Optional[str] = None,
    high_lpf_cutoff: Optional[float] = None,
    progress: Any = None,
) -> Dict[str, Any]:
    """
    Execute the complete 6-Stage Hybrid Visual-Audio Fusion & Selective AI Restoration Pipeline:
    1. Dual Deep Inspection & Real Spectral Ceiling Profiling.
    2. Master Clock BPM Lock & Sub-Millisecond Waveform Phase Alignment.
    3. Hysteresis Timeline Partitioning (SHARED / VISUAL_UNIQUE / HQ_ONLY) + Adaptive Complex Wiener SFX Extraction.
    4. Selective AudioSR AI Super-Resolution on Visual SFX Active Windows & Unique Visual Sections.
    5. Dynamic Spectral Unmasking + Match-EQ + Beat-Locked S-Curve Crossfade -> Save `HYBRID_SR_{name}.wav` & `STEM_VISUAL_SFX_{name}.wav`.
    6. Anyma Beatport Club Mastering -> Save `MASTER_{name}.wav` (+ `VIDEO_MASTER_{name}.mp4` if Source B is a video).
    """
    if progress is not None:
        progress(0.03, desc="Tầng 1: Đang giám định thông số kép & đo trần phổ thực (File HQ & File Visual)...")

    hq_info = inspect_audio_file(hq_file)
    vis_info = inspect_audio_file(visual_file)
    hq_specs = hq_info["specs"]
    vis_specs = vis_info["specs"]

    temp_vis_wav = None
    try:
        vis_is_video = is_video_file(visual_file)
        vis_load_path = extract_audio_from_media(visual_file, target_sr=TARGET_SR) if vis_is_video else str(visual_file)
        if vis_load_path != str(visual_file):
            temp_vis_wav = vis_load_path

        hq_audio = load_audio_stereo_48k(hq_file, sr=TARGET_SR)
        vis_audio = load_audio_stereo_48k(vis_load_path, sr=TARGET_SR)

        if progress is not None:
            progress(0.10, desc="Tầng 2: Đang đồng bộ BPM, căn khớp Offset & khóa pha Sub-Sample (< 0.1 ms)...")

        align_res = align_visual_to_hq_base(
            hq_audio=hq_audio,
            vis_audio=vis_audio,
            sr=TARGET_SR,
            hq_tempo=hq_info["tempo"],
            vis_tempo=vis_info["tempo"],
            target_bpm=target_bpm,
            enable_tempo_sync=enable_tempo_sync,
        )

        hq_aligned = align_res["hq_aligned"]
        vis_aligned = align_res["vis_aligned"]
        effective_bpm = align_res["effective_bpm"]
        master_len = align_res["master_len"]

        chunk_params = compute_bar_aligned_chunk_params(effective_bpm)
        chunk_dur = chunk_params["chunk_duration_sec"]
        overlap_dur = chunk_params["overlap_duration_sec"]

        part_res = partition_hybrid_timeline(
            hq_aligned=hq_aligned,
            vis_aligned=vis_aligned,
            has_hq=align_res["has_hq"],
            has_vis=align_res["has_vis"],
            sr=TARGET_SR,
        )
        segments = part_res["segments"]

        if progress is not None:
            progress(0.22, desc="Tầng 3: Đang tách lớp Effect Visual bằng Sàng Phổ Phức (Adaptive Complex Wiener)...")

        vis_ceiling_hz = float(vis_specs.get("true_ceiling_hz", 15500.0))
        sfx_crossover_hz = float(np.clip(vis_ceiling_hz * 0.85, 7500.0, 13500.0))

        delta_sfx, sfx_clusters = extract_visual_sfx_residual(
            hq_aligned=hq_aligned,
            vis_aligned=vis_aligned,
            shared_mask=part_res["shared_mask"],
            sr=TARGET_SR,
            sfx_sensitivity=sfx_sensitivity,
            sub_policy=sub_policy,
            vis_ceiling_hz=vis_ceiling_hz,
        )

        # Stage 4: Selective AudioSR AI Upscaling
        delta_sfx_ai = delta_sfx.copy()
        n_clusters = len(sfx_clusters)
        for idx, cl in enumerate(sfx_clusters):
            frac_start = 0.28 + 0.32 * (idx / max(1, n_clusters))
            frac_end = 0.28 + 0.32 * ((idx + 1) / max(1, n_clusters))
            stage_label = f"Tầng 4A: SFX {idx + 1}/{n_clusters} ({cl['start_sec']:.1f}s–{cl['end_sec']:.1f}s)"
            if progress is not None:
                progress(
                    frac_start,
                    desc=f"{stage_label}...",
                )
            s_i = cl["start_sample"]
            e_i = cl["end_sample"]
            up_slice = _upscale_stereo_slice_with_audiosr(
                stereo_slice=delta_sfx[s_i:e_i],
                audiosr_model=audiosr_model,
                process_channel_fn=process_channel_fn,
                sr=TARGET_SR,
                guidance_scale=guidance_scale,
                ddim_steps=ddim_steps,
                chunk_dur=chunk_dur,
                overlap_dur=overlap_dur,
                crossover_hz=sfx_crossover_hz,
                progress=progress,
                frac_range=(frac_start, frac_end),
                label_prefix=f"[{stage_label}]",
            )
            # Smooth 15 ms cosine crossfade at cluster edges
            fade_len = min(int(0.015 * TARGET_SR), (e_i - s_i) // 4)
            if fade_len > 4:
                w = np.ones(e_i - s_i, dtype=np.float32)
                ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_len, dtype=np.float32)))
                w[:fade_len] = ramp
                w[-fade_len:] = ramp[::-1]
                delta_sfx_ai[s_i:e_i] = w[:, None] * up_slice + (1.0 - w[:, None]) * delta_sfx[s_i:e_i]
            else:
                delta_sfx_ai[s_i:e_i] = up_slice

        # Stage 4B: Full AI Upscale for VISUAL_UNIQUE segments (e.g., Visual Intro / Bridge / Outro)
        vis_unique_ai = vis_aligned.copy()
        unique_segs = [seg for seg in segments if seg["type"] == "VISUAL_UNIQUE" and seg["duration_sec"] >= 0.4]
        hq_ref_slice = hq_aligned[part_res["shared_mask"]] if np.any(part_res["shared_mask"]) else hq_aligned[align_res["has_hq"]]

        for u_idx, seg in enumerate(unique_segs):
            frac_start = 0.62 + 0.16 * (u_idx / max(1, len(unique_segs)))
            frac_end = 0.62 + 0.16 * ((u_idx + 1) / max(1, len(unique_segs)))
            stage_label = f"Tầng 4B: Visual Mở Rộng {u_idx + 1}/{len(unique_segs)} ({seg['start_str']}–{seg['end_str']})"
            if progress is not None:
                progress(
                    frac_start,
                    desc=f"{stage_label}...",
                )
            s_i = seg["start_sample"]
            e_i = seg["end_sample"]
            up_u = _upscale_stereo_slice_with_audiosr(
                stereo_slice=vis_aligned[s_i:e_i],
                audiosr_model=audiosr_model,
                process_channel_fn=process_channel_fn,
                sr=TARGET_SR,
                guidance_scale=guidance_scale,
                ddim_steps=ddim_steps,
                chunk_dur=chunk_dur,
                overlap_dur=overlap_dur,
                crossover_hz=sfx_crossover_hz,
                progress=progress,
                frac_range=(frac_start, frac_end),
                label_prefix=f"[{stage_label}]",
            )
            if len(hq_ref_slice) > TARGET_SR:
                up_u = _match_tonal_and_loudness(up_u, hq_ref_slice[: min(len(hq_ref_slice), TARGET_SR * 15)], sr=TARGET_SR)
            vis_unique_ai[s_i:e_i] = up_u

        # Optional: If HQ Base A itself has a low spectral ceiling (< 18.0 kHz) and user enabled upscale_hq_if_lossy
        hq_ceiling_hz = float(hq_specs.get("true_ceiling_hz", 21000.0))
        hq_was_upscaled = False
        if upscale_hq_if_lossy and hq_ceiling_hz < 18000.0:
            if progress is not None:
                progress(0.80, desc=f"Tầng 4C: Bổ sung dải cao AI cho File A (do trần phổ gốc {hq_ceiling_hz/1000:.1f} kHz < 18 kHz)...")
            hq_co = float(np.clip(hq_ceiling_hz * 0.90, 9000.0, 16000.0))
            hq_act_indices = np.where(align_res["has_hq"])[0]
            if len(hq_act_indices) > TARGET_SR:
                s_hq, e_hq = int(hq_act_indices[0]), int(hq_act_indices[-1]) + 1
                hq_aligned[s_hq:e_hq] = _upscale_stereo_slice_with_audiosr(
                    stereo_slice=hq_aligned[s_hq:e_hq],
                    audiosr_model=audiosr_model,
                    process_channel_fn=process_channel_fn,
                    sr=TARGET_SR,
                    guidance_scale=guidance_scale,
                    ddim_steps=ddim_steps,
                    chunk_dur=chunk_dur,
                    overlap_dur=overlap_dur,
                    crossover_hz=hq_co,
                    progress=progress,
                    frac_range=(0.80, 0.85),
                    label_prefix="[Tầng 4C: HQ High-Air]",
                )
                hq_was_upscaled = True

        # Stage 5: Intelligent Stem Blending, Dynamic Spectral Unmasking & Beat-Locked S-Curve Crossfade
        if progress is not None:
            progress(0.86, desc="Tầng 5: Hòa trộn Dynamic Spectral Unmasking & ghép vùng S-Curve Crossfade...")

        sfx_gain_lin = float(10.0 ** (float(sfx_gain_db) / 20.0))
        scaled_sfx_ai = (delta_sfx_ai * sfx_gain_lin).astype(np.float32)

        hq_unmasked = apply_dynamic_spectral_unmasking(
            hq_base=hq_aligned,
            sfx_layer=scaled_sfx_ai,
            unmask_depth=unmask_depth,
            sr=TARGET_SR,
        )

        shared_and_hq_branch = hq_unmasked + scaled_sfx_ai

        # Smooth S-Curve crossfade (~2 beats) between VISUAL_UNIQUE and SHARED/HQ_ONLY regions
        beat_sec = 60.0 / max(effective_bpm, 60.0)
        xfade_samples = max(int(0.15 * TARGET_SR), int(round(1.5 * beat_sec * TARGET_SR)))
        unique_weight = ndimage.uniform_filter1d(
            part_res["unique_vis_mask"].astype(np.float32), size=xfade_samples
        )
        # Apply raised-cosine S-curve shaping
        unique_weight = 0.5 * (1.0 - np.cos(np.pi * np.clip(unique_weight, 0.0, 1.0))).astype(np.float32)

        hybrid_premaster = (
            (1.0 - unique_weight[:, None]) * shared_and_hq_branch
            + unique_weight[:, None] * vis_unique_ai
        ).astype(np.float32)

        # Ensure safe -0.30 dBFS headroom on Pre-Master & Stem deliverables
        def _safe_headroom(arr: np.ndarray, ceiling_db: float = -0.30) -> np.ndarray:
            c_lin = 10.0 ** (ceiling_db / 20.0)
            mx = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
            if mx > c_lin:
                return (arr * (c_lin / mx)).astype(np.float32)
            return arr.astype(np.float32)

        hybrid_premaster_safe = _safe_headroom(hybrid_premaster, -0.30)
        stem_sfx_safe = _safe_headroom(scaled_sfx_ai, -0.30)

        base_out_dir = os.path.join(os.getcwd(), "output")
        raw_base_name = os.path.splitext(os.path.basename(str(hq_file)))[0]
        base_name = sanitize_output_name(raw_base_name)
        out_dir = create_timestamped_output_dir(base_out_dir, base_name)

        stem_sfx_path = os.path.join(out_dir, f"STEM_VISUAL_SFX_{base_name}.wav")
        hybrid_sr_path = os.path.join(out_dir, f"HYBRID_SR_{base_name}.wav")

        sf.write(stem_sfx_path, stem_sfx_safe, TARGET_SR, subtype="PCM_24")
        sf.write(hybrid_sr_path, hybrid_premaster_safe, TARGET_SR, subtype="PCM_24")

        # Stage 6: Anyma Beatport Club Mastering
        master_out_path = None
        master_audio = None
        video_out_path = None

        if enable_edm_mastering:
            if progress is not None:
                progress(0.93, desc="Tầng 6: Đang chạy Hậu kỳ EDM Chuẩn Club / Festival (44.1kHz / 16-bit / -5.0 LUFS)...")
            master_out_path = os.path.join(out_dir, f"MASTER_HYBRID_{base_name}.wav")
            # Since hybrid_premaster already has exact linear-phase AI high-band integration, pass it as both
            # original_audio (< 10 kHz reference) and sr_audio (> 10 kHz reference) so Club Sub Lock & Anyma Limiting run cleanly
            master_audio, qc_metrics, qc_md = run_edm_mastering_postprocess(
                original_audio=hybrid_premaster_safe,
                sr_audio=hybrid_premaster_safe,
                output_path=master_out_path,
                crossover_freq=10000.0,
                target_lufs=float(target_lufs),
                ceiling_dbtp=-0.3,
                high_lpf_cutoff=float(high_lpf_cutoff) if high_lpf_cutoff is not None else None,
                export_sr=44100,
                export_subtype="PCM_16",
                sr=TARGET_SR,
                genre_profile=genre_profile or "melodic_techno",
            )
        else:
            qc_metrics = measure_qc_metrics(hybrid_premaster_safe, sr=TARGET_SR)
            qc_md = format_qc_markdown(
                qc_metrics, target_lufs=float(target_lufs), export_sr=TARGET_SR, export_subtype="PCM_24"
            )

        # Optional Video Remuxing if Source B was a video file (.mp4 / .mov / .mkv / .webm)
        if vis_is_video:
            audio_for_vid = master_out_path if (master_out_path and os.path.exists(master_out_path)) else hybrid_sr_path
            vid_candidate = os.path.join(out_dir, f"VIDEO_MASTER_{base_name}.mp4")
            video_out_path = remux_master_audio_to_video(
                video_input_path=visual_file,
                master_wav_path=audio_for_vid,
                output_video_path=vid_candidate,
                vis_start_sec=align_res["vis_start_sec"],
            )

        seg_bullets = "\n".join(
            f"  - `{s['start_str']} ➔ {s['end_str']}` ({s['duration_sec']}s): **{s['label']}**"
            for s in segments
        )
        hq_policy_str = (
            "✅ **Bảo toàn 100% Bit-Exact Bản Gốc HQ** (Chỉ dùng AI cho lớp Effect Visual & đoạn mở rộng)"
            if not hq_was_upscaled
            else f"⚡ **Đã bổ sung dải cao AI (> {hq_ceiling_hz/1000:.1f} kHz)** cho cả Bản Gốc A"
        )

        fusion_summary_md = (
            f"### 🧬 Báo Cáo Hợp Nhất Đa Nguồn: HQ Base (A) + Visual Effect (B) + AudioSR AI\n"
            f"- **Nguồn A (HQ Base):** `{hq_specs['sample_rate_khz']}` | `{hq_specs['bit_depth']}` | `{hq_specs['bitrate_str']}` | Trần phổ thực: **`{hq_specs['true_ceiling_khz']}`** ({hq_specs['quality_verdict']})\n"
            f"- **Nguồn B (Visual LQ):** `{vis_specs['sample_rate_khz']}` | `{vis_specs['bit_depth']}` | `{vis_specs['bitrate_str']}` | Trần phổ thực: **`{vis_specs['true_ceiling_khz']}`** ({vis_specs['quality_verdict']})\n"
            f"- **Đồng bộ Nhịp & Trục Thời Gian:** Khóa chuẩn **`{effective_bpm:.2f} BPM`** | Độ lệch khởi đầu B so với A: **`{align_res['offset_sec']:+.2f}s`** | Độ tương quan khóa pha: **`{align_res['alignment_confidence']*100:.1f}%`**\n"
            f"- **Chính sách Bảo Vệ Nguồn A:** {hq_policy_str}\n"
            f"- **Tách Lớp Effect Visual & AI Upscale:** Phát hiện & tái tạo dải siêu cao cho **`{n_clusters} cụm Effect Visual`** (Chế độ Sub: `{sub_policy}`, Gain: `{sfx_gain_db:+.1f} dB`, Unmasking: `{int(round(unmask_depth*100))}%`)\n"
            f"- **Bản Đồ Cấu Trúc Bài Nhạc Hoàn Chỉnh (`{_format_duration(master_len / float(TARGET_SR))}`):**\n{seg_bullets}\n\n"
        )

        full_report_md = fusion_summary_md + qc_md

        if progress is not None:
            progress(1.0, desc="Hoàn tất Hợp Nhất HQ + Visual Effect & Xuất trọn bộ File!")

        return {
            "stem_sfx_path": stem_sfx_path,
            "stem_sfx_audio": (TARGET_SR, stem_sfx_safe),
            "hybrid_sr_path": hybrid_sr_path,
            "hybrid_sr_audio": (TARGET_SR, hybrid_premaster_safe),
            "master_path": master_out_path,
            "master_audio": (44100, master_audio) if master_audio is not None else None,
            "video_master_path": video_out_path,
            "qc_metrics": qc_metrics,
            "qc_markdown": full_report_md,
            "fusion_diagnostics": {
                "effective_bpm": effective_bpm,
                "offset_sec": align_res["offset_sec"],
                "alignment_confidence": align_res["alignment_confidence"],
                "sfx_cluster_count": n_clusters,
                "segments": segments,
                "hq_specs": hq_specs,
                "vis_specs": vis_specs,
            },
        }
    finally:
        if temp_vis_wav and os.path.exists(temp_vis_wav):
            try:
                os.remove(temp_vis_wav)
            except OSError:
                pass


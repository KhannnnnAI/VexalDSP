"""
Module 2 Backend: Studio Stem Separator & Sample Slicer (`TAB SAMPLES`).

Features:
- Directly reuses installed Ultimate Vocal Remover weights via `stem_models.STEM_MODEL_HUB`
- 3 Production Presets:
  1. `fast_4stem`: HTDemucs v4 FP16 (`vocals`, `drums`, `bass`, `other` + `residual`)
  2. `hq_hybrid_4stem`: 2-Pass UVR Pro (MDX-HQ3 ONNX for ultra-clean Vocals -> HTDemucs on Instrumental for Drums/Bass/Other)
  3. `vocal_2stem_hq`: MDX-Net Inst HQ3 ONNX (`vocals`, `instrumental` + `residual`)
- Progressive Chunked Separation (10s chunks with 1.0s overlap padding -> chunk 0 ready in ~1-2s!)
- Phase-Exact Residual preservation (`Residual = Original - Sum(Stems)`)
- Sample Slicer Engine:
  * Auto Onset / Transient One-Shot Slicer (zero-crossing snap!)
  * BPM / Bar Grid Loop Slicer (1 / 2 / 4 / 8 Bars)
  * Single-Stem or Custom Live-Mix Sample Pack Exporter (WAV 24-bit / 32-bit Float / FLAC)
"""

from __future__ import annotations

import os
import re
import time
import uuid
from typing import Callable, Dict, List, Optional, Tuple

import librosa
import numpy as np
import soundfile as sf

from stem_models import (
    CANONICAL_2STEM_ORDER,
    CANONICAL_4STEM_ORDER,
    STEM_MODEL_HUB,
)

STEM_DISPLAY_NAMES = {
    "vocals": "Vocals",
    "drums": "Drums",
    "bass": "Bass",
    "other": "Other / Synth",
    "instrumental": "Instrumental",
    "guitar": "Guitar",
    "piano": "Piano",
}


def _safe_slug(name: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_\-]+", "_", name).strip("_")
    return clean[:48] or "Track"


def _load_stereo_audio(file_path: str) -> Tuple[np.ndarray, int]:
    """Load audio file as contiguous `(2, N)` float32 stereo at its native sample rate."""
    try:
        data, sr = sf.read(file_path, dtype="float32", always_2d=True)
        if data.shape[1] == 1:
            data = np.repeat(data, 2, axis=1)
        elif data.shape[1] > 2:
            data = data[:, :2]
        return np.ascontiguousarray(data.T, dtype=np.float32), int(sr)
    except Exception:
        # Fallback for MP3/M4A/AAC via librosa/audioread
        y, sr = librosa.load(file_path, sr=None, mono=False)
        if y.ndim == 1:
            y = np.stack([y, y], axis=0)
        elif y.shape[0] > 2:
            y = y[:2, :]
        return np.ascontiguousarray(y, dtype=np.float32), int(sr)


def _quick_estimate_bpm(audio_2xn: np.ndarray, sr: int) -> float:
    """Fast BPM estimator (uses middle 45 seconds max to stay < 180 ms)."""
    try:
        mono = 0.5 * (audio_2xn[0] + audio_2xn[1])
        n = mono.shape[0]
        max_n = int(45 * sr)
        if n > max_n:
            start = (n - max_n) // 2
            mono = mono[start : start + max_n]
        # Downsample roughly to ~22 kHz for speed
        step = max(1, sr // 22050)
        y_ds = mono[::step]
        sr_ds = sr / step
        tempo, _ = librosa.beat.beat_track(y=y_ds, sr=sr_ds)
        bpm = float(np.atleast_1d(tempo)[0])
        if 40.0 <= bpm <= 220.0:
            return round(bpm, 1)
    except Exception:
        pass
    return 128.0


def _compute_peaks_fast(audio_2xn: np.ndarray, bins: int = 300) -> List[float]:
    n = audio_2xn.shape[1]
    if n <= 0 or bins <= 0:
        return [0.0] * max(1, bins)
    mono_abs = np.maximum(np.abs(audio_2xn[0]), np.abs(audio_2xn[1]))
    step = max(1, n // bins)
    usable = (n // step) * step
    if usable <= 0:
        return [float(np.max(mono_abs))]
    reshaped = mono_abs[:usable].reshape(-1, step)
    pks = np.max(reshaped, axis=1)
    if pks.shape[0] > bins:
        pks = pks[:bins]
    elif pks.shape[0] < bins:
        pks = np.pad(pks, (0, bins - pks.shape[0]), mode="edge")
    return [round(float(v), 4) for v in pks]


def _measure_peak_rms_db(audio_2xn: np.ndarray) -> Tuple[float, float]:
    if audio_2xn.size == 0:
        return -120.0, -120.0
    pk = float(np.max(np.abs(audio_2xn)))
    rms = float(np.sqrt(np.mean(audio_2xn * audio_2xn)))
    pk_db = 20.0 * np.log10(max(pk, 1e-6))
    rms_db = 20.0 * np.log10(max(rms, 1e-6))
    return round(pk_db, 2), round(rms_db, 2)


def _separate_segment_by_preset(
    seg_2xn: np.ndarray,
    sr: int,
    preset: str,
    shifts: int = 0,
) -> Tuple[List[str], Dict[str, np.ndarray]]:
    """Run chosen UVR preset on a single audio segment `(2, N)`."""
    if preset == "vocal_2stem_hq":
        mdx = STEM_MODEL_HUB.get_mdx()
        res = mdx.separate_array(seg_2xn, sr, overlap=0.25)
        return list(CANONICAL_2STEM_ORDER), {
            "vocals": res["vocals"],
            "instrumental": res["instrumental"],
        }

    if preset == "hq_hybrid_4stem":
        # Pass 1: MDX-HQ3 separates ultra-clean Vocals + Instrumental
        mdx = STEM_MODEL_HUB.get_mdx()
        res_mdx = mdx.separate_array(seg_2xn, sr, overlap=0.25)
        vocals = res_mdx["vocals"]
        inst = res_mdx["instrumental"]
        # Pass 2: HTDemucs splits Instrumental into Drums / Bass / Other (zero vocal bleed!)
        ht = STEM_MODEL_HUB.get_htdemucs()
        res_ht = ht.separate_array(inst, sr, shifts=shifts, overlap=0.25)
        # Fold any residual HTDemucs vocal estimate from inst gently into 'other' so nothing is lost
        other = res_ht["other"] + res_ht.get("vocals", np.zeros_like(res_ht["other"]))
        return list(CANONICAL_4STEM_ORDER), {
            "vocals": vocals,
            "drums": res_ht["drums"],
            "bass": res_ht["bass"],
            "other": other,
        }

    # Default: `fast_4stem` (HTDemucs v4)
    ht = STEM_MODEL_HUB.get_htdemucs()
    res_ht = ht.separate_array(seg_2xn, sr, shifts=shifts, overlap=0.25)
    return list(CANONICAL_4STEM_ORDER), {
        k: res_ht[k] for k in CANONICAL_4STEM_ORDER
    }


def separate_track_progressive(
    file_path: str,
    temp_root: str,
    preset: str = "fast_4stem",
    job_id: str = "",
    progressive: bool = True,
    chunk_sec: float = 10.0,
    use_residual: bool = True,
    shifts: int = 0,
    on_event: Optional[Callable[[Dict], None]] = None,
) -> Dict:
    """
    Separate an audio file into stems using UVR weights with optional progressive chunk callbacks.
    Chunk 0 is written and emitted immediately so C# StudioAudioPlayer can begin 0 ms Stem playback
    within ~1.5-2.5s while the remaining chunks process in the background!
    """
    t_start = time.perf_counter()
    job_id = job_id or uuid.uuid4().hex[:12]
    abs_path = os.path.abspath(file_path)
    if not os.path.isfile(abs_path):
        raise FileNotFoundError(f"Không tìm thấy file âm thanh: {abs_path}")

    def emit(payload: Dict) -> None:
        if on_event is not None:
            try:
                on_event(payload)
            except Exception:
                pass

    emit({
        "type": "status",
        "job_id": job_id,
        "progress": 0.03,
        "stage": "LOADING",
        "message": f"Đang nạp âm thanh & nhận diện BPM: {os.path.basename(abs_path)}",
    })

    audio, sr = _load_stereo_audio(abs_path)
    total_frames = audio.shape[1]
    duration_sec = total_frames / float(sr)
    bpm = _quick_estimate_bpm(audio, sr)

    slug = _safe_slug(os.path.splitext(os.path.basename(abs_path))[0])
    session_dir = os.path.join(temp_root, "stems", f"{slug}_{job_id}")
    chunks_dir = os.path.join(session_dir, "chunks")
    os.makedirs(chunks_dir, exist_ok=True)

    stem_order = list(CANONICAL_2STEM_ORDER) if preset == "vocal_2stem_hq" else list(CANONICAL_4STEM_ORDER)

    # Full-track pre-allocated buffers for final clean WAV stitch
    full_stems: Dict[str, np.ndarray] = {
        k: np.zeros((2, total_frames), dtype=np.float32) for k in stem_order
    }
    full_residual = np.zeros((2, total_frames), dtype=np.float32) if use_residual else None

    if progressive and duration_sec > max(chunk_sec * 1.15, 12.0):
        chunk_frames = max(int(6.0 * sr), int(round(chunk_sec * sr)))
        pad_frames = int(round(1.0 * sr))  # 1.0s context margin on each side avoids boundary artifacts
        total_chunks = int(np.ceil(total_frames / float(chunk_frames)))

        emit({
            "type": "status",
            "job_id": job_id,
            "progress": 0.08,
            "stage": "SEPARATING",
            "message": f"Bắt đầu tách Progressive ({total_chunks} chunks × {chunk_sec:.0f}s) trên GPU...",
            "total_chunks": total_chunks,
            "total_duration_sec": round(duration_sec, 3),
            "sample_rate": sr,
        })

        for c_idx in range(total_chunks):
            c_start = c_idx * chunk_frames
            c_end = min(total_frames, c_start + chunk_frames)
            c_len = c_end - c_start

            # Slice with symmetric context padding
            p_start = max(0, c_start - pad_frames)
            p_end = min(total_frames, c_end + pad_frames)
            left_trim = c_start - p_start
            seg = audio[:, p_start:p_end]

            _, seg_stems = _separate_segment_by_preset(seg, sr, preset=preset, shifts=shifts)

            chunk_paths: Dict[str, str] = {}
            chunk_sum = np.zeros((2, c_len), dtype=np.float32)
            for name in stem_order:
                trimmed = np.ascontiguousarray(seg_stems[name][:, left_trim : left_trim + c_len], dtype=np.float32)
                full_stems[name][:, c_start:c_end] = trimmed
                chunk_sum += trimmed
                c_path = os.path.join(chunks_dir, f"chunk_{c_idx:03d}_{name}.wav")
                sf.write(c_path, trimmed.T, sr, subtype="FLOAT")
                chunk_paths[name] = c_path

            chunk_res_path: Optional[str] = None
            if use_residual and full_residual is not None:
                res_trim = np.ascontiguousarray(audio[:, c_start:c_end] - chunk_sum, dtype=np.float32)
                full_residual[:, c_start:c_end] = res_trim
                chunk_res_path = os.path.join(chunks_dir, f"chunk_{c_idx:03d}_residual.wav")
                sf.write(chunk_res_path, res_trim.T, sr, subtype="FLOAT")

            ready_sec = c_end / float(sr)
            pct = 0.10 + 0.82 * ((c_idx + 1) / float(total_chunks))
            emit({
                "type": "chunk_ready",
                "job_id": job_id,
                "progress": round(pct, 4),
                "stage": "STREAMING",
                "message": f"Chunk {c_idx + 1}/{total_chunks} sẵn sàng ({ready_sec:.1f}s / {duration_sec:.1f}s) — Phát & Mute/Solo được ngay!",
                "chunk_index": c_idx,
                "total_chunks": total_chunks,
                "ready_duration_sec": round(ready_sec, 3),
                "total_duration_sec": round(duration_sec, 3),
                "sample_rate": sr,
                "chunk_stems": chunk_paths,
                "chunk_residual": chunk_res_path,
            })
    else:
        emit({
            "type": "status",
            "job_id": job_id,
            "progress": 0.15,
            "stage": "SEPARATING",
            "message": f"Đang tách toàn bài ({duration_sec:.1f}s) bằng {preset} trên GPU...",
            "total_chunks": 1,
            "total_duration_sec": round(duration_sec, 3),
            "sample_rate": sr,
        })
        _, res_all = _separate_segment_by_preset(audio, sr, preset=preset, shifts=shifts)
        total_sum = np.zeros((2, total_frames), dtype=np.float32)
        for name in stem_order:
            full_stems[name] = res_all[name]
            total_sum += res_all[name]
        if use_residual and full_residual is not None:
            full_residual[:] = audio - total_sum

    emit({
        "type": "status",
        "job_id": job_id,
        "progress": 0.94,
        "stage": "FINALIZING",
        "message": "Đang ghi file Stem chuẩn 32-bit Float & tính Waveform đa làn...",
    })

    stems_info: List[Dict] = []
    for name in stem_order:
        stem_wav = full_stems[name]
        out_path = os.path.join(session_dir, f"{name}.wav")
        sf.write(out_path, stem_wav.T, sr, subtype="FLOAT")
        pk_db, rms_db = _measure_peak_rms_db(stem_wav)
        stems_info.append({
            "id": name,
            "name": STEM_DISPLAY_NAMES.get(name, name.title()),
            "path": out_path,
            "peak_db": pk_db,
            "rms_db": rms_db,
            "peaks": _compute_peaks_fast(stem_wav, bins=300),
        })

    residual_path: Optional[str] = None
    if use_residual and full_residual is not None:
        residual_path = os.path.join(session_dir, "residual.wav")
        sf.write(residual_path, full_residual.T, sr, subtype="FLOAT")

    elapsed = round(time.perf_counter() - t_start, 2)
    result = {
        "job_id": job_id,
        "session_dir": session_dir,
        "source_path": abs_path,
        "preset": preset,
        "sample_rate": sr,
        "duration_sec": round(duration_sec, 3),
        "bpm": bpm,
        "elapsed_sec": elapsed,
        "stems": stems_info,
        "residual_path": residual_path,
    }

    emit({
        "type": "completed",
        "job_id": job_id,
        "progress": 1.0,
        "stage": "DONE",
        "message": f"Hoàn tất tách {len(stems_info)} stems trong {elapsed:.2f}s!",
        "result": result,
    })
    return result


def _snap_zero_crossing(mono: np.ndarray, idx: int, radius: int) -> int:
    """Snap slice boundary to nearest zero-crossing within ±radius samples to prevent click/pop."""
    n = mono.shape[0]
    lo = max(1, idx - radius)
    hi = min(n - 1, idx + radius)
    if hi <= lo:
        return max(0, min(n - 1, idx))
    seg = mono[lo:hi]
    # Sign changes
    crossings = np.where((seg[:-1] <= 0.0) & (seg[1:] > 0.0) | (seg[:-1] >= 0.0) & (seg[1:] < 0.0))[0]
    if crossings.size == 0:
        # Fallback to minimum absolute amplitude point
        return lo + int(np.argmin(np.abs(seg)))
    abs_positions = lo + crossings
    best = int(abs_positions[np.argmin(np.abs(abs_positions - idx))])
    return best


def detect_stem_slices(
    stem_path: str,
    mode: str = "transients",
    sensitivity: float = 0.55,
    min_slice_ms: float = 120.0,
    max_slices: int = 32,
    bpm: float = 0.0,
    bars_per_slice: int = 4,
    start_sec: float = 0.0,
    end_sec: float = 0.0,
) -> Dict:
    """Detect clean one-shot transients or BPM-locked bar loops on a separated stem."""
    abs_path = os.path.abspath(stem_path)
    if not os.path.isfile(abs_path):
        raise FileNotFoundError(f"Không tìm thấy file stem: {abs_path}")

    audio, sr = _load_stereo_audio(abs_path)
    total_frames = audio.shape[1]
    duration_sec = total_frames / float(sr)

    s0 = max(0.0, min(float(start_sec), duration_sec))
    s1 = duration_sec if end_sec <= s0 + 0.05 else min(float(end_sec), duration_sec)
    i0 = int(round(s0 * sr))
    i1 = int(round(s1 * sr))
    region = audio[:, i0:i1]
    mono = 0.5 * (region[0] + region[1])

    eff_bpm = float(bpm) if bpm and bpm >= 40.0 else _quick_estimate_bpm(audio, sr)
    slices: List[Dict] = []

    if mode == "bars":
        sec_per_beat = 60.0 / max(40.0, eff_bpm)
        bar_len_sec = sec_per_beat * 4.0 * max(1, int(bars_per_slice))
        cur = s0
        idx = 1
        while cur + 0.25 < s1 and len(slices) < max(1, int(max_slices)):
            nxt = min(s1, cur + bar_len_sec)
            a = int(round(cur * sr))
            b = int(round(nxt * sr))
            seg = audio[:, a:b]
            pk_db, rms_db = _measure_peak_rms_db(seg)
            if pk_db > -58.0:
                slices.append({
                    "index": idx,
                    "label": f"{bars_per_slice}-Bar Loop #{idx:02d}",
                    "start_sec": round(cur, 4),
                    "end_sec": round(nxt, 4),
                    "duration_ms": round((nxt - cur) * 1000.0, 1),
                    "peak_db": pk_db,
                    "rms_db": rms_db,
                })
                idx += 1
            cur = nxt
    else:
        # Auto Onset / Transient Slicer with zero-crossing snap
        hop = 512
        onset_env = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=hop)
        # Higher sensitivity -> lower delta threshold
        sens = float(np.clip(sensitivity, 0.05, 0.98))
        delta = float(np.interp(sens, [0.05, 0.98], [0.45, 0.04]))
        wait_frames = max(1, int(round((min_slice_ms / 1000.0) * sr / hop)))
        onset_frames = librosa.onset.onset_detect(
            onset_envelope=onset_env,
            sr=sr,
            hop_length=hop,
            backtrack=True,
            delta=delta,
            wait=wait_frames,
            units="samples",
        )

        zc_radius = max(16, int(0.004 * sr))  # ±4 ms zero-crossing search window
        cut_points: List[int] = []
        for pos in onset_frames:
            snapped = _snap_zero_crossing(mono, int(pos), zc_radius)
            if not cut_points or (snapped - cut_points[-1]) >= int((min_slice_ms / 1000.0) * sr):
                cut_points.append(snapped)

        if not cut_points:
            cut_points = [0]
        cut_points.append(region.shape[1])

        stem_tag = os.path.splitext(os.path.basename(abs_path))[0].title()
        idx = 1
        for k in range(len(cut_points) - 1):
            a_rel = cut_points[k]
            b_rel = cut_points[k + 1]
            # Cap single transient one-shot slice at 4.0s max unless user wants longer
            max_len_frames = int(4.0 * sr)
            if b_rel - a_rel > max_len_frames:
                b_rel = a_rel + max_len_frames
            seg = region[:, a_rel:b_rel]
            pk_db, rms_db = _measure_peak_rms_db(seg)
            # Skip pure silence slices
            if pk_db < -48.0:
                continue
            st = (i0 + a_rel) / float(sr)
            en = (i0 + b_rel) / float(sr)
            slices.append({
                "index": idx,
                "label": f"{stem_tag} Hit #{idx:02d}",
                "start_sec": round(st, 4),
                "end_sec": round(en, 4),
                "duration_ms": round((en - st) * 1000.0, 1),
                "peak_db": pk_db,
                "rms_db": rms_db,
            })
            idx += 1
            if len(slices) >= max(1, int(max_slices)):
                break

    return {
        "stem_path": abs_path,
        "duration_sec": round(duration_sec, 3),
        "bpm": eff_bpm,
        "slices": slices,
    }


def export_stem_samples(
    source_name: str,
    stem_label: str,
    stem_paths: List[str],
    slices: List[Dict],
    default_output_root: str,
    stem_gains_db: Optional[List[float]] = None,
    residual_path: Optional[str] = None,
    residual_gain: float = 0.0,
    output_dir: Optional[str] = None,
    fmt: str = "wav24",
    fade_ms: float = 3.0,
    normalize_peak_db: Optional[float] = None,
    bpm: float = 0.0,
) -> Dict:
    """
    Export one or more slices (from a single stem or a custom multi-stem live mix)
    with click-free cosine micro-fades into studio-grade WAV/FLAC sample files.
    """
    valid_paths = [os.path.abspath(p) for p in stem_paths if p and os.path.isfile(p)]
    if not valid_paths:
        raise FileNotFoundError("Không có file stem hợp lệ để xuất sample.")

    # Load and sum active stems with requested gains
    base_audio, sr = _load_stereo_audio(valid_paths[0])
    total_frames = base_audio.shape[1]
    mix = np.zeros((2, total_frames), dtype=np.float32)

    for i, path in enumerate(valid_paths):
        wav, s_sr = (base_audio, sr) if i == 0 else _load_stereo_audio(path)
        g_db = float(stem_gains_db[i]) if stem_gains_db and i < len(stem_gains_db) else 0.0
        lin = 0.0 if g_db <= -59.5 else 10.0 ** (g_db / 20.0)
        n = min(total_frames, wav.shape[1])
        mix[:, :n] += wav[:, :n] * lin

    if residual_path and os.path.isfile(residual_path) and abs(residual_gain) > 1e-4:
        res_wav, _ = _load_stereo_audio(residual_path)
        n = min(total_frames, res_wav.shape[1])
        mix[:, :n] += res_wav[:, :n] * float(residual_gain)

    slug_src = _safe_slug(source_name)
    slug_stem = _safe_slug(stem_label)
    bpm_tag = f"_{int(round(bpm))}bpm" if bpm and bpm >= 40.0 else ""

    target_dir = os.path.abspath(output_dir) if output_dir else os.path.join(default_output_root, "samples", slug_src)
    os.makedirs(target_dir, exist_ok=True)

    fmt_low = (fmt or "wav24").lower()
    if fmt_low == "flac":
        ext, subtype = ".flac", "PCM_24"
    elif fmt_low == "wav32f":
        ext, subtype = ".wav", "FLOAT"
    else:
        ext, subtype = ".wav", "PCM_24"

    fade_frames = max(0, int(round((max(0.0, fade_ms) / 1000.0) * sr)))
    exported: List[str] = []

    if not slices:
        slices = [{"index": 1, "label": "Full", "start_sec": 0.0, "end_sec": total_frames / float(sr)}]

    for idx, sl in enumerate(slices, start=1):
        st = max(0.0, float(sl.get("start_sec", 0.0)))
        en = float(sl.get("end_sec", total_frames / float(sr)))
        a = max(0, min(total_frames - 1, int(round(st * sr))))
        b = max(a + 1, min(total_frames, int(round(en * sr))))
        seg = mix[:, a:b].copy()

        # Apply raised-cosine micro-fade at both ends to guarantee click-free loop/one-shot edges
        f_len = min(fade_frames, seg.shape[1] // 4)
        if f_len > 2:
            t = np.linspace(0.0, np.pi, f_len, dtype=np.float32)
            fin = (0.5 * (1.0 - np.cos(t)))[None, :]
            seg[:, :f_len] *= fin
            seg[:, -f_len:] *= fin[:, ::-1]

        if normalize_peak_db is not None:
            pk = float(np.max(np.abs(seg)))
            if pk > 1e-6:
                target_lin = 10.0 ** (float(normalize_peak_db) / 20.0)
                seg *= min(target_lin / pk, 8.0)

        # Gentle clip safety for PCM output
        if subtype != "FLOAT":
            seg = np.clip(seg, -0.9999, 0.9999)

        lbl = _safe_slug(str(sl.get("label") or f"Slice_{idx:02d}"))
        fname = f"{slug_src}_{slug_stem}{bpm_tag}_{idx:02d}_{lbl}{ext}"
        out_fp = os.path.join(target_dir, fname)
        sf.write(out_fp, seg.T, sr, subtype=subtype)
        exported.append(out_fp)

    return {
        "output_dir": target_dir,
        "exported_files": exported,
        "count": len(exported),
    }

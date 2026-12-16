"""
Standardized Club & Stage Acoustic Quality Control (QC) Analyzer
for AudioSR Studio Pro.

Implements all benchmarks from:
1. `k_ho_ch_chu_n_h_a_module_club_test.md` (Club QC Benchmarks, Loudness-Matched A/B/C, AI HF Ratio)
2. `mo_hinh_khai_thac_audio_super_resolution_cho_edm_bass_music.md` (Festival/Stage PA Standards)

Features:
- Multi-slot EBU R128 loudness matching (Original A / Upscaled B / Mastered C) with <= 0.05 LU parity
- Automatic Peak Drop section locator (16-second A-B loop region for instant Drop auditioning)
- Full-band & Sub-band (<120 Hz) Phase Correlation + Mono Sub Loss (<110 Hz)
- Gain-invariant AI High-Frequency Harshness Ratio (`16-22 kHz` vs `4-10 kHz`) & Delta vs Original
- Dual Benchmark Evaluation (`club` vs `stage` / `festival`) + Actionable Warnings mapped directly
  to specific Club/Stage Speaker Presets and Diagnostic Solos
- Standardized `qc_metadata.json` export
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pyloudnorm as pyln
import scipy.signal as signal
import soundfile as sf

from edm_postprocess import (
    TARGET_SR,
    _HAS_RUST_DSP,
    _measure_true_peak_per_sample_4x,
    _rust_dsp,
    ensure_stereo_48k,
    load_audio_stereo_48k,
    measure_drop_short_term_lufs,
    measure_qc_metrics,
)


def _load_track_info_and_audio(path: str, target_sr: int = TARGET_SR) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Robust multi-format loader (WAV, FLAC, MP3, M4A, MP4, AAC, OGG, Opus).
    Tries soundfile -> Rust Symphonia -> librosa so files from Telegram/YouTube NEVER fail with LibsndfileError.
    """
    abs_p = os.path.abspath(path)
    orig_sr = target_sr
    channels = 2
    bit_depth = 16
    duration_sec = 0.0
    native_tp_dbtp: Optional[float] = None
    native_peak_db: Optional[float] = None
    audio_48k: Optional[np.ndarray] = None

    # 1. Fast path: soundfile (WAV / FLAC / AIFF / OGG)
    try:
        info = sf.info(abs_p)
        subtype = str(info.subtype or "")
        bit_depth = 24
        if "16" in subtype:
            bit_depth = 16
        elif "32" in subtype or "FLOAT" in subtype or "DOUBLE" in subtype:
            bit_depth = 32
        elif "MPEG" in subtype or "MP3" in subtype or "OPUS" in subtype or "VORBIS" in subtype:
            bit_depth = 16
        orig_sr = int(info.samplerate)
        channels = int(info.channels)
        duration_sec = float(info.duration)

        raw_native, native_sr = sf.read(abs_p, always_2d=True, dtype="float64")
        native_st = ensure_stereo_48k(raw_native, orig_sr=int(native_sr), target_sr=int(native_sr))
        native_peak_db = round(float(20.0 * math.log10(float(np.max(np.abs(native_st))) + 1e-12)), 2)
        _, max_tp_lin = _measure_true_peak_per_sample_4x(native_st, sr=int(native_sr))
        native_tp_dbtp = round(float(20.0 * math.log10(max(float(max_tp_lin), 1e-12))), 2)
        audio_48k = ensure_stereo_48k(native_st, orig_sr=int(native_sr), target_sr=target_sr)
    except Exception:
        audio_48k = None

    # 2. Fallback: Rust Symphonia native decoder (MP3, M4A, MP4, AAC, FLAC, WAV, OGG)
    if audio_48k is None and _HAS_RUST_DSP and _rust_dsp is not None:
        try:
            st_f32, dec_sr, dec_ch, dec_bps, dec_dur = _rust_dsp.decode_audio_stereo(abs_p)
            orig_sr = int(dec_sr) if dec_sr > 0 else target_sr
            channels = int(dec_ch) if dec_ch > 0 else 2
            bit_depth = int(dec_bps) if dec_bps in (8, 16, 24, 32) else 16
            duration_sec = float(dec_dur) if dec_dur > 0 else (len(st_f32) / float(orig_sr))
            native_st = np.ascontiguousarray(st_f32, dtype=np.float64)
            native_peak_db = round(float(20.0 * math.log10(float(np.max(np.abs(native_st))) + 1e-12)), 2)
            _, max_tp_lin = _measure_true_peak_per_sample_4x(native_st, sr=orig_sr)
            native_tp_dbtp = round(float(20.0 * math.log10(max(float(max_tp_lin), 1e-12))), 2)
            audio_48k = ensure_stereo_48k(native_st, orig_sr=orig_sr, target_sr=target_sr)
        except Exception:
            audio_48k = None

    # 3. Final fallback: librosa / audioread / ffmpeg
    if audio_48k is None:
        import librosa
        raw_lb, lb_sr = librosa.load(abs_p, sr=None, mono=False)
        orig_sr = int(lb_sr) if lb_sr else target_sr
        channels = 1 if raw_lb.ndim == 1 else int(raw_lb.shape[0])
        bit_depth = 16
        native_st = ensure_stereo_48k(raw_lb, orig_sr=orig_sr, target_sr=orig_sr)
        duration_sec = len(native_st) / float(max(1, orig_sr))
        native_peak_db = round(float(20.0 * math.log10(float(np.max(np.abs(native_st))) + 1e-12)), 2)
        _, max_tp_lin = _measure_true_peak_per_sample_4x(native_st, sr=orig_sr)
        native_tp_dbtp = round(float(20.0 * math.log10(max(float(max_tp_lin), 1e-12))), 2)
        audio_48k = ensure_stereo_48k(native_st, orig_sr=orig_sr, target_sr=target_sr)

    meta = {
        "file_path": abs_p,
        "file_name": os.path.basename(abs_p),
        "orig_sample_rate": int(orig_sr),
        "sample_rate": int(target_sr),
        "channels": int(channels),
        "bit_depth": int(bit_depth),
        "duration_sec": round(float(duration_sec), 3),
        "native_true_peak_dbtp": native_tp_dbtp,
        "native_peak_db": native_peak_db,
    }
    return audio_48k, meta


def _measure_integrated_lufs(stereo_48k: np.ndarray, sr: int = TARGET_SR) -> float:
    """Single-source-of-truth EBU R128 Integrated LUFS (matches measure_qc_metrics to 0.00 LU)."""
    int_lufs, _, _ = measure_drop_short_term_lufs(stereo_48k, sr=sr)
    if math.isinf(int_lufs) or math.isnan(int_lufs) or int_lufs < -70.0:
        return -70.0
    return round(float(int_lufs), 2)


def _measure_full_band_correlation(stereo_48k: np.ndarray) -> float:
    l = stereo_48k[:, 0]
    r = stereo_48k[:, 1]
    denom = float(np.sqrt(np.sum(l * l) * np.sum(r * r)))
    if denom <= 1e-12:
        return 1.0
    return round(float(np.clip(np.sum(l * r) / denom, -1.0, 1.0)), 4)


def _measure_ai_hf_ratio_db(stereo_48k: np.ndarray, sr: int = TARGET_SR) -> Tuple[float, float, float]:
    """
    Measure energy in `16-22 kHz` vs `4-10 kHz` (gain-invariant brightness/harshness ratio in dB).
    Returns `(ratio_db, band_16_22_dbfs, band_4_10_dbfs)`.
    """
    if len(stereo_48k) < 2048:
        return 0.0, -90.0, -90.0
    if _HAS_RUST_DSP and _rust_dsp is not None and hasattr(_rust_dsp, "measure_ai_hf_ratio_db"):
        r_db, hi_db, lo_db = _rust_dsp.measure_ai_hf_ratio_db(
            np.ascontiguousarray(stereo_48k, dtype=np.float64), int(sr)
        )
        return round(float(r_db), 2), round(float(hi_db), 2), round(float(lo_db), 2)
    nyq = 0.5 * sr
    hi_top = min(22000.0, nyq * 0.965)
    sos_mid_hi = signal.butter(4, [4000.0 / nyq, 10000.0 / nyq], btype="bandpass", output="sos")
    b_4_10 = signal.sosfilt(sos_mid_hi, stereo_48k, axis=0)
    rms_4_10 = float(np.sqrt(np.mean(np.square(b_4_10)) + 1e-15))
    db_4_10 = 20.0 * math.log10(rms_4_10)

    if hi_top <= 16200.0:
        return -40.0, -110.0, round(db_4_10, 2)

    sos_air = signal.butter(4, [16000.0 / nyq, hi_top / nyq], btype="bandpass", output="sos")
    b_16_22 = signal.sosfilt(sos_air, stereo_48k, axis=0)
    rms_16_22 = float(np.sqrt(np.mean(np.square(b_16_22)) + 1e-15))
    db_16_22 = 20.0 * math.log10(rms_16_22)

    ratio_db = db_16_22 - db_4_10
    return round(ratio_db, 2), round(db_16_22, 2), round(db_4_10, 2)


def _locate_peak_drop_window(stereo_48k: np.ndarray, sr: int = TARGET_SR, loop_len_sec: float = 16.0) -> Dict[str, float]:
    """Locate the highest-energy 16-second Drop section for instant 1-click A-B loop testing."""
    total_sec = len(stereo_48k) / float(sr)
    if total_sec <= loop_len_sec + 1.0:
        return {"start_sec": 0.0, "end_sec": round(total_sec, 2)}

    win = int(round(loop_len_sec * sr))
    hop = max(1, int(round(0.5 * sr)))
    mono_sq = np.mean(np.square(stereo_48k), axis=1)

    # O(N) cumulative sum sliding energy window
    csum = np.concatenate([[0.0], np.cumsum(mono_sq, dtype=np.float64)])
    starts = np.arange(0, len(stereo_48k) - win + 1, hop)
    if len(starts) == 0:
        return {"start_sec": 0.0, "end_sec": round(min(total_sec, loop_len_sec), 2)}

    energies = csum[starts + win] - csum[starts]
    best_idx = int(starts[int(np.argmax(energies))])
    start_sec = round(best_idx / float(sr), 2)
    end_sec = round(min(total_sec, start_sec + loop_len_sec), 2)
    return {"start_sec": start_sec, "end_sec": end_sec}


def _load_club_stage_presets_summary() -> List[Dict[str, Any]]:
    repo_root = Path(__file__).resolve().parent.parent
    manifest_path = repo_root / "assets" / "ir" / "presets.json"
    if not manifest_path.is_file():
        return []
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("presets", [])
    except Exception:
        return []


def evaluate_club_stage_benchmarks(
    metrics: Dict[str, Any],
    profile: str = "club",
) -> Tuple[str, int, List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Evaluate measured metrics against either:
    - `club`: Indoor Club Sound System Benchmark (`k_ho_ch_chu_n_h_a_module_club_test.md`)
    - `stage`: Festival / Mainstage Line-Array Benchmark (`mo_hinh_khai_thac...md`)

    Returns `(verdict, score_0_to_100, rows, warnings)`.
    """
    is_stage = str(profile or "club").lower() in ("stage", "festival")

    int_lufs = float(metrics["integrated_lufs"])
    drop_lufs = float(metrics["drop_short_term_lufs"])
    tp_dbtp = float(metrics["true_peak_dbtp"])
    crest_tp_lufs = float(metrics["crest_tp_vs_lufs_db"])
    drop_crest = float(metrics["drop_crest_factor_db"])
    corr_full = float(metrics["phase_correlation_full"])
    corr_sub = float(metrics["phase_correlation_sub"])
    mono_loss = float(metrics["mono_sub_loss_db"])
    hf_ratio = float(metrics["ai_hf_ratio_db"])
    hf_delta = metrics.get("ai_hf_delta_vs_orig_db")
    ultra_db = float(metrics["ultrasonic_22k_dbfs"])

    rows: List[Dict[str, Any]] = []
    warnings: List[Dict[str, Any]] = []
    penalties = 0

    # 1. Integrated Loudness
    if not is_stage:
        # Club standard: -8.0 to -6.0 LUFS (warn > -5.5 or < -9.5)
        if -8.3 <= int_lufs <= -5.6:
            st1 = "PASS"
        elif -10.5 <= int_lufs <= -5.0:
            st1 = "WARN"
            penalties += 10
        else:
            st1 = "FAIL" if int_lufs > -5.0 else "WARN"
            penalties += 18 if int_lufs > -5.0 else 12
        rows.append({
            "id": "integrated_lufs",
            "metric": "Integrated Loudness",
            "measured": f"{int_lufs:+.2f} LUFS",
            "target": "-8.0 .. -6.0 LUFS",
            "status": st1,
        })
        if int_lufs > -5.5:
            warnings.append({
                "code": "OVER_COMPRESSED_CLUB",
                "severity": "warning" if int_lufs <= -5.0 else "critical",
                "message": f"Độ lớn tổng ({int_lufs:.1f} LUFS) vượt ngưỡng an toàn Club (-5.5 LUFS), dễ gây bệt tiếng trên dàn PA.",
                "recommended_preset_id": "stage_foh",
                "recommended_solo": "full",
            })
    else:
        # Stage / Festival standard: -6.8 to -4.5 LUFS
        if -7.0 <= int_lufs <= -4.4:
            st1 = "PASS"
        elif -9.0 <= int_lufs <= -3.9:
            st1 = "WARN"
            penalties += 10
        else:
            st1 = "WARN"
            penalties += 15
        rows.append({
            "id": "integrated_lufs",
            "metric": "Integrated Loudness",
            "measured": f"{int_lufs:+.2f} LUFS",
            "target": "-6.5 .. -4.5 LUFS",
            "status": st1,
        })

    # 2. Drop Short-Term Loudness (3s)
    drop_target = "-7.5 .. -5.5 LUFS" if not is_stage else "-5.8 .. -4.4 LUFS"
    drop_ok = (-7.8 <= drop_lufs <= -5.2) if not is_stage else (-6.2 <= drop_lufs <= -4.2)
    st2 = "PASS" if drop_ok else "WARN"
    if not drop_ok:
        penalties += 8
    rows.append({
        "id": "drop_short_term_lufs",
        "metric": "Drop Short-Term (3s)",
        "measured": f"{drop_lufs:+.2f} LUFS",
        "target": drop_target,
        "status": st2,
    })

    # 3. True Peak (4x Oversampled)
    if tp_dbtp <= -0.28:
        st3 = "PASS"
    elif tp_dbtp <= 0.05:
        st3 = "WARN"
        penalties += 12
        warnings.append({
            "code": "TRUE_PEAK_HEADROOM_LOW",
            "severity": "warning",
            "message": f"True Peak ({tp_dbtp:+.2f} dBTP) vượt trần an toàn -0.30 dBTP, có nguy cơ méo DAC trên CDJ-3000 / PA DSP.",
            "recommended_preset_id": "stage_foh",
            "recommended_solo": "full",
        })
    else:
        st3 = "FAIL"
        penalties += 22
        warnings.append({
            "code": "TRUE_PEAK_CLIPPING",
            "severity": "critical",
            "message": f"True Peak ({tp_dbtp:+.2f} dBTP) bị clip inter-sample! Sẽ kích hoạt Limiter bảo vệ của dàn loa sự kiện.",
            "recommended_preset_id": "stage_foh",
            "recommended_solo": "full",
        })
    rows.append({
        "id": "true_peak_dbtp",
        "metric": "True Peak (4x OS)",
        "measured": f"{tp_dbtp:+.2f} dBTP",
        "target": "-1.0 .. -0.3 dBTP" if not is_stage else "≤ -0.30 dBTP",
        "status": st3,
    })

    # 4. Crest Factor / Dynamic Punch
    if not is_stage:
        # Club benchmark: TruePeak - IntegratedLUFS in 6.0 - 9.5 dB
        if 5.6 <= crest_tp_lufs <= 10.5:
            st4 = "PASS"
        elif 4.5 <= crest_tp_lufs <= 13.0:
            st4 = "WARN"
            penalties += 8
        else:
            st4 = "FAIL" if crest_tp_lufs < 4.5 else "WARN"
            penalties += 16 if crest_tp_lufs < 4.5 else 8
        if crest_tp_lufs < 5.2:
            warnings.append({
                "code": "LOW_CREST_PUNCH_LOSS",
                "severity": "warning",
                "message": f"Độ động Crest Factor ({crest_tp_lufs:.1f} dB) thấp hơn chuẩn Club (6–9 dB), tiếng Kick dễ mất lực đấm (punch).",
                "recommended_preset_id": "club_floor",
                "recommended_solo": "kick_sub",
            })
        rows.append({
            "id": "crest_factor",
            "metric": "Crest Factor (TP–LUFS)",
            "measured": f"{crest_tp_lufs:.2f} dB",
            "target": "6.0 .. 9.0 dB",
            "status": st4,
        })
    else:
        # Festival / Stage Drop Crest Factor: 4.5 - 6.5 dB (warn < 4.0 ear fatigue)
        if 4.4 <= drop_crest <= 6.8:
            st4 = "PASS"
        elif 3.8 <= drop_crest <= 8.5:
            st4 = "WARN"
            penalties += 8
        else:
            st4 = "FAIL" if drop_crest < 3.8 else "WARN"
            penalties += 16 if drop_crest < 3.8 else 8
        if drop_crest < 4.0:
            warnings.append({
                "code": "STAGE_EAR_FATIGUE_CREST",
                "severity": "critical",
                "message": f"Drop Crest Factor ({drop_crest:.2f} dB < 4.0 dB) bị nén quá phẳng, gây mỏi tai (ear fatigue) ở công suất lớn.",
                "recommended_preset_id": "stage_foh",
                "recommended_solo": "full",
            })
        rows.append({
            "id": "crest_factor",
            "metric": "Drop Crest Factor",
            "measured": f"{drop_crest:.2f} dB",
            "target": "4.8 .. 5.5 dB",
            "status": st4,
        })

    # 5. Sub-Bass Phase Correlation (< 120 Hz)
    sub_min = 0.85 if not is_stage else 0.75
    if corr_sub >= sub_min:
        st5 = "PASS"
    elif corr_sub >= 0.60:
        st5 = "WARN"
        penalties += 14
        warnings.append({
            "code": "SUB_PHASE_WIDE",
            "severity": "warning",
            "message": f"Tương quan pha dải Sub <120Hz ({corr_sub:+.2f}) thấp hơn chuẩn (+{sub_min:.2f}), dễ hụt lực trên Cardioid/Mono Sub.",
            "recommended_preset_id": "club_floor" if not is_stage else "stage_foh",
            "recommended_solo": "sub_150",
        })
    else:
        st5 = "FAIL"
        penalties += 25
        warnings.append({
            "code": "SUB_PHASE_CANCELLATION",
            "severity": "critical",
            "message": f"Nguy hiểm: Pha dải trầm <120Hz ({corr_sub:+.2f}) bị lệch nặng! Sẽ triệt tiêu bass khi gộp Mono tại Club/Stage.",
            "recommended_preset_id": "stage_foh",
            "recommended_solo": "mono",
        })
    rows.append({
        "id": "sub_phase_corr",
        "metric": "Sub Phase (<120 Hz)",
        "measured": f"{corr_sub:+.3f}",
        "target": f"≥ +{sub_min:.2f} Mono Safe",
        "status": st5,
    })

    # 6. Full-Band Phase & Mono Sub Loss
    if corr_full >= 0.50 and mono_loss <= 0.50:
        st6 = "PASS"
    elif corr_full >= 0.25 and mono_loss <= 1.0:
        st6 = "WARN"
        penalties += 10
        warnings.append({
            "code": "MONO_COMPAT_LOSS",
            "severity": "warning",
            "message": f"Tương quan toàn dải ({corr_full:+.2f}) hoặc suy hao Sub Mono ({mono_loss:.2f} dB) vượt ngưỡng 0.50 dB.",
            "recommended_preset_id": "club_floor",
            "recommended_solo": "mono",
        })
    else:
        st6 = "FAIL"
        penalties += 20
        warnings.append({
            "code": "SEVERE_MONO_LOSS",
            "severity": "critical",
            "message": f"Sụt năng lượng nghiêm trọng khi gộp Mono (Sub loss {mono_loss:.2f} dB | Corr {corr_full:+.2f}).",
            "recommended_preset_id": "club_floor",
            "recommended_solo": "mono",
        })
    rows.append({
        "id": "mono_compliance",
        "metric": "Full Phase / Mono Loss",
        "measured": f"{corr_full:+.2f}  |  -{mono_loss:.2f} dB",
        "target": "> +0.50  |  ≤ 0.50 dB",
        "status": st6,
    })

    # 7. AI High-Freq Ratio (16-22 kHz vs 4-10 kHz)
    hf_limit_delta = 3.2 if not is_stage else 3.6
    if hf_delta is not None:
        hf_d = float(hf_delta)
        hf_meas = f"{hf_ratio:+.1f} dB ({hf_d:+.1f} dB vs Orig)"
        if hf_d <= hf_limit_delta and hf_ratio <= -6.0:
            st7 = "PASS"
        elif hf_d <= hf_limit_delta + 2.5 and hf_ratio <= -3.0:
            st7 = "WARN"
            penalties += 12
            warnings.append({
                "code": "AI_HF_HARSHNESS",
                "severity": "warning",
                "message": f"Tỷ lệ dải cao 16–22kHz tăng {hf_d:+.1f} dB sau AI Upscale, nên kiểm tra độ gắt trên dàn Line Array FOH.",
                "recommended_preset_id": "stage_foh",
                "recommended_solo": "harshness",
            })
        else:
            st7 = "FAIL"
            penalties += 20
            warnings.append({
                "code": "AI_HF_METALLIC_EXCESS",
                "severity": "critical",
                "message": f"Dải 16–22kHz quá gắt ({hf_d:+.1f} dB so với gốc)! Dễ gây chói tai trên tweeter kèn nén High-SPL.",
                "recommended_preset_id": "stage_foh",
                "recommended_solo": "harshness",
            })
    else:
        hf_meas = f"{hf_ratio:+.1f} dB (16-22k / 4-10k)"
        if hf_ratio <= -7.0:
            st7 = "PASS"
        elif hf_ratio <= -3.5:
            st7 = "WARN"
            penalties += 10
            warnings.append({
                "code": "HF_BRIGHTNESS_HIGH",
                "severity": "warning",
                "message": f"Mật độ năng lượng 16–22kHz khá cao ({hf_ratio:+.1f} dB so với 4–10kHz), nên kiểm tra trên preset Festival FOH.",
                "recommended_preset_id": "stage_foh",
                "recommended_solo": "harshness",
            })
        else:
            st7 = "FAIL"
            penalties += 18
    rows.append({
        "id": "ai_hf_ratio",
        "metric": "AI High-Freq Ratio",
        "measured": hf_meas,
        "target": f"Δ ≤ +{hf_limit_delta:.1f} dB  |  ≤ -7 dB",
        "status": st7,
    })

    # 8. Ultrasonic Headroom (> 22 kHz)
    if ultra_db <= -52.0:
        st8 = "PASS"
    elif ultra_db <= -42.0:
        st8 = "WARN"
        penalties += 6
    else:
        st8 = "FAIL"
        penalties += 12
        warnings.append({
            "code": "ULTRASONIC_LEAK",
            "severity": "warning",
            "message": f"Phát hiện năng lượng cận siêu âm >22kHz ({ultra_db:.1f} dBFS) làm ăn bớt headroom của PA Limiter.",
            "recommended_preset_id": "stage_foh",
            "recommended_solo": "harshness",
        })
    rows.append({
        "id": "ultrasonic_22k",
        "metric": "Ultrasonic (>22 kHz)",
        "measured": f"{ultra_db:.1f} dBFS",
        "target": "≤ -55.0 dBFS Clean",
        "status": st8,
    })

    score = max(0, min(100, 100 - penalties))
    has_fail = any(r["status"] == "FAIL" for r in rows)
    has_warn = any(r["status"] == "WARN" for r in rows)
    if has_fail:
        verdict = "NEEDS FIX"
    elif has_warn:
        verdict = "CAUTION"
    else:
        verdict = "CLUB READY" if not is_stage else "STAGE READY"

    return verdict, score, rows, warnings


def analyze_club_stage_qc(
    original_path: Optional[str] = None,
    upscaled_path: Optional[str] = None,
    mastered_path: Optional[str] = None,
    benchmark_profile: str = "club",
    save_json_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Run full Club & Stage QC scan across available A / B / C tracks, calculate
    exact Loudness-Matched Auto-Gain offsets, locate Peak Drop loop region,
    evaluate both Club and Stage scorecards, and optionally save `qc_metadata.json`.
    """
    orig_audio: Optional[np.ndarray] = None
    up_audio: Optional[np.ndarray] = None
    mast_audio: Optional[np.ndarray] = None

    track_infos: Dict[str, Any] = {}
    lufs_map: Dict[str, float] = {}

    if original_path and os.path.isfile(original_path):
        orig_audio, info_a = _load_track_info_and_audio(original_path)
        track_infos["original"] = info_a
        lufs_map["A"] = _measure_integrated_lufs(orig_audio)

    if upscaled_path and os.path.isfile(upscaled_path):
        up_audio, info_b = _load_track_info_and_audio(upscaled_path)
        track_infos["upscaled"] = info_b
        lufs_map["B"] = _measure_integrated_lufs(up_audio)

    if mastered_path and os.path.isfile(mastered_path):
        mast_audio, info_c = _load_track_info_and_audio(mastered_path)
        track_infos["mastered"] = info_c
        lufs_map["C"] = _measure_integrated_lufs(mast_audio)

    if not lufs_map:
        raise FileNotFoundError("Cần ít nhất 1 file âm thanh hợp lệ (Original, Upscaled hoặc Mastered) để phân tích Club/Stage QC.")

    # Pick primary audited signal: Mastered (C) > Upscaled (B) > Original (A)
    if mast_audio is not None:
        primary_slot = "C"
        primary_audio = mast_audio
        primary_info = track_infos["mastered"]
    elif up_audio is not None:
        primary_slot = "B"
        primary_audio = up_audio
        primary_info = track_infos["upscaled"]
    else:
        primary_slot = "A"
        primary_audio = orig_audio  # type: ignore[assignment]
        primary_info = track_infos["original"]

    # Reference loudness for Loudness-Matched A/B/C = quietest non-silent loaded slot (never boosts above 0 dBFS!)
    valid_lufs = [v for v in lufs_map.values() if v > -65.0]
    ref_lufs = min(valid_lufs) if valid_lufs else -14.0

    def _calc_comp_db(slot_key: str) -> float:
        if slot_key not in lufs_map or lufs_map[slot_key] <= -65.0:
            return 0.0
        # Always attenuate louder tracks down to `ref_lufs` (<= 0.0 dB -> guaranteed zero clipping!)
        return round(min(0.0, ref_lufs - lufs_map[slot_key]), 2)

    gain_a_db = _calc_comp_db("A")
    gain_b_db = _calc_comp_db("B")
    gain_c_db = _calc_comp_db("C")

    orig_lufs = lufs_map.get("A")
    up_lufs = lufs_map.get("B")
    mast_lufs = lufs_map.get("C")
    ab_comp_db = (
        round(orig_lufs - mast_lufs, 2)
        if (orig_lufs is not None and mast_lufs is not None)
        else (gain_c_db if primary_slot == "C" else gain_b_db)
    )

    def _measure_slot_full(
        slot_key: str,
        audio_48k: np.ndarray,
        info_dict: Dict[str, Any],
        ref_orig_audio: Optional[np.ndarray] = None,
        orig_hf_ratio: Optional[float] = None,
    ) -> Dict[str, Any]:
        qc = measure_qc_metrics(audio_48k, sr=TARGET_SR, orig_audio=ref_orig_audio)
        c_full = _measure_full_band_correlation(audio_48k)
        h_ratio, h_16_22, h_4_10 = _measure_ai_hf_ratio_db(audio_48k, TARGET_SR)
        h_delta = round(h_ratio - orig_hf_ratio, 2) if orig_hf_ratio is not None else None
        i_lufs = float(qc["integrated_lufs"])
        tp = (
            float(info_dict["native_true_peak_dbtp"])
            if info_dict.get("native_true_peak_dbtp") is not None
            else float(qc["true_peak_dbtp"])
        )
        pk = (
            float(info_dict["native_peak_db"])
            if info_dict.get("native_peak_db") is not None
            else float(qc["peak_amplitude_db"])
        )
        return {
            "evaluated_slot": slot_key,
            "file_name": info_dict["file_name"],
            "sample_rate": int(info_dict["orig_sample_rate"]),
            "bit_depth": int(info_dict["bit_depth"]),
            "channels": int(info_dict["channels"]),
            "duration_sec": float(info_dict["duration_sec"]),
            "integrated_lufs": i_lufs,
            "drop_short_term_lufs": float(qc["drop_short_term_lufs"]),
            "true_peak_dbtp": tp,
            "peak_amplitude_db": pk,
            "clipped_samples_l": int(qc["clipped_samples_l"]),
            "clipped_samples_r": int(qc["clipped_samples_r"]),
            "crest_tp_vs_lufs_db": round(tp - i_lufs, 2),
            "audition_drop_crest_db": round(float(qc["crest_factor_db"]), 2),
            "drop_crest_factor_db": round(float(qc["crest_factor_db"]) + 3.0103, 2),
            "dc_offset_l_pct": round(float(qc.get("dc_offset_l_pct", 0.0)), 3),
            "dc_offset_r_pct": round(float(qc.get("dc_offset_r_pct", 0.0)), 3),
            "avg_rms_l_db": round(float(qc.get("avg_rms_l_db", 0.0)), 2),
            "avg_rms_r_db": round(float(qc.get("avg_rms_r_db", 0.0)), 2),
            "lr_rms_diff_db": round(float(qc.get("lr_rms_diff_db", 0.0)), 2),
            "dr_used_l_db": round(float(qc.get("dr_used_l_db", 0.0)), 2),
            "dr_used_r_db": round(float(qc.get("dr_used_r_db", 0.0)), 2),
            "lr_dr_diff_db": round(float(qc.get("lr_dr_diff_db", 0.0)), 2),
            "phase_correlation_full": c_full,
            "phase_correlation_sub": float(qc["sub_phase_correlation"]),
            "mono_sub_loss_db": float(qc["mono_sub_loss_db"]),
            "low_end_phase_lock": float(qc["low_end_phase_lock"]),
            "ai_hf_ratio_db": h_ratio,
            "orig_ai_hf_ratio_db": orig_hf_ratio,
            "ai_hf_delta_vs_orig_db": h_delta,
            "band_4_10_dbfs": h_4_10,
            "band_16_22_dbfs": h_16_22,
            "ultrasonic_22k_dbfs": float(qc["ultrasonic_22k_dbfs"]),
            "output_ceiling_khz": float(qc["output_ceiling_khz"]),
            "orig_ceiling_khz": qc.get("orig_ceiling_khz"),
        }

    # Measure raw metrics for EVERY loaded slot (A, B, C) directly!
    per_slot_metrics: Dict[str, Dict[str, Any]] = {}
    orig_hf_ratio_db: Optional[float] = None
    if orig_audio is not None:
        per_slot_metrics["A"] = _measure_slot_full("A", orig_audio, track_infos["original"])
        orig_hf_ratio_db = float(per_slot_metrics["A"]["ai_hf_ratio_db"])
    if up_audio is not None:
        per_slot_metrics["B"] = _measure_slot_full("B", up_audio, track_infos["upscaled"], orig_audio, orig_hf_ratio_db)
    if mast_audio is not None:
        per_slot_metrics["C"] = _measure_slot_full("C", mast_audio, track_infos["mastered"], orig_audio, orig_hf_ratio_db)

    metrics = per_slot_metrics[primary_slot]
    tp_primary = float(metrics["true_peak_dbtp"])
    drop_loop = _locate_peak_drop_window(primary_audio, TARGET_SR, loop_len_sec=16.0)

    # Pick File 1 (left column) & File 2 (right column) for direct side-by-side raw telemetry comparison:
    # Priority: A vs C -> A vs B -> B vs C -> single loaded slot
    if "A" in per_slot_metrics and "C" in per_slot_metrics:
        slot_1_key, slot_2_key = "A", "C"
    elif "A" in per_slot_metrics and "B" in per_slot_metrics:
        slot_1_key, slot_2_key = "A", "B"
    elif "B" in per_slot_metrics and "C" in per_slot_metrics:
        slot_1_key, slot_2_key = "B", "C"
    else:
        slot_1_key = primary_slot
        slot_2_key = None

    m1 = per_slot_metrics.get(slot_1_key)
    m2 = per_slot_metrics.get(slot_2_key) if slot_2_key else None

    def _slot_title(sk: Optional[str], md: Optional[Dict[str, Any]]) -> str:
        if not sk or not md:
            return "—"
        tag = {"A": "A (ORIG)", "B": "B (SR 48K)", "C": "C (MASTER)"}.get(sk, sk)
        return f"{tag}: {md['file_name']}"

    def _fmt_delta(v1: Optional[float], v2: Optional[float], unit: str, dec: int = 2) -> str:
        if v1 is None or v2 is None:
            return "—"
        d = v2 - v1
        return f"{d:+.{dec}f}{unit}"

    def _v(md: Optional[Dict[str, Any]], fn) -> str:
        return fn(md) if md is not None else "—"

    def _fmt_dur(sec: float) -> str:
        m = int(sec // 60)
        s = sec - m * 60
        return f"{m}:{s:04.1f}"

    comparison_rows: List[Dict[str, str]] = [
        {
            "id": "format",
            "metric": "Định dạng (SR / Bit)",
            "file1": _v(m1, lambda d: f"{d['sample_rate']/1000.0:.1f} kHz / {d['bit_depth']}-bit"),
            "file2": _v(m2, lambda d: f"{d['sample_rate']/1000.0:.1f} kHz / {d['bit_depth']}-bit"),
            "delta": "—" if (m1 is None or m2 is None) else (
                "Khớp" if (m1["sample_rate"] == m2["sample_rate"] and m1["bit_depth"] == m2["bit_depth"]) else "Đã đổi"
            ),
        },
        {
            "id": "duration",
            "metric": "Thời lượng (Duration)",
            "file1": _v(m1, lambda d: _fmt_dur(d["duration_sec"])),
            "file2": _v(m2, lambda d: _fmt_dur(d["duration_sec"])),
            "delta": _fmt_delta(m1["duration_sec"] if m1 else None, m2["duration_sec"] if m2 else None, "s", 1),
        },
        {
            "id": "integrated_lufs",
            "metric": "Integrated Loudness",
            "file1": _v(m1, lambda d: f"{d['integrated_lufs']:+.2f} LUFS"),
            "file2": _v(m2, lambda d: f"{d['integrated_lufs']:+.2f} LUFS"),
            "delta": _fmt_delta(m1["integrated_lufs"] if m1 else None, m2["integrated_lufs"] if m2 else None, " LU", 2),
        },
        {
            "id": "drop_short_term_lufs",
            "metric": "Drop Short-Term (3s)",
            "file1": _v(m1, lambda d: f"{d['drop_short_term_lufs']:+.2f} LUFS"),
            "file2": _v(m2, lambda d: f"{d['drop_short_term_lufs']:+.2f} LUFS"),
            "delta": _fmt_delta(m1["drop_short_term_lufs"] if m1 else None, m2["drop_short_term_lufs"] if m2 else None, " LU", 2),
        },
        {
            "id": "true_peak_dbtp",
            "metric": "True Peak (4x OS)",
            "file1": _v(m1, lambda d: f"{d['true_peak_dbtp']:+.2f} dBTP"),
            "file2": _v(m2, lambda d: f"{d['true_peak_dbtp']:+.2f} dBTP"),
            "delta": _fmt_delta(m1["true_peak_dbtp"] if m1 else None, m2["true_peak_dbtp"] if m2 else None, " dB", 2),
        },
        {
            "id": "sample_peak",
            "metric": "Sample Peak / Clips",
            "file1": _v(m1, lambda d: f"{d['peak_amplitude_db']:+.2f} dBFS ({d['clipped_samples_l']}/{d['clipped_samples_r']})"),
            "file2": _v(m2, lambda d: f"{d['peak_amplitude_db']:+.2f} dBFS ({d['clipped_samples_l']}/{d['clipped_samples_r']})"),
            "delta": _fmt_delta(m1["peak_amplitude_db"] if m1 else None, m2["peak_amplitude_db"] if m2 else None, " dB", 2),
        },
        {
            "id": "crest_tp_lufs",
            "metric": "Crest Factor (TP–LUFS)",
            "file1": _v(m1, lambda d: f"{d['crest_tp_vs_lufs_db']:.2f} dB"),
            "file2": _v(m2, lambda d: f"{d['crest_tp_vs_lufs_db']:.2f} dB"),
            "delta": _fmt_delta(m1["crest_tp_vs_lufs_db"] if m1 else None, m2["crest_tp_vs_lufs_db"] if m2 else None, " dB", 2),
        },
        {
            "id": "drop_crest",
            "metric": "Drop Crest (Peak–200ms RMS)",
            "file1": _v(m1, lambda d: f"{d['drop_crest_factor_db']:.2f} dB"),
            "file2": _v(m2, lambda d: f"{d['drop_crest_factor_db']:.2f} dB"),
            "delta": _fmt_delta(m1["drop_crest_factor_db"] if m1 else None, m2["drop_crest_factor_db"] if m2 else None, " dB", 2),
        },
        {
            "id": "dc_offset",
            "metric": "DC Offset (L / R)",
            "file1": _v(m1, lambda d: f"{d['dc_offset_l_pct']:+.2f}% / {d['dc_offset_r_pct']:+.2f}%"),
            "file2": _v(m2, lambda d: f"{d['dc_offset_l_pct']:+.2f}% / {d['dc_offset_r_pct']:+.2f}%"),
            "delta": "—" if (m1 is None or m2 is None) else (
                f"{max(abs(m2['dc_offset_l_pct']), abs(m2['dc_offset_r_pct'])) - max(abs(m1['dc_offset_l_pct']), abs(m1['dc_offset_r_pct'])):+.2f}%"
            ),
        },
        {
            "id": "lr_balance",
            "metric": "L/R Balance (ΔRMS | ΔDR)",
            "file1": _v(m1, lambda d: f"{d['lr_rms_diff_db']:.2f} dB | {d['lr_dr_diff_db']:.2f} dB"),
            "file2": _v(m2, lambda d: f"{d['lr_rms_diff_db']:.2f} dB | {d['lr_dr_diff_db']:.2f} dB"),
            "delta": _fmt_delta(m1["lr_rms_diff_db"] if m1 else None, m2["lr_rms_diff_db"] if m2 else None, " dB", 2),
        },
        {
            "id": "sub_phase_corr",
            "metric": "Sub Phase (<120 Hz)",
            "file1": _v(m1, lambda d: f"{d['phase_correlation_sub']:+.3f}"),
            "file2": _v(m2, lambda d: f"{d['phase_correlation_sub']:+.3f}"),
            "delta": _fmt_delta(m1["phase_correlation_sub"] if m1 else None, m2["phase_correlation_sub"] if m2 else None, "", 3),
        },
        {
            "id": "full_phase_mono",
            "metric": "Full Phase / Mono Loss",
            "file1": _v(m1, lambda d: f"{d['phase_correlation_full']:+.2f} | -{d['mono_sub_loss_db']:.2f} dB"),
            "file2": _v(m2, lambda d: f"{d['phase_correlation_full']:+.2f} | -{d['mono_sub_loss_db']:.2f} dB"),
            "delta": _fmt_delta(m1["phase_correlation_full"] if m1 else None, m2["phase_correlation_full"] if m2 else None, "", 2),
        },
        {
            "id": "spectral_ceiling",
            "metric": "Trần Phổ Thực (Ceiling)",
            "file1": _v(m1, lambda d: f"{d['output_ceiling_khz']:.1f} kHz"),
            "file2": _v(m2, lambda d: f"{d['output_ceiling_khz']:.1f} kHz"),
            "delta": _fmt_delta(m1["output_ceiling_khz"] if m1 else None, m2["output_ceiling_khz"] if m2 else None, " kHz", 1),
        },
        {
            "id": "ai_hf_ratio",
            "metric": "High-Freq (16–22k / 4–10k)",
            "file1": _v(m1, lambda d: f"{d['ai_hf_ratio_db']:+.1f} dB"),
            "file2": _v(m2, lambda d: f"{d['ai_hf_ratio_db']:+.1f} dB"),
            "delta": _fmt_delta(m1["ai_hf_ratio_db"] if m1 else None, m2["ai_hf_ratio_db"] if m2 else None, " dB", 1),
        },
        {
            "id": "ultrasonic_22k",
            "metric": "Ultrasonic (>22 kHz)",
            "file1": _v(m1, lambda d: f"{d['ultrasonic_22k_dbfs']:.1f} dBFS"),
            "file2": _v(m2, lambda d: f"{d['ultrasonic_22k_dbfs']:.1f} dBFS"),
            "delta": _fmt_delta(m1["ultrasonic_22k_dbfs"] if m1 else None, m2["ultrasonic_22k_dbfs"] if m2 else None, " dB", 1),
        },
    ]

    club_verdict, club_score, club_rows, club_warnings = evaluate_club_stage_benchmarks(metrics, "club")
    stage_verdict, stage_score, stage_rows, stage_warnings = evaluate_club_stage_benchmarks(metrics, "stage")

    active_prof = "stage" if str(benchmark_profile).lower() in ("stage", "festival") else "club"

    report: Dict[str, Any] = {
        "schema_version": "2.1",
        "benchmark_profile": active_prof,
        "track_info": {
            "sample_rate": primary_info["orig_sample_rate"],
            "processing_sample_rate": TARGET_SR,
            "bit_depth": primary_info["bit_depth"],
            "duration_sec": primary_info["duration_sec"],
            "primary_slot": primary_slot,
            "primary_file": primary_info["file_name"],
            "drop_loop": drop_loop,
        },
        "loudness_matching": {
            "reference_lufs": round(ref_lufs, 2),
            "original_lufs": orig_lufs,
            "upscaled_lufs": up_lufs,
            "mastered_lufs": mast_lufs,
            "gain_a_to_ref_db": gain_a_db,
            "gain_b_to_ref_db": gain_b_db,
            "gain_c_to_ref_db": gain_c_db,
            "ab_compensation_gain_db": ab_comp_db,
            "true_peak_dbtp": tp_primary,
            "phase_correlation_sub": metrics["phase_correlation_sub"],
        },
        "file_1_slot": slot_1_key,
        "file_2_slot": slot_2_key or "",
        "file_1_label": _slot_title(slot_1_key, m1),
        "file_2_label": _slot_title(slot_2_key, m2),
        "file_1_header": f"FILE {slot_1_key}" if m1 else "FILE 1",
        "file_2_header": f"FILE {slot_2_key}" if m2 else "FILE 2 (TRỐNG)",
        "comparison_rows": comparison_rows,
        "file_metrics": per_slot_metrics,
        "qc_metrics": metrics,
        "evaluations": {
            "club": {
                "verdict": club_verdict,
                "score": club_score,
                "rows": club_rows,
                "warnings": club_warnings,
            },
            "stage": {
                "verdict": stage_verdict,
                "score": stage_score,
                "rows": stage_rows,
                "warnings": stage_warnings,
            },
        },
        "verdict": stage_verdict if active_prof == "stage" else club_verdict,
        "score": stage_score if active_prof == "stage" else club_score,
        "qc_rows": stage_rows if active_prof == "stage" else club_rows,
        "qc_warnings": stage_warnings if active_prof == "stage" else club_warnings,
        "club_presets": _load_club_stage_presets_summary(),
    }

    if save_json_path:
        out_p = os.path.abspath(save_json_path)
        os.makedirs(os.path.dirname(out_p), exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as jf:
            json.dump(report, jf, indent=2, ensure_ascii=False)
        report["saved_json_path"] = out_p

    return report

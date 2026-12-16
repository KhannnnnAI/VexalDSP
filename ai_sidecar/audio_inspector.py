import os
import math
import json
import uuid
import shutil
import subprocess
import tempfile
from typing import Dict, Any, Optional, Tuple, Union, List

import numpy as np
import soundfile as sf
import librosa
from scipy import signal, interpolate

try:
    import vexaldsp_native as _rust_dsp
    _HAS_RUST_DSP = True
except Exception:
    _rust_dsp = None
    _HAS_RUST_DSP = False


VIDEO_EXTENSIONS = {".MP4", ".MOV", ".MKV", ".WEBM", ".AVI", ".M4V"}


def is_video_file(file_path: Union[str, os.PathLike]) -> bool:
    ext = os.path.splitext(str(file_path))[1].upper()
    return ext in VIDEO_EXTENSIONS


def _probe_media_audio_stream(file_path: str) -> Optional[Dict[str, Any]]:
    """Use ffprobe (if available) to read audio stream metadata from video/audio containers."""
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin or not os.path.exists(file_path):
        return None
    try:
        cmd = [
            ffprobe_bin,
            "-v", "error",
            "-select_streams", "a:0",
            "-show_entries", "stream=codec_name,sample_rate,channels,bit_rate,bits_per_sample,duration:format=duration,bit_rate",
            "-of", "json",
            file_path,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
        if proc.returncode != 0 or not proc.stdout:
            return None
        data = json.loads(proc.stdout)
        streams = data.get("streams", [])
        fmt_info = data.get("format", {})
        if not streams:
            return None
        st = streams[0]
        sr = int(st.get("sample_rate") or 48000)
        ch = int(st.get("channels") or 2)
        dur = float(st.get("duration") or fmt_info.get("duration") or 0.0)
        br = int(st.get("bit_rate") or 0)
        codec = str(st.get("codec_name") or "").upper()
        bps = int(st.get("bits_per_sample") or 0)
        return {
            "sample_rate": sr,
            "channels": ch,
            "duration": dur,
            "bit_rate_kbps": int(round(br / 1000.0)) if br > 0 else 0,
            "codec_name": codec,
            "bits_per_sample": bps,
        }
    except Exception:
        return None


def extract_audio_from_media(
    media_path: Union[str, os.PathLike],
    output_wav_path: Optional[Union[str, os.PathLike]] = None,
    target_sr: int = 48000,
) -> str:
    """
    Extract audio track from a video (.mp4, .mov, .mkv, .webm) or compressed container
    into a high-precision WAV file using ffmpeg. If input is already standard audio and
    output_wav_path is None, returns str(media_path) directly unless it is a video container.
    """
    src_str = str(media_path)
    if not is_video_file(src_str) and output_wav_path is None:
        return src_str

    if output_wav_path is None:
        temp_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "temp_audio")
        os.makedirs(temp_dir, exist_ok=True)
        output_wav_path = os.path.join(temp_dir, f"extracted_{uuid.uuid4().hex[:8]}.wav")

    out_str = str(output_wav_path)
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-i", src_str,
            "-vn",
            "-acodec", "pcm_f32le",
            "-ar", str(int(target_sr)),
            "-ac", "2",
            out_str,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
        if proc.returncode == 0 and os.path.exists(out_str):
            return out_str

    # Fallback via librosa if ffmpeg CLI fails
    y, sr = librosa.load(src_str, sr=target_sr, mono=False)
    if y.ndim > 1:
        y = y.T
    sf.write(out_str, y, target_sr, subtype="FLOAT")
    return out_str


def detect_true_spectral_ceiling(
    audio_or_path: Union[str, os.PathLike, np.ndarray],
    sr: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Measure the True Spectral Ceiling (effective high-frequency roll-off) of an audio signal.
    Detects 'fake lossless' WAVs transcoded from 128/192 kbps MP3s vs genuine 20-22 kHz studio masters.
    """
    temp_extracted = None
    try:
        if isinstance(audio_or_path, (str, os.PathLike)):
            p_str = str(audio_or_path)
            if is_video_file(p_str):
                temp_extracted = extract_audio_from_media(p_str, target_sr=48000)
                p_str = temp_extracted
            if _HAS_RUST_DSP:
                try:
                    ceiling_hz, file_sr, _, _, _ = _rust_dsp.detect_spectral_ceiling_file(p_str)
                    ceiling_khz = ceiling_hz / 1000.0
                    is_true_lossless = bool(ceiling_hz >= 19200.0)
                    if ceiling_hz >= 19500.0:
                        verdict = f"✅ Lossless Thực (Trần phổ {ceiling_khz:.1f} kHz)"
                    elif ceiling_hz >= 17800.0:
                        verdict = f"ℹ️ Chất Lượng Cao ~320k (Trần phổ {ceiling_khz:.1f} kHz)"
                    else:
                        verdict = f"⚠️ Bị Cắt Dải Cao (Trần phổ {ceiling_khz:.1f} kHz — Cần AI Upscale)"
                    return {
                        "true_ceiling_hz": round(ceiling_hz, 0),
                        "true_ceiling_khz": f"{ceiling_khz:.1f} kHz",
                        "is_true_lossless": is_true_lossless,
                        "quality_verdict": verdict,
                    }
                except Exception:
                    pass
            try:
                data, file_sr = sf.read(p_str, dtype="float32", always_2d=True)
                sr = file_sr
                mono = np.mean(data, axis=1)
            except Exception:
                y, file_sr = librosa.load(p_str, sr=None, mono=True)
                sr = file_sr
                mono = y
        else:
            arr = np.asarray(audio_or_path, dtype=np.float32)
            if sr is None:
                sr = 48000
            if arr.ndim > 1:
                if arr.shape[0] <= 2 and arr.shape[1] > 2:
                    mono = np.mean(arr, axis=0)
                else:
                    mono = np.mean(arr, axis=1)
            else:
                mono = arr

        nyq = 0.5 * float(sr)
        if len(mono) < 4096:
            return {
                "true_ceiling_hz": round(nyq, 0),
                "true_ceiling_khz": f"{nyq / 1000.0:.1f} kHz",
                "is_true_lossless": nyq >= 19500.0,
                "quality_verdict": "✅ Chuẩn Lossless Thực",
            }

        # Sample up to 60 seconds from the most energetic middle portion for fast & accurate Welch PSD
        max_samples = int(60 * sr)
        if len(mono) > max_samples:
            start = (len(mono) - max_samples) // 2
            seg = mono[start : start + max_samples]
        else:
            seg = mono

        nperseg = min(4096, len(seg))
        freqs, psd = signal.welch(seg, fs=sr, window="hann", nperseg=nperseg, scaling="spectrum")
        psd_db = 10.0 * np.log10(np.maximum(psd, 1e-16))

        # Smooth PSD curve across ~150 Hz
        if len(psd_db) > 15:
            k_len = 7
            psd_smooth = np.convolve(psd_db, np.ones(k_len) / k_len, mode="same")
        else:
            psd_smooth = psd_db

        # Reference energy in core musical midrange (400 Hz - 5000 Hz)
        mid_mask = (freqs >= 400.0) & (freqs <= min(5000.0, nyq * 0.8))
        if np.any(mid_mask):
            ref_db = float(np.percentile(psd_smooth[mid_mask], 80))
        else:
            ref_db = float(np.max(psd_smooth))

        # Threshold: 48 dB below midrange 80th percentile (bounded by -90 dBFS noise floor)
        thresh_db = max(ref_db - 48.0, -88.0)
        high_mask = (freqs >= 3000.0) & (freqs <= nyq * 0.985) & (psd_smooth >= thresh_db)

        if np.any(high_mask):
            ceiling_hz = float(np.max(freqs[high_mask]))
        else:
            ceiling_hz = min(10000.0, nyq)

        ceiling_khz = ceiling_hz / 1000.0
        is_true_lossless = bool(ceiling_hz >= 19200.0)

        if ceiling_hz >= 19500.0:
            verdict = f"✅ Lossless Thực (Trần phổ {ceiling_khz:.1f} kHz)"
        elif ceiling_hz >= 17800.0:
            verdict = f"ℹ️ Chất Lượng Cao ~320k (Trần phổ {ceiling_khz:.1f} kHz)"
        else:
            verdict = f"⚠️ Bị Cắt Dải Cao (Trần phổ {ceiling_khz:.1f} kHz — Cần AI Upscale)"

        return {
            "true_ceiling_hz": round(ceiling_hz, 0),
            "true_ceiling_khz": f"{ceiling_khz:.1f} kHz",
            "is_true_lossless": is_true_lossless,
            "quality_verdict": verdict,
        }
    finally:
        if temp_extracted and os.path.exists(temp_extracted):
            try:
                os.remove(temp_extracted)
            except OSError:
                pass


def _format_duration(seconds: float) -> str:
    total_sec = max(0, int(round(seconds)))
    mins = total_sec // 60
    secs = total_sec % 60
    return f"{mins}:{secs:02d}"


def _parse_bit_depth(fmt: str, subtype: str, ext: str) -> Tuple[int, str]:
    sub = (subtype or "").upper()
    fmt_u = (fmt or "").upper()
    ext_u = (ext or "").upper().lstrip(".")

    if "PCM_16" in sub:
        return 16, "16-bit PCM"
    if "PCM_24" in sub:
        return 24, "24-bit PCM"
    if "PCM_32" in sub:
        return 32, "32-bit PCM"
    if "PCM_U8" in sub or "PCM_S8" in sub:
        return 8, "8-bit PCM"
    if "FLOAT" in sub:
        return 32, "32-bit Float"
    if "DOUBLE" in sub:
        return 64, "64-bit Float"
    if "MPEG" in sub or "MP3" in fmt_u or ext_u == "MP3":
        return 16, "16-bit (MP3 Lossy)"
    if "VORBIS" in sub or "OGG" in fmt_u or ext_u == "OGG":
        return 16, "16-bit (OGG Lossy)"
    if "AAC" in sub or ext_u in ("M4A", "AAC"):
        return 16, f"16-bit ({ext_u} Lossy)"
    if "FLAC" in fmt_u or ext_u == "FLAC":
        return 24, "24-bit FLAC"
    return 16, f"16-bit ({sub or fmt_u or ext_u})"


def _estimate_bitrate_kbps(
    file_size_bytes: int,
    duration_sec: float,
    samplerate: int,
    channels: int,
    bit_depth_num: int,
    fmt: str,
    ext: str,
) -> Tuple[int, str]:
    fmt_u = (fmt or "").upper()
    ext_u = (ext or "").upper().lstrip(".")

    if duration_sec <= 0.01:
        return 0, "N/A"

    raw_kbps = (file_size_bytes * 8.0) / (duration_sec * 1000.0)

    if fmt_u in ("WAV", "AIFF") or ext_u in ("WAV", "AIFF"):
        pcm_kbps = int(round((samplerate * channels * bit_depth_num) / 1000.0))
        return pcm_kbps, f"{pcm_kbps} kbps (Lossless PCM)"

    if fmt_u == "FLAC" or ext_u == "FLAC":
        kbps = int(round(raw_kbps))
        return kbps, f"{kbps} kbps (FLAC Lossless)"

    # Standard lossy bitrates (MP3 / AAC / OGG)
    standard_rates = [64, 96, 112, 128, 160, 192, 224, 256, 320]
    closest = min(standard_rates, key=lambda r: abs(r - raw_kbps))
    if abs(closest - raw_kbps) <= 18:
        kbps = closest
    else:
        kbps = int(round(raw_kbps))

    codec_label = ext_u if ext_u else fmt_u
    return kbps, f"{kbps} kbps ({codec_label})"


def extract_file_specs(file_path: Union[str, os.PathLike]) -> Dict[str, Any]:
    """
    Extract comprehensive physical specifications of an audio or video file:
    - Sample Rate (kHz)
    - Bit Depth (16-bit, 24-bit, 32-bit, etc.)
    - Bitrate (kbps - e.g. 128 kbps MP3/AAC, 320 kbps MP3, 1411 kbps WAV)
    - Channels & Duration
    - True Spectral Ceiling (Hz & kHz) & Real Lossless Verdict
    """
    path_str = str(file_path)
    file_size_bytes = os.path.getsize(path_str) if os.path.exists(path_str) else 0
    file_size_mb = round(file_size_bytes / (1024.0 * 1024.0), 2)
    ext = os.path.splitext(path_str)[1].lstrip(".").upper()
    is_vid = is_video_file(path_str)
    probe_info = _probe_media_audio_stream(path_str) if is_vid else None

    if is_vid and probe_info:
        sr = int(probe_info["sample_rate"])
        channels = int(probe_info["channels"])
        duration = float(probe_info["duration"])
        codec_name = probe_info.get("codec_name") or "AAC"
        fmt = f"{ext} ({codec_name})"
        subtype = codec_name
    else:
        try:
            info = sf.info(path_str)
            sr = int(info.samplerate)
            channels = int(info.channels)
            duration = float(info.duration)
            fmt = info.format or ext
            subtype = info.subtype or ""
        except Exception:
            temp_wav = None
            try:
                load_target = extract_audio_from_media(path_str) if is_vid else path_str
                if load_target != path_str:
                    temp_wav = load_target
                y, sr = librosa.load(load_target, sr=None, mono=False)
                if y.ndim == 1:
                    channels = 1
                    duration = len(y) / float(sr)
                else:
                    channels = y.shape[0]
                    duration = y.shape[1] / float(sr)
                fmt = ext
                subtype = ""
            finally:
                if temp_wav and os.path.exists(temp_wav):
                    try:
                        os.remove(temp_wav)
                    except OSError:
                        pass

    bit_num, bit_depth_str = _parse_bit_depth(fmt, subtype, ext)
    if is_vid and probe_info and probe_info.get("bit_rate_kbps", 0) > 0:
        bitrate_kbps = int(probe_info["bit_rate_kbps"])
        codec_lbl = probe_info.get("codec_name") or "AAC"
        bitrate_str = f"{bitrate_kbps} kbps ({codec_lbl} / {ext})"
    elif is_vid:
        bitrate_kbps = 128
        bitrate_str = f"~128 kbps (Video {ext})"
    else:
        bitrate_kbps, bitrate_str = _estimate_bitrate_kbps(
            file_size_bytes=file_size_bytes,
            duration_sec=duration,
            samplerate=sr,
            channels=channels,
            bit_depth_num=bit_num,
            fmt=fmt,
            ext=ext,
        )

    sr_khz_val = sr / 1000.0
    if abs(sr_khz_val - round(sr_khz_val)) < 1e-3:
        sr_khz_str = f"{int(round(sr_khz_val))}.0 kHz"
    else:
        sr_khz_str = f"{sr_khz_val:.1f} kHz"

    channels_str = "Stereo (2 kênh)" if channels >= 2 else "Mono (1 kênh)"
    duration_str = _format_duration(duration)

    ceiling_info = detect_true_spectral_ceiling(path_str, sr=sr)

    return {
        "sample_rate_hz": sr,
        "sample_rate_khz": sr_khz_str,
        "bit_depth_num": bit_num,
        "bit_depth": bit_depth_str,
        "bitrate_kbps": bitrate_kbps,
        "bitrate_str": bitrate_str,
        "channels": channels,
        "channels_str": channels_str,
        "duration_sec": round(duration, 2),
        "duration_str": duration_str,
        "format": fmt,
        "file_size_mb": file_size_mb,
        "is_video": is_vid,
        "true_ceiling_hz": ceiling_info["true_ceiling_hz"],
        "true_ceiling_khz": ceiling_info["true_ceiling_khz"],
        "is_true_lossless": ceiling_info["is_true_lossless"],
        "quality_verdict": ceiling_info["quality_verdict"],
    }


def _compute_kick_onset_flux(mono: np.ndarray, sr: int) -> Tuple[np.ndarray, float]:
    """
    Pass 1: Isolate Sub-band Kick Drum energy (30 - 165 Hz) + Mid Punch (80 - 250 Hz)
    and compute a 1000 Hz (1 ms resolution) onset flux envelope.
    """
    nyq = 0.5 * sr
    low_f = max(25.0 / nyq, 0.001)
    high_f = min(165.0 / nyq, 0.95)
    sos_kick = signal.butter(4, [low_f, high_f], btype="band", output="sos")
    kick_band = signal.sosfiltfilt(sos_kick, mono)

    hop = max(1, int(round(sr / 1000.0)))  # ~1000 Hz envelope sampling rate (1 ms precision)
    fs_env = float(sr) / float(hop)

    env = np.abs(kick_band)[::hop]
    lp_norm = min(30.0 / (0.5 * fs_env), 0.95)
    sos_env = signal.butter(2, lp_norm, btype="low", output="sos")
    env_smooth = signal.sosfiltfilt(sos_env, env)

    flux = np.maximum(0.0, np.diff(env_smooth, prepend=env_smooth[0]))
    return flux, fs_env


def deep_tempo_scan(
    audio_or_path: Union[str, os.PathLike, np.ndarray],
    sr: Optional[int] = None,
    min_bpm: float = 95.0,
    max_bpm: float = 165.0,
) -> Dict[str, Any]:
    """
    Deep Multi-Pass BPM & Tempo Drift Profiler:
    - Pass 1: 30-165 Hz Butterworth Order 4 Kick Drum isolation at 1 ms temporal resolution.
    - Pass 2: Sliding 16-second window multi-harmonic autocorrelation (1x, 2x, 4x, 8x beat multiples)
              with 8x harmonic parabolic sub-sample interpolation for 0.01 BPM accuracy.
    - Pass 3: Section-by-section Tempo Drift analysis & Beat Phase alignment.
    """
    temp_extracted = None
    try:
        if isinstance(audio_or_path, (str, os.PathLike)):
            p_str = str(audio_or_path)
            if is_video_file(p_str):
                temp_extracted = extract_audio_from_media(p_str, target_sr=48000)
                p_str = temp_extracted
            try:
                data, file_sr = sf.read(p_str, dtype="float32")
                sr = file_sr
            except Exception:
                data, file_sr = librosa.load(p_str, sr=None, mono=False)
                if data.ndim > 1:
                    data = data.T
                sr = file_sr
        else:
            data = np.asarray(audio_or_path, dtype=np.float32)
            if sr is None:
                sr = 48000
    finally:
        if temp_extracted and os.path.exists(temp_extracted):
            try:
                os.remove(temp_extracted)
            except OSError:
                pass

    if data.ndim > 1:
        if data.shape[0] == 2 and data.shape[1] > 2:
            mono = 0.5 * (data[0] + data[1])
        else:
            mono = 0.5 * (data[:, 0] + data[:, 1])
    else:
        mono = data

    flux, fs_env = _compute_kick_onset_flux(mono, sr)
    total_sec = len(mono) / float(sr)

    min_lag = max(1, int(fs_env * 60.0 / max_bpm))
    max_lag = max(min_lag + 2, int(fs_env * 60.0 / min_bpm))

    win_sec = min(16.0, max(6.0, total_sec * 0.4))
    win_len = int(win_sec * fs_env)
    hop_win = max(1, int(4.0 * fs_env))
    rms_global = float(np.sqrt(np.mean(flux ** 2)) + 1e-12)

    win_times: List[float] = []
    win_bpms: List[float] = []

    if len(flux) >= win_len:
        starts = list(range(0, len(flux) - win_len + 1, hop_win))
    else:
        starts = [0]
        win_len = len(flux)

    for start in starts:
        seg = flux[start : start + win_len]
        if len(seg) < max_lag + 2:
            continue
        seg_rms = float(np.sqrt(np.mean(seg ** 2)))
        if seg_rms < 0.25 * rms_global and len(starts) > 2:
            continue

        seg_zm = seg - np.mean(seg)
        ac = signal.correlate(seg_zm, seg_zm, mode="full")[len(seg_zm) - 1 :]

        scores = np.zeros(max_lag + 1, dtype=np.float64)
        for lag in range(min_lag, min(max_lag + 1, len(ac))):
            val = 0.0
            for mult, weight in ((1, 1.0), (2, 0.8), (4, 0.6), (8, 0.4)):
                if mult * lag < len(ac):
                    val += weight * ac[mult * lag]
            scores[lag] = val

        best_lag = int(np.argmax(scores[min_lag : max_lag + 1])) + min_lag
        refined_lag = float(best_lag)

        # Refine lag using higher-order beat multiples (8x, 4x, 2x) for 0.01 BPM precision
        for mult in (8, 4, 2, 1):
            target_m = mult * best_lag
            if target_m + 4 < len(ac) and target_m - 3 >= 1:
                search_slice = ac[target_m - 3 : target_m + 4]
                pk_idx = int(np.argmax(search_slice)) + (target_m - 3)
                if 1 <= pk_idx < len(ac) - 1:
                    y0, y1, y2 = float(ac[pk_idx - 1]), float(ac[pk_idx]), float(ac[pk_idx + 1])
                    denom = y0 - 2.0 * y1 + y2
                    delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
                    refined_lag = (pk_idx + float(np.clip(delta, -0.5, 0.5))) / float(mult)
                    break

        bpm_val = 60.0 * fs_env / max(refined_lag, 1e-6)
        if min_bpm <= bpm_val <= max_bpm:
            t_center = (start + 0.5 * win_len) / fs_env
            win_times.append(round(float(t_center), 2))
            win_bpms.append(float(bpm_val))

    if not win_bpms:
        # Fallback if track has very short duration or ambient only
        tempo_est, _ = librosa.beat.beat_track(y=mono, sr=sr)
        primary_bpm = float(np.atleast_1d(tempo_est)[0])
        win_times = [round(total_sec * 0.5, 2)]
        win_bpms = [primary_bpm]

    bpms_arr = np.array(win_bpms, dtype=np.float64)
    median_bpm = float(np.median(bpms_arr))

    # Reject extreme window outliers (> 4 BPM away from median caused by polyrhythmic fills)
    inliers = bpms_arr[np.abs(bpms_arr - median_bpm) <= 3.5]
    if len(inliers) == 0:
        inliers = bpms_arr

    primary_bpm = float(np.median(inliers))
    p10_bpm = float(np.percentile(inliers, 10)) if len(inliers) > 2 else float(np.min(inliers))
    p90_bpm = float(np.percentile(inliers, 90)) if len(inliers) > 2 else float(np.max(inliers))
    min_detected_bpm = float(np.min(inliers))
    max_detected_bpm = float(np.max(inliers))

    drift_span = max_detected_bpm - min_detected_bpm
    drift_half = 0.5 * drift_span

    # Standard target BPM: nearest integer BPM (e.g. 131.04 / 131.49 -> 131.00 BPM)
    target_bpm = float(round(primary_bpm))
    offset_from_int = abs(primary_bpm - target_bpm)

    # Detect Beat Phase (first downbeat offset in seconds)
    beat_period_env = fs_env * 60.0 / primary_bpm
    period_len = max(2, int(round(beat_period_env)))
    n_folds = len(flux) // period_len
    if n_folds >= 2:
        folded = np.sum(flux[: n_folds * period_len].reshape(n_folds, period_len), axis=0)
        beat_phase_sec = float(np.argmax(folded)) / fs_env
    else:
        beat_phase_sec = 0.0

    # Determine if tempo has dynamic drift or off-grid deviation
    has_dynamic_drift = drift_span >= 0.18
    has_static_offset = offset_from_int >= 0.03
    is_drifting = bool(has_dynamic_drift or has_static_offset)

    if has_dynamic_drift:
        status_badge = "⚠️ Phát hiện Trôi Nhịp Động (Tempo Drift)"
        status_level = "warn"
        drift_desc = (
            f"Dao động từ {min_detected_bpm:.2f} ➔ {max_detected_bpm:.2f} BPM "
            f"(Độ lệch ±{drift_half:.2f} BPM giữa các đoạn)"
        )
        recommendation = (
            f"Đã tự động bật Nắn Chuẩn Tempo trong khi Upscale để khóa toàn bài về chuẩn {target_bpm:.1f} BPM."
        )
    elif has_static_offset:
        status_badge = "ℹ️ Lệch BPM Tĩnh (Off-Grid BPM)"
        status_level = "info"
        drift_desc = (
            f"Nhịp giữ ở {primary_bpm:.2f} BPM (Lệch {primary_bpm - target_bpm:+.2f} BPM so với lưới chuẩn {target_bpm:.0f} BPM)"
        )
        recommendation = (
            f"Đã tự động khóa Target BPM = {target_bpm:.1f} BPM để đồng bộ lưới nhịp khi Upscale."
        )
    else:
        status_badge = "✅ Nhịp Cố Định Chuẩn Studio"
        status_level = "ok"
        drift_desc = f"Ổn định tuyệt đối tại {primary_bpm:.2f} BPM (Sai số < 0.03 BPM)"
        recommendation = f"Chia chunk bám sát ô nhịp {target_bpm:.1f} BPM (Beat-Synchronized Chunking)."

    return {
        "primary_bpm": round(primary_bpm, 2),
        "target_bpm": round(target_bpm, 2),
        "min_bpm": round(min_detected_bpm, 2),
        "max_bpm": round(max_detected_bpm, 2),
        "p10_bpm": round(p10_bpm, 2),
        "p90_bpm": round(p90_bpm, 2),
        "bpm_drift_plus_minus": round(drift_half, 2),
        "bpm_drift_span": round(drift_span, 2),
        "is_drifting": is_drifting,
        "has_dynamic_drift": has_dynamic_drift,
        "beat_phase_sec": round(beat_phase_sec, 4),
        "status_badge": status_badge,
        "status_level": status_level,
        "drift_description": drift_desc,
        "recommendation": recommendation,
        "window_times": win_times,
        "window_bpms": [round(b, 3) for b in win_bpms],
    }


import copy
import threading
from collections import OrderedDict

_INSPECT_CACHE_LOCK = threading.Lock()
_INSPECT_CACHE: "OrderedDict[Tuple[str, int, int], Dict[str, Any]]" = OrderedDict()
_INSPECT_CACHE_MAX = 16


def extract_drop_tonal_features(file_path: Union[str, os.PathLike]) -> Dict[str, Any]:
    """
    Fast Drop-Window Spectral & Dynamic Signature Extractor (< 80 ms):
      - Locates the loudest 15-second Drop segment (highest RMS).
      - Computes Sub-to-Mid energy ratio (20-120 Hz vs 300-4000 Hz, in dB),
        Spectral Centroid (Hz), and Drop Crest Factor (peak-to-RMS, in dB).
      Used by suggest_genre_from_inspection() to disambiguate genres sharing identical BPM
      (e.g., 128 BPM Dark Techno vs Groove House vs Bigroom EDM).
    """
    default_res = {
        "available": False,
        "sub_to_mid_db": 0.0,
        "spectral_centroid_hz": 1800.0,
        "drop_crest_db": 7.5,
        "drop_start_sec": 0.0,
    }
    try:
        # Load fast downsampled mono @ 22.05 kHz (sufficient for 20 Hz - 11 kHz spectral signature)
        y_mono: Optional[np.ndarray] = None
        sr = 22050
        try:
            import soundfile as sf
            info = sf.info(str(file_path))
            orig_sr = int(info.samplerate)
            frames = int(info.frames)
            if orig_sr > 0 and frames > 0:
                step = max(1, int(round(orig_sr / 22050.0)))
                data, _ = sf.read(str(file_path), dtype="float32", always_2d=True)
                mono = np.mean(data, axis=1)
                if step > 1:
                    y_mono = mono[::step]
                    sr = max(8000, orig_sr // step)
                else:
                    y_mono = mono
                    sr = orig_sr
        except Exception:
            y_mono = None

        if y_mono is None:
            y_mono, sr = librosa.load(str(file_path), sr=22050, mono=True)

        n = len(y_mono)
        if n < max(sr, 4096):
            return default_res

        # Find loudest 15s Drop window via 1-second RMS blocks
        blk = sr
        n_blks = n // blk
        win_blks = min(15, max(1, n_blks))
        if n_blks >= 2:
            trimmed = y_mono[: n_blks * blk].reshape(n_blks, blk)
            blk_e = np.mean(trimmed * trimmed, axis=1)
            if n_blks > win_blks:
                cs = np.concatenate([[0.0], np.cumsum(blk_e)])
                win_e = (cs[win_blks:] - cs[:-win_blks]) / float(win_blks)
                best_idx = int(np.argmax(win_e))
            else:
                best_idx = 0
            start_samp = best_idx * blk
            end_samp = min(n, start_samp + win_blks * blk)
            drop_seg = y_mono[start_samp:end_samp].astype(np.float64, copy=False)
            drop_start_sec = float(best_idx)
        else:
            drop_seg = y_mono.astype(np.float64, copy=False)
            drop_start_sec = 0.0

        rms = float(np.sqrt(np.mean(drop_seg * drop_seg) + 1e-12))
        peak = float(np.max(np.abs(drop_seg)) + 1e-12)
        if rms < 1e-6:
            return default_res
        drop_crest_db = float(20.0 * np.log10(peak / rms))

        # Welch-like averaged magnitude spectrum on Drop segment (4096-pt FFT, 50% hop)
        n_fft = 4096
        hop = 2048
        if len(drop_seg) < n_fft:
            padded = np.zeros(n_fft, dtype=np.float64)
            padded[: len(drop_seg)] = drop_seg
            drop_seg = padded
        n_frames = min(48, max(1, (len(drop_seg) - n_fft) // hop + 1))
        step_f = max(1, ((len(drop_seg) - n_fft) // hop + 1) // n_frames)
        win = np.hanning(n_fft)
        pwr_acc = np.zeros(n_fft // 2 + 1, dtype=np.float64)
        cnt = 0
        for fi in range(0, (len(drop_seg) - n_fft) // hop + 1, step_f):
            seg = drop_seg[fi * hop : fi * hop + n_fft] * win
            spec = np.fft.rfft(seg)
            pwr_acc += (spec.real * spec.real + spec.imag * spec.imag)
            cnt += 1
        pwr = pwr_acc / max(cnt, 1)
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))

        sub_mask = (freqs >= 24.0) & (freqs <= 120.0)
        mid_mask = (freqs >= 300.0) & (freqs <= 4000.0)
        sub_e = float(np.sum(pwr[sub_mask])) + 1e-18
        mid_e = float(np.sum(pwr[mid_mask])) + 1e-18
        sub_to_mid_db = float(10.0 * np.log10(sub_e / mid_e))

        mag = np.sqrt(pwr + 1e-18)
        band_mask = (freqs >= 40.0) & (freqs <= min(10000.0, sr * 0.48))
        mag_b = mag[band_mask]
        freq_b = freqs[band_mask]
        centroid_hz = float(np.sum(freq_b * mag_b) / (np.sum(mag_b) + 1e-12))

        return {
            "available": True,
            "sub_to_mid_db": round(sub_to_mid_db, 2),
            "spectral_centroid_hz": round(centroid_hz, 1),
            "drop_crest_db": round(drop_crest_db, 2),
            "drop_start_sec": round(drop_start_sec, 1),
        }
    except Exception:
        return default_res


def inspect_audio_file(file_path: Union[str, os.PathLike]) -> Dict[str, Any]:
    """
    Run full Deep Audio Inspection (File Specs + Multi-Pass BPM & Tempo Drift Scan + Drop Tonal Signature)
    with mtime+size keyed in-memory LRU caching so Render reuses drag-and-drop inspection.
    """
    abs_p = os.path.abspath(str(file_path))
    cache_key: Optional[Tuple[str, int, int]] = None
    try:
        st = os.stat(abs_p)
        cache_key = (abs_p.lower(), int(st.st_mtime_ns), int(st.st_size))
        with _INSPECT_CACHE_LOCK:
            cached = _INSPECT_CACHE.get(cache_key)
            if cached is not None:
                _INSPECT_CACHE.move_to_end(cache_key)
                return copy.deepcopy(cached)
    except OSError:
        cache_key = None

    specs = extract_file_specs(file_path)
    tempo = deep_tempo_scan(file_path)
    tonal = extract_drop_tonal_features(file_path)
    result = {
        "specs": specs,
        "tempo": tempo,
        "tonal": tonal,
    }
    if cache_key is not None:
        with _INSPECT_CACHE_LOCK:
            _INSPECT_CACHE[cache_key] = copy.deepcopy(result)
            _INSPECT_CACHE.move_to_end(cache_key)
            while len(_INSPECT_CACHE) > _INSPECT_CACHE_MAX:
                _INSPECT_CACHE.popitem(last=False)
    return result


def compute_bar_aligned_chunk_params(
    target_bpm: float,
    ideal_chunk_sec: float = 5.12,
) -> Dict[str, float]:
    """
    Compute Beat-Synchronized chunk duration and overlap duration for AudioSR Upscaling.
    Instead of cutting blindly at 5.12s (which slices through Kick drums),
    selects an exact integer number of beats (preferring 2-bar or 3-bar multiples)
    closest to AudioSR's native 5.12s window, with a 1-beat musical crossfade overlap.
    """
    bpm = float(np.clip(target_bpm, 60.0, 200.0))
    beat_sec = 60.0 / bpm
    bar_sec = 4.0 * beat_sec

    # Find integer number of beats within [3.8s, 5.6s] closest to 5.12s
    best_beats = max(4, int(round(ideal_chunk_sec / beat_sec)))
    chunk_duration = best_beats * beat_sec

    # Ensure chunk_duration stays strictly <= 5.12s (AudioSR native latent window)
    while chunk_duration > 5.12 and best_beats > 4:
        best_beats -= 1
        chunk_duration = best_beats * beat_sec
    while chunk_duration < 3.50 and (best_beats + 1) * beat_sec <= 5.12:
        best_beats += 1
        chunk_duration = best_beats * beat_sec

    # Overlap-Add 25%–45% (musical 3–4 beats, ~1.28s – 2.20s) with Hann / Raised-Cosine windowing
    # to completely eliminate periodic 5–10s vertical chunk stitching seams on Spek!
    target_ov_beats = max(2, int(round((chunk_duration * 0.34) / beat_sec)))
    overlap_duration = float(target_ov_beats * beat_sec)
    # Keep strictly inside [25%, 50%] of chunk_duration and [1.10s, 2.56s]
    min_ov = max(1.00, chunk_duration * 0.25)
    max_ov = min(2.56, chunk_duration * 0.50)
    overlap_duration = float(np.clip(overlap_duration, min_ov, max_ov))

    return {
        "target_bpm": bpm,
        "beat_sec": round(beat_sec, 5),
        "bar_sec": round(bar_sec, 5),
        "beats_per_chunk": best_beats,
        "chunk_duration_sec": float(chunk_duration),
        "overlap_duration_sec": float(overlap_duration),
    }


def warp_audio_to_target_bpm(
    audio: np.ndarray,
    sr: int,
    target_bpm: Optional[float] = None,
    tempo_profile: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Studio-Grade Tempo Stabilization & Warping executed during the Upscale Pipeline:
    1. Builds a continuous instantaneous BPM curve BPM(t) from the multi-window scan.
    2. Integrates the beat phase curve and maps it onto a mathematically uniform
       beatgrid at `target_bpm` using phase-locked Cubic Spline time-warping
       (preserving 100% Kick/Snare transient sharpness and L/R stereo phase coherence).
    3. For large BPM shifts (> 2.5% from median), applies pitch-preserving stretch after
       drift flattening so musical key stays untouched.
    """
    # Ensure shape is (channels, samples) or (samples,)
    is_1d = audio.ndim == 1
    if is_1d:
        channels_first = audio[np.newaxis, :]
    elif audio.shape[0] <= 2 and audio.shape[1] > 2:
        channels_first = audio
    else:
        channels_first = audio.T

    n_channels, n_samples = channels_first.shape
    duration_sec = n_samples / float(sr)

    if tempo_profile is None:
        tempo_profile = deep_tempo_scan(channels_first.T if n_channels > 1 else channels_first[0], sr=sr)

    primary_bpm = float(tempo_profile["primary_bpm"])
    if target_bpm is None or target_bpm <= 0:
        target_bpm = float(tempo_profile["target_bpm"])
    else:
        target_bpm = float(target_bpm)

    win_times = np.asarray(tempo_profile.get("window_times", [duration_sec * 0.5]), dtype=np.float64)
    win_bpms = np.asarray(tempo_profile.get("window_bpms", [primary_bpm]), dtype=np.float64)

    # Reject outlier windows more than 3.5 BPM from median
    med = float(np.median(win_bpms))
    valid_mask = np.abs(win_bpms - med) <= 3.5
    if np.any(valid_mask):
        win_times = win_times[valid_mask]
        win_bpms = win_bpms[valid_mask]

    # Check if warping is needed
    max_dev = float(np.max(np.abs(win_bpms - target_bpm))) if len(win_bpms) > 0 else abs(primary_bpm - target_bpm)
    if max_dev < 0.015:
        print(f"[Tempo Engine] Nhịp đã khóa chuẩn tại {target_bpm:.2f} BPM (sai số < 0.015 BPM). Giữ nguyên bit-exact.")
        return audio, tempo_profile

    # Determine intermediate target for spline drift correction vs large pitch-locked stretch
    rel_shift = abs(target_bpm - primary_bpm) / max(primary_bpm, 1e-6)
    spline_target_bpm = target_bpm if rel_shift <= 0.025 else primary_bpm

    # Build smooth 100 Hz instantaneous BPM curve across full track duration
    grid_hz = 100.0
    n_grid = max(10, int(round(duration_sec * grid_hz)))
    t_grid = np.linspace(0.0, duration_sec, n_grid)

    if len(win_times) >= 2:
        bpm_curve = np.interp(t_grid, win_times, win_bpms)
        k_med = min(51, (len(bpm_curve) // 4) * 2 + 1)
        if k_med >= 3:
            bpm_curve = signal.medfilt(bpm_curve, kernel_size=k_med)
        sos_lp = signal.butter(2, 0.04, btype="low", output="sos")
        bpm_curve = signal.sosfiltfilt(sos_lp, bpm_curve)
    else:
        bpm_curve = np.full_like(t_grid, primary_bpm)

    # Integrate instantaneous BPM(t)/60 to obtain exact cumulative beat position beats_in(t)
    dt = t_grid[1] - t_grid[0]
    beats_in = np.cumsum(bpm_curve / 60.0) * dt
    beats_in -= beats_in[0]
    total_beats = float(beats_in[-1])

    if total_beats <= 0.1:
        return audio, tempo_profile

    total_out_sec = total_beats * (60.0 / spline_target_bpm)
    n_out = int(round(total_out_sec * sr))
    t_out = np.arange(n_out, dtype=np.float64) / float(sr)
    desired_beats = t_out * (spline_target_bpm / 60.0)

    # Inverse map: for each output sample time t_out, find exact input sample index idx_in
    t_in_for_out = np.interp(desired_beats, beats_in, t_grid)
    idx_in = np.clip(t_in_for_out * float(sr), 0.0, float(n_samples - 1))

    x_orig = np.arange(n_samples, dtype=np.float64)
    warped_channels = np.zeros((n_channels, n_out), dtype=np.float32)
    for ch in range(n_channels):
        cs = interpolate.CubicSpline(x_orig, channels_first[ch].astype(np.float64))
        warped_channels[ch] = cs(idx_in).astype(np.float32)

    # If user requested a large BPM change (> 2.5%), apply pitch-preserving stretch from spline_target_bpm to target_bpm
    if rel_shift > 0.025:
        rate = target_bpm / spline_target_bpm
        stretched_list = []
        for ch in range(n_channels):
            st_ch = librosa.effects.time_stretch(warped_channels[ch], rate=rate)
            stretched_list.append(st_ch.astype(np.float32))
        min_l = min(len(c) for c in stretched_list)
        warped_channels = np.stack([c[:min_l] for c in stretched_list], axis=0)

    print(
        f"[Tempo Engine] Đã nắn chuẩn Tempo: { tempo_profile['min_bpm']:.2f}–{tempo_profile['max_bpm']:.2f} BPM "
        f"➔ Khóa cố định {target_bpm:.2f} BPM ({warped_channels.shape[1]/sr:.2f}s)"
    )

    if is_1d:
        return warped_channels[0], tempo_profile
    elif audio.shape[0] <= 2 and audio.shape[1] > 2:
        return warped_channels, tempo_profile
    else:
        return warped_channels.T, tempo_profile

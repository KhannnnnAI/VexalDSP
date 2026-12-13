"""
Acoustic Impulse Response (IR) Synthesizer v3.0 — AudioSR Studio Pro
3 standard monitoring environments: STUDIO — STAGE — CLUB.

Design goals (anti-harshness):
- No raw Dirac early reflections: every reflection is a short, absorption-filtered diffuse
  burst, then the whole early cluster passes through a 4-stage allpass diffuser
  (removes metallic comb / flutter ringing).
- Diffuse tail synthesized in 1/3-octave power-complementary bands with per-band RT60
  (HF decays 2.5-3.5x faster than mids, like real air + audience absorption) and an explicit
  target transfer-function curve (natural HF roll-off instead of the old white/flat tail).
- Smooth 1/3-octave spectral correction (>150 Hz) so the wet path never has resonant bumps.
- IR energy normalized to sum(h^2) = 1.0 so the wet gain is predictable.
- Exact EBU R128 makeup calibration across the same Rust real-time chain
  (Speaker EQ -> Air shelf + 1st-order air LPF -> Tone trim -> Dry/Wet convolution -> Crossfeed).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pyloudnorm as pyln
import scipy.signal as signal
import soundfile as sf

SR = 48000
AIR_SHELF_HZ = 7500.0
AIR_SHELF_Q = 0.60
TONE_SHELF_HZ = 4500.0
TONE_SHELF_Q = 0.60
CROSSFEED_LPF_HZ = 700.0
CROSSFEED_ITD_S = 0.00024


# ==============================================================================
# Filter builders (exact parity with Rust `club_stage_sim.rs` / `filters.rs`)
# ==============================================================================

def design_biquad_sos(filter_type: str, freq_hz: float, q: float, gain_db: float, sr: int = SR) -> np.ndarray:
    if abs(gain_db) < 1e-4 and filter_type in ("peaking", "low_shelf", "high_shelf"):
        return np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)

    w0 = 2.0 * math.pi * float(np.clip(freq_hz / sr, 1e-4, 0.49))
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / (2.0 * max(float(q), 0.1))
    a = 10.0 ** (gain_db / 40.0)

    if filter_type == "peaking":
        b0, b1, b2 = 1.0 + alpha * a, -2.0 * cos_w0, 1.0 - alpha * a
        a0, a1, a2 = 1.0 + alpha / a, -2.0 * cos_w0, 1.0 - alpha / a
    elif filter_type == "low_shelf":
        t = 2.0 * math.sqrt(a) * alpha
        b0 = a * ((a + 1.0) - (a - 1.0) * cos_w0 + t)
        b1 = 2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w0)
        b2 = a * ((a + 1.0) - (a - 1.0) * cos_w0 - t)
        a0 = (a + 1.0) + (a - 1.0) * cos_w0 + t
        a1 = -2.0 * ((a - 1.0) + (a + 1.0) * cos_w0)
        a2 = (a + 1.0) + (a - 1.0) * cos_w0 - t
    elif filter_type == "high_shelf":
        t = 2.0 * math.sqrt(a) * alpha
        b0 = a * ((a + 1.0) + (a - 1.0) * cos_w0 + t)
        b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0)
        b2 = a * ((a + 1.0) + (a - 1.0) * cos_w0 - t)
        a0 = (a + 1.0) - (a - 1.0) * cos_w0 + t
        a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cos_w0)
        a2 = (a + 1.0) - (a - 1.0) * cos_w0 - t
    else:
        raise ValueError(f"Unsupported filter_type: {filter_type}")

    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def design_onepole_lowpass_sos(freq_hz: float, sr: int = SR) -> np.ndarray:
    """Bilinear 1st-order lowpass (6 dB/oct) — identical to Rust `onepole_lowpass_sos`."""
    k = math.tan(math.pi * float(np.clip(freq_hz / sr, 1e-4, 0.49)))
    b0 = k / (1.0 + k)
    a1 = (k - 1.0) / (k + 1.0)
    return np.array([[b0, b0, 0.0, 1.0, a1, 0.0]], dtype=np.float64)


# ==============================================================================
# IR synthesis
# ==============================================================================

_RT_ANCHORS_HZ = np.array([60.0, 200.0, 700.0, 2800.0, 8000.0, 15000.0])
_RT_KEYS = ["sub", "low", "mid", "pres", "high", "air"]


def _rt60_at(freqs: np.ndarray, rt60_bands: Dict[str, float]) -> np.ndarray:
    vals = np.array([rt60_bands[k] for k in _RT_KEYS])
    return np.interp(np.log2(np.maximum(freqs, 20.0)), np.log2(_RT_ANCHORS_HZ), vals)


def _target_curve_db(freqs: np.ndarray, tgt: Dict[str, float]) -> np.ndarray:
    """Smooth target |H(f)|^2 (dB): LF bump + soft-knee HF roll-off (dB/oct above knee)."""
    f = np.maximum(freqs, 10.0)
    x = np.log2(f / tgt["hf_knee_hz"])
    hf = -tgt["hf_slope_db_oct"] * 0.5 * (x + np.sqrt(x * x + 0.36))
    lf = tgt["lf_gain_db"] / (1.0 + (f / tgt["lf_corner_hz"]) ** 2)
    return hf + lf


def _third_octave_weights(freqs: np.ndarray, centers_log2: np.ndarray, step: float) -> List[np.ndarray]:
    """Power-complementary raised-cosine band weights on log2(f): sum_k w_k^2 == 1."""
    x = np.log2(np.maximum(freqs, 1.0))
    weights = []
    n = len(centers_log2)
    for i, c in enumerate(centers_log2):
        d = (x - c) / step
        w = np.where(np.abs(d) < 1.0, np.cos(0.5 * math.pi * d), 0.0)
        if i == 0:
            w = np.where(x <= c, 1.0, w)
        if i == n - 1:
            w = np.where(x >= c, 1.0, w)
        weights.append(w)
    return weights


def _allpass_diffuse(x: np.ndarray, delays_ms: List[float], g: float) -> np.ndarray:
    y = x.copy()
    for d_ms in delays_ms:
        d = max(1, int(round(d_ms * 1e-3 * SR)))
        b = np.zeros(d + 1)
        a = np.zeros(d + 1)
        b[0], b[d] = -g, 1.0
        a[0], a[d] = 1.0, -g
        y = signal.lfilter(b, a, y)
    return y


def _smooth_third_octave(f: np.ndarray, db: np.ndarray, fmin: float = 20.0) -> np.ndarray:
    out = np.empty_like(db)
    lf = np.log2(np.maximum(f, fmin))
    # cumulative sum trick on log axis would be faster; band counts are small enough here
    order = np.argsort(lf)
    lf_s = lf[order]
    p = 10.0 ** (db[order] / 10.0)
    cs = np.concatenate([[0.0], np.cumsum(p)])
    lo = np.searchsorted(lf_s, lf_s - 1.0 / 6.0, side="left")
    hi = np.searchsorted(lf_s, lf_s + 1.0 / 6.0, side="right")
    avg = (cs[hi] - cs[lo]) / np.maximum(hi - lo, 1)
    out[order] = 10.0 * np.log10(avg + 1e-30)
    return out


def synthesize_venue_ir(cfg: Dict[str, Any], pre_delay_ms: float) -> np.ndarray:
    rng = np.random.default_rng(int(cfg["seed"]))
    rt60_bands = cfg["rt60_bands"]
    max_rt = max(rt60_bands.values())
    dur = min(3.0, max(0.45, 1.25 * max_rt + pre_delay_ms * 1e-3 + 0.05))
    n = int(round(dur * SR))
    t = np.arange(n) / SR
    pre = pre_delay_ms * 1e-3

    # ---------------- 1. Diffuse early reflections ----------------
    er = np.zeros((n, 2))
    n_er = int(cfg["n_reflections"])
    burst_len = int(round(0.0008 * SR))
    burst_win = np.hanning(burst_len + 2)[1:-1]
    lx, ly, lz = cfg["room_dims_m"]
    for k in range(n_er):
        order = 1.0 + 0.30 * k + 0.025 * k ** 1.45
        dim = (lx, ly, lz)[k % 3]
        extra = dim * 0.13 * order / 343.0 * rng.uniform(0.85, 1.18)
        amp = (1.0 / (1.0 + 0.24 * k)) * (cfg["wall_reflectivity"] ** (0.6 + 0.10 * k))
        fc = max(2500.0, cfg["er_brightness_hz"] / (1.0 + 0.30 * k))
        sos_abs = design_onepole_lowpass_sos(fc)
        pan = rng.uniform(0.25, 0.75)
        itd = rng.uniform(-0.0005, 0.0005)
        for ch, (g_pan, off) in enumerate(((math.sqrt(1.0 - pan), 0.0), (math.sqrt(pan), itd))):
            burst = rng.standard_normal(burst_len) * burst_win
            burst = signal.sosfilt(sos_abs, burst)
            idx = int(round((pre + extra + off) * SR))
            if 0 <= idx < n - burst_len:
                er[idx:idx + burst_len, ch] += amp * g_pan * burst

    slap_ms = float(cfg.get("slapback_ms", 0.0))
    if slap_ms > 5.0:
        sos_slap = design_onepole_lowpass_sos(3500.0)
        for ch in range(2):
            c = int(round((pre + slap_ms * 1e-3) * SR)) + int(rng.integers(-60, 60))
            cl = int(0.012 * SR)
            if c + cl < n:
                cluster = rng.standard_normal(cl) * np.exp(-np.arange(cl) / (0.004 * SR))
                er[c:c + cl, ch] += float(cfg["slapback_gain"]) * signal.sosfilt(sos_slap, cluster)

    er[:, 0] = _allpass_diffuse(er[:, 0], [3.1, 5.7, 8.9, 13.3], 0.55)
    er[:, 1] = _allpass_diffuse(er[:, 1], [3.4, 6.1, 9.4, 12.7], 0.55)
    # ER window: fade out early cluster so it hands over to the tail smoothly
    er_end = pre + float(cfg["er_window_ms"]) * 1e-3
    er *= np.clip((er_end + 0.015 - t) / 0.015, 0.0, 1.0)[:, None]

    # ---------------- 2. Band-wise diffuse tail ----------------
    nfft = 1 << int(np.ceil(np.log2(n)))
    freqs = np.fft.rfftfreq(nfft, 1.0 / SR)
    step = 1.0 / 3.0
    centers = np.arange(np.log2(25.0), np.log2(20000.0) + 1e-6, step)
    weights = _third_octave_weights(freqs, centers, step)
    fc_lin = 2.0 ** centers
    rts = _rt60_at(fc_lin, rt60_bands)
    tgt_db = _target_curve_db(fc_lin, cfg["target"])

    noise_m = rng.standard_normal(nfft)
    noise_s = rng.standard_normal(nfft)
    spec_m = np.fft.rfft(noise_m)
    spec_s = np.fft.rfft(noise_s)
    onset = np.clip((t - pre) / 0.020, 0.0, 1.0) ** 1.5
    tail_on = pre + 0.004
    tail = np.zeros((n, 2))
    for w, fc, rt, tdb in zip(weights, fc_lin, rts, tgt_db):
        width = float(np.clip((fc - 60.0) / 400.0, 0.15, 1.0))  # mono-coherent sub field
        band_m = np.fft.irfft(spec_m * w, n=nfft)[:n]
        band_s = np.fft.irfft(spec_s * w, n=nfft)[:n]
        env = onset * np.exp(-6.907755 * np.maximum(0.0, t - tail_on) / rt)
        amp = math.sqrt(10.0 ** (tdb / 10.0) / rt)  # equal |H|^2 target regardless of RT60
        tail[:, 0] += amp * env * (band_m + width * band_s)
        tail[:, 1] += amp * env * (band_m - width * band_s)

    # ---------------- 3. Gentle LF room modes (club only) ----------------
    modal = np.zeros((n, 2))
    for f0, q_mode, boost_db in cfg.get("modes", []):
        a_damp = math.pi * f0 / q_mode
        amp_m = max(0.0, 10 ** (boost_db / 20.0) - 1.0) * (2.0 * a_damp / SR)
        tr = np.maximum(0.0, t - pre)
        e = onset * np.exp(-a_damp * tr)
        ph = rng.uniform(0.0, 0.3)
        modal[:, 0] += amp_m * e * np.sin(2 * math.pi * f0 * tr + ph)
        modal[:, 1] += amp_m * e * np.sin(2 * math.pi * f0 * tr + ph + rng.uniform(-0.1, 0.1))

    # Energy mix ER : tail
    e_er = float(np.sum(er ** 2)) + 1e-12
    e_tail = float(np.sum(tail ** 2)) + 1e-12
    er_frac = float(cfg["er_energy_fraction"])
    ir = er * math.sqrt(er_frac / e_er) + tail * math.sqrt((1.0 - er_frac) / e_tail)
    # Total energy is 1.0 here -> mean |H|^2 == 1, so resonator excess gain is relative to unity
    ir += modal

    # ---------------- 4. Smooth spectral correction (>150 Hz) to target ----------------
    pad = int(0.05 * SR)
    nfft2 = 1 << int(np.ceil(np.log2(n + 2 * pad)))
    f2 = np.fft.rfftfreq(nfft2, 1.0 / SR)
    target_full = _target_curve_db(f2, cfg["target"])
    for ch in range(2):
        x = np.concatenate([np.zeros(pad), ir[:, ch], np.zeros(nfft2 - n - pad)])
        X = np.fft.rfft(x)
        meas = _smooth_third_octave(f2, 20 * np.log10(np.abs(X) + 1e-20))
        ref_mask = (f2 >= 250) & (f2 <= 1000)
        meas_rel = meas - np.mean(meas[ref_mask])
        corr_db = np.clip(target_full - meas_rel, -6.0, 6.0)
        fade = np.clip((f2 - 150.0) / 150.0, 0.0, 1.0)  # leave LF modes untouched
        corr_db *= fade
        y = np.fft.irfft(X * 10 ** (corr_db / 20.0), n=nfft2)
        ir[:, ch] = y[pad:pad + n]

    # ---------------- 5. Cleanup: DC/infrasound HP, fade-out, energy normalize ----------------
    sos_hp = signal.butter(2, 22.0 / (0.5 * SR), btype="high", output="sos")
    ir = signal.sosfilt(sos_hp, ir, axis=0)
    fl = int(0.040 * SR)
    ir[-fl:] *= (0.5 * (1.0 + np.cos(np.linspace(0, math.pi, fl))))[:, None]
    ir[: max(0, int(pre * SR) - int(0.002 * SR))] = 0.0

    energy = 0.5 * float(np.sum(ir ** 2))
    ir *= 1.0 / math.sqrt(energy + 1e-20)
    return ir


# ==============================================================================
# Calibration (mirrors Rust ClubStageSimulator, pre-limiter)
# ==============================================================================

def build_calibration_signal(duration_sec: float = 8.0) -> np.ndarray:
    """EDM kick/sub + pink stereo body + 'vocal' band-limited formant noise, normalized to -9 LUFS."""
    rng = np.random.default_rng(20261210)
    n = int(round(duration_sec * SR))
    t = np.arange(n) / SR
    bp = 60.0 / 128.0
    ph = np.mod(t, bp)
    kick = 0.48 * np.exp(-ph / 0.14) * np.sin(2 * np.pi * np.cumsum(48.0 + 110.0 * np.exp(-ph / 0.022)) / SR)
    notes = np.select([t < 2.0, t < 4.0, t < 6.0], [43.65, 51.91, 58.27], default=38.89)
    sub = 0.34 * np.clip((ph - 0.045) / 0.035, 0, 1) * np.sin(2 * np.pi * np.cumsum(notes) / SR)

    freqs = np.fft.rfftfreq(n, 1.0 / SR)
    pink = 1.0 / np.sqrt(np.maximum(freqs, 40.0) / 200.0)
    pink[freqs < 115.0] *= 0.15
    pink[freqs > 20500.0] = 0.0
    body = np.stack([np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * pink, n=n) for _ in range(2)], axis=1)
    body *= 0.20 / (np.sqrt(np.mean(body ** 2)) + 1e-12)

    vocal = signal.sosfilt(signal.butter(2, [300 / (SR / 2), 4000 / (SR / 2)], btype="band", output="sos"),
                           rng.standard_normal(n))
    vocal *= 0.10 / (np.sqrt(np.mean(vocal ** 2)) + 1e-12) * (0.6 + 0.4 * np.sin(2 * np.pi * 3.0 * t) ** 2)

    sig = np.stack([kick + sub + vocal, kick + sub + vocal], axis=1) + body
    lufs = pyln.Meter(SR).integrated_loudness(sig)
    return np.clip(sig * 10 ** ((-9.0 - lufs) / 20.0), -0.95, 0.95)


def simulate_chain(x: np.ndarray, ir: np.ndarray, p: Dict[str, Any]) -> np.ndarray:
    y = x.copy()
    for b in p["speaker_eq"]:
        y = signal.sosfilt(design_biquad_sos(b["type"], b["freq_hz"], b["q"], b["gain_db"]), y, axis=0)
    if abs(p["air_shelf_db"]) > 1e-3:
        y = signal.sosfilt(design_biquad_sos("high_shelf", AIR_SHELF_HZ, AIR_SHELF_Q, p["air_shelf_db"]), y, axis=0)
    if p["air_lpf_hz"] < 0.45 * SR:
        y = signal.sosfilt(design_onepole_lowpass_sos(p["air_lpf_hz"]), y, axis=0)

    w = float(p["wet_ratio"])
    conv = np.stack([signal.fftconvolve(y[:, c], ir[:, c])[: len(y)] for c in range(2)], axis=1)
    y = (1.0 - w) * y + w * conv

    cf = float(p["crossfeed"])
    if cf > 1e-4:
        sos = design_onepole_lowpass_sos(CROSSFEED_LPF_HZ)
        d = max(1, int(round(CROSSFEED_ITD_S * SR)))
        low = signal.sosfilt(sos, y, axis=0)
        low_d = np.vstack([np.zeros((d, 2)), low[:-d]])
        l = y[:, 0] - cf * low[:, 0] + cf * low_d[:, 1]
        r = y[:, 1] - cf * low[:, 1] + cf * low_d[:, 0]
        y = np.stack([l, r], axis=1)
    return y


# ==============================================================================
# 3 Standard Monitoring Environments
# ==============================================================================

PRESET_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "id": "studio_ref",
        "category": "studio",
        "name": "Studio Reference Control Room",
        "short_name": "STUDIO",
        "subtitle": "Nearfield Reference (Genelec 8351 / ATC SCM45) • 2m",
        "description": "Phòng Master tiêu âm chuẩn: vang rất ngắn, đáp tuyến gần phẳng, dải cao mượt — soi chi tiết & cân bằng tổng thể, nghe lâu không mệt tai.",
        "ir_file": "studio/studio_ref_48k.wav",
        "rt60_sec": 0.28,
        "pre_delay_ms": 4.5,
        "wet_ratio": 0.14,
        "crossfeed": 0.15,
        "distance_m": 2.0,
        "pa_limiter_enabled": False,
        "pa_drive_db": 0.0,
        "pa_ceiling_db": -0.5,
        "speaker_eq": [
            {"type": "low_shelf", "freq_hz": 55.0, "q": 0.65, "gain_db": 0.5},
            {"type": "peaking", "freq_hz": 180.0, "q": 1.0, "gain_db": 0.0},
            {"type": "peaking", "freq_hz": 3300.0, "q": 0.85, "gain_db": -0.5},
            {"type": "high_shelf", "freq_hz": 12000.0, "q": 0.65, "gain_db": -0.6},
        ],
        "_synth": {
            "seed": 301,
            "rt60_bands": {"sub": 0.38, "low": 0.32, "mid": 0.28, "pres": 0.24, "high": 0.18, "air": 0.14},
            "room_dims_m": (7.5, 9.0, 3.6),
            "n_reflections": 18,
            "wall_reflectivity": 0.55,
            "er_brightness_hz": 12000.0,
            "er_window_ms": 30.0,
            "er_energy_fraction": 0.40,
            "target": {"hf_knee_hz": 2000.0, "hf_slope_db_oct": 1.5, "lf_gain_db": 0.0, "lf_corner_hz": 100.0},
        },
    },
    {
        "id": "stage_foh",
        "category": "stage",
        "name": "Festival Mainstage — Line Array FOH",
        "short_name": "STAGE",
        "subtitle": "L-Acoustics K1 / d&b GSL • Open-Air FOH 30m",
        "description": "Dàn Line Array ngoài trời tại bàn FOH 30m: Sub cardioid sâu & sạch, độ rộng lớn, dải cao suy hao tự nhiên theo không khí (ISO 9613) — kiểm tra độ phóng Lead/Vocal ở SPL lớn mà không chói.",
        "ir_file": "stage/stage_foh_48k.wav",
        "rt60_sec": 0.62,
        "pre_delay_ms": 24.0,
        "wet_ratio": 0.18,
        "crossfeed": 0.18,
        "distance_m": 30.0,
        "pa_limiter_enabled": False,
        "pa_drive_db": 0.0,
        "pa_ceiling_db": -0.5,
        "speaker_eq": [
            {"type": "low_shelf", "freq_hz": 60.0, "q": 0.68, "gain_db": 2.6},
            {"type": "peaking", "freq_hz": 240.0, "q": 1.2, "gain_db": -1.0},
            {"type": "peaking", "freq_hz": 3400.0, "q": 0.85, "gain_db": -0.8},
            {"type": "high_shelf", "freq_hz": 9500.0, "q": 0.65, "gain_db": -1.8},
        ],
        "_synth": {
            "seed": 302,
            "rt60_bands": {"sub": 0.80, "low": 0.70, "mid": 0.62, "pres": 0.50, "high": 0.36, "air": 0.24},
            "room_dims_m": (60.0, 90.0, 20.0),
            "n_reflections": 10,
            "wall_reflectivity": 0.35,
            "er_brightness_hz": 9000.0,
            "er_window_ms": 55.0,
            "er_energy_fraction": 0.25,
            "slapback_ms": 62.0,
            "slapback_gain": 0.20,
            "target": {"hf_knee_hz": 1500.0, "hf_slope_db_oct": 2.0, "lf_gain_db": 1.0, "lf_corner_hz": 100.0},
        },
    },
    {
        "id": "club_floor",
        "category": "club",
        "name": "Club Main Dancefloor",
        "short_name": "CLUB",
        "subtitle": "Funktion-One / Void Club Stack • Dancefloor 10m",
        "description": "Sàn nhảy Club kín có đám đông: Sub 40–80 Hz đấm ngực, vang ấm dày, dải cao được đám đông hấp thụ — kiểm tra lực Kick–Sub & độ quyện bản phối mà vẫn êm tai.",
        "ir_file": "club/club_floor_48k.wav",
        "rt60_sec": 1.05,
        "pre_delay_ms": 12.0,
        "wet_ratio": 0.24,
        "crossfeed": 0.18,
        "distance_m": 10.0,
        "pa_limiter_enabled": False,
        "pa_drive_db": 0.0,
        "pa_ceiling_db": -0.5,
        "speaker_eq": [
            {"type": "low_shelf", "freq_hz": 64.0, "q": 0.68, "gain_db": 2.9},
            {"type": "peaking", "freq_hz": 95.0, "q": 1.3, "gain_db": 0.7},
            {"type": "peaking", "freq_hz": 3400.0, "q": 0.85, "gain_db": -1.1},
            {"type": "high_shelf", "freq_hz": 10000.0, "q": 0.65, "gain_db": -2.0},
        ],
        "_synth": {
            "seed": 303,
            "rt60_bands": {"sub": 1.30, "low": 1.15, "mid": 1.05, "pres": 0.85, "high": 0.60, "air": 0.38},
            "room_dims_m": (18.0, 26.0, 6.5),
            "n_reflections": 22,
            "wall_reflectivity": 0.60,
            "er_brightness_hz": 8000.0,
            "er_window_ms": 45.0,
            "er_energy_fraction": 0.30,
            "modes": [(52.0, 4.0, 1.5), (98.0, 3.5, 1.0)],
            "target": {"hf_knee_hz": 1200.0, "hf_slope_db_oct": 2.5, "lf_gain_db": 2.0, "lf_corner_hz": 120.0},
        },
    },
]


def air_from_distance(distance_m: float) -> Tuple[float, float]:
    """(air_shelf_db, air_lpf_hz) — identical mapping used by the C# ViewModel."""
    d = float(np.clip(distance_m, 1.0, 75.0))
    return round(-min(3.5, 0.06 * d), 2), round(float(np.clip(22000.0 - 110.0 * d, 14000.0, 22000.0)), 1)


def generate_all(repo_root: Path) -> None:
    ir_root = repo_root / "assets" / "ir"
    for sub in ("studio", "stage", "club"):
        (ir_root / sub).mkdir(parents=True, exist_ok=True)

    stim_dyn = build_calibration_signal()
    meter = pyln.Meter(SR)
    ref_dyn = float(meter.integrated_loudness(stim_dyn))
    # Also include a soft-clipped -6.8 LUFS commercial master version so makeup is dead-center for both mixes & masters
    stim_hot = np.tanh(stim_dyn * (10.0 ** ((-5.6 - ref_dyn) / 20.0))) * 0.977
    ref_hot = float(meter.integrated_loudness(stim_hot))
    print(f"[Calibration] Reference stimuli: Dynamic={ref_dyn:.2f} LUFS | Hot Master={ref_hot:.2f} LUFS")

    manifest: List[Dict[str, Any]] = []
    for p in PRESET_DEFINITIONS:
        ir = synthesize_venue_ir(p["_synth"], p["pre_delay_ms"])
        wav = ir_root / p["ir_file"]
        sf.write(str(wav), ir, SR, subtype="PCM_24")
        ir_read, sr_read = sf.read(str(wav), always_2d=True, dtype="float64")

        entry = {k: v for k, v in p.items() if not k.startswith("_")}
        entry["air_shelf_db"], entry["air_lpf_hz"] = air_from_distance(p["distance_m"])
        entry["tone_trim_db"] = 0.0

        out_dyn = simulate_chain(stim_dyn, ir_read, entry)
        out_hot = simulate_chain(stim_hot, ir_read, entry)
        d_dyn = ref_dyn - float(meter.integrated_loudness(out_dyn))
        d_hot = ref_hot - float(meter.integrated_loudness(out_hot))
        makeup = round(0.5 * (d_dyn + d_hot), 2)
        post = float(meter.integrated_loudness(out_hot * 10 ** (makeup / 20.0)))
        ref_lufs = ref_hot

        entry["sample_rate"] = int(sr_read)
        entry["ir_frames"] = int(ir_read.shape[0])
        entry["ir_duration_sec"] = round(ir_read.shape[0] / float(sr_read), 3)
        entry["ir_peak_dbfs"] = round(20 * math.log10(float(np.max(np.abs(ir_read))) + 1e-12), 2)
        entry["ir_energy"] = round(0.5 * float(np.sum(ir_read ** 2)), 4)
        entry["makeup_gain_db"] = makeup
        manifest.append(entry)
        print(f"  [OK] {p['id']:11s} {entry['ir_duration_sec']:.2f}s peak {entry['ir_peak_dbfs']:+.2f} dBFS "
              f"energy {entry['ir_energy']:.3f} makeup {makeup:+.2f} dB  dLU {post - ref_lufs:+.3f}")

    data = {
        "schema_version": "3.0",
        "sample_rate": SR,
        "bit_depth": 24,
        "ir_energy_norm": 1.0,
        "air_shelf_hz": AIR_SHELF_HZ,
        "tone_shelf_hz": TONE_SHELF_HZ,
        "presets": manifest,
    }
    with open(ir_root / "presets.json", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"[Done] {len(manifest)} presets -> {ir_root / 'presets.json'}")


if __name__ == "__main__":
    generate_all(Path(__file__).resolve().parent.parent)

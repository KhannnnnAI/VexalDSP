"""
Central Genre-Specific Super-Resolution & Mastering Profiles (Single Source of Truth).

Acoustic engineering rationale:
- Dark / Hard Techno lives in 30 Hz - 18.5 kHz: pushing AI energy into 19-22 kHz wastes limiter
  headroom, softens kick/rumble punch, and causes tweeter fatigue on club PA systems.
- Melodic Techno (Afterlife/Anyma) opens gently to ~19.8 kHz for synth reverb & atmospheric air.
- House / Tech House grooves cleanly to ~20.2 kHz with more dynamic headroom (-6.0 LUFS).
- Festival EDM / Big Room / Trance leverages full supersaw/riser air up to 21.6 kHz.
- Bass Music / Dubstep / DnB extends sub down to 28 Hz, locks mono sub to 125 Hz, and strongly
  de-harshes 12-16 kHz FM growl/screech artifacts while boosting snare/hat transient snap.
- Pop / Hip-Hop / R&B preserves natural streaming dynamics (-8.0 LUFS, strict <= -0.3 dBTP).
- Vocal / Acapella cuts cleanly at 18.0 kHz (speech model, -10.0 LUFS, strict True Peak) to avoid
  artificial AI sibilance above 18 kHz.
"""

from typing import Any, Dict, List, Optional, Tuple

DEFAULT_GENRE_ID = "melodic_techno"

GENRE_PROFILES: Dict[str, Dict[str, Any]] = {
    "techno_dark": {
        "id": "techno_dark",
        "name": "Techno / Hard Techno",
        "short_name": "Techno / Hard",
        "badge": "18.5 kHz • DARK CLUB",
        "tagline": "Cắt sạch > 18.5 kHz, dồn trọn headroom cho Kick/Rumble & 909 hats sắc tối.",
        "description": (
            "Tối ưu Hard Techno, Industrial, Minimal & Peak-Time Techno: cắt LPF mượt tại 18.5 kHz "
            "(tránh lãng phí headroom trên 19-22 kHz), khóa Mono Sub tới 120 Hz, gọt gắt ride/hat 13.5 kHz."
        ),
        "high_lpf_cutoff": 18500.0,
        "air_slope_db": -7.0,
        "deharsh_db": -2.0,
        "transient_boost": 0.22,
        "mid_hpf": 22.0,
        "side_hpf": 130.0,
        "target_lufs": -8.5,
        "true_peak_mode": "strict_true_peak",
        "mastering_standard": "club",
        "guidance_scale": 1.9,
        "ddim_steps": 30,
        "model_name": "basic",
        "max_input_cutoff_hz": 14800.0,
        "accent": "rose",
    },
    "melodic_techno": {
        "id": "melodic_techno",
        "name": "Melodic Techno / Afterlife",
        "short_name": "Melodic Techno",
        "badge": "19.5 kHz • CLUB DJ",
        "tagline": "Chuẩn Club/DJ (-8.5 LUFS • ≤ -1.0 dBTP • 48k/24b), LPF 19.5 kHz 12dB/oct & Sub Mono <130 Hz.",
        "description": (
            "Chuẩn Anyma / Tale Of Us / Afterlife (Club DJ Standard): 48 kHz / 24-bit WAV, "
            "HPF 22 Hz (0.00% DC), gom tâm Sub <130 Hz, LPF mượt 12 dB/oct @ 19.5 kHz, "
            "Dynamic Mid De-Resonance + Tube Exciter 3–12 kHz, -8.5 LUFS & True Peak ≤ -1.0 dBTP."
        ),
        "high_lpf_cutoff": 19500.0,
        "air_slope_db": -5.2,
        "deharsh_db": -1.6,
        "transient_boost": 0.18,
        "mid_hpf": 22.0,
        "side_hpf": 130.0,
        "target_lufs": -8.5,
        "true_peak_mode": "strict_true_peak",
        "mastering_standard": "club",
        "guidance_scale": 2.1,
        "ddim_steps": 30,
        "model_name": "basic",
        "max_input_cutoff_hz": 15200.0,
        "accent": "cyan",
    },
    "house_groove": {
        "id": "house_groove",
        "name": "House / Tech House / Deep",
        "short_name": "House / Tech House",
        "badge": "19.8 kHz • GROOVE DJ",
        "tagline": "Độ động thoáng chuẩn Club DJ (-8.5 LUFS • ≤ -1.0 dBTP), shaker/hat ấm sáng & Sub Mono 130 Hz.",
        "description": (
            "Dành cho Tech House, Progressive & Deep House: ưu tiên độ nảy transient (Crest ≥ 6.0 dB), "
            "LPF mượt 19.8 kHz, Analog Exciter 3–12 kHz và Sub Mono cân bằng dưới 130 Hz."
        ),
        "high_lpf_cutoff": 19800.0,
        "air_slope_db": -4.8,
        "deharsh_db": -1.2,
        "transient_boost": 0.16,
        "mid_hpf": 22.0,
        "side_hpf": 130.0,
        "target_lufs": -8.5,
        "true_peak_mode": "strict_true_peak",
        "mastering_standard": "club",
        "guidance_scale": 2.1,
        "ddim_steps": 30,
        "model_name": "basic",
        "max_input_cutoff_hz": 15400.0,
        "accent": "amber",
    },
    "festival_edm": {
        "id": "festival_edm",
        "name": "Festival EDM / Big Room / Trance",
        "short_name": "Festival / Trance",
        "badge": "21.6 kHz • MAX AIR",
        "tagline": "Mở tối đa dải air 21.6 kHz cho supersaw, riser & cymbal sân khấu lớn.",
        "description": (
            "Dành cho Big Room, Mainstage, Uplifting Trance & Psytrance: tận dụng trọn băng thông "
            "21.6 kHz giàu độ bay, độ lớn thi đấu -4.8 LUFS và 35 DDIM steps chi tiết cao."
        ),
        "high_lpf_cutoff": 21600.0,
        "air_slope_db": -3.5,
        "deharsh_db": -1.5,
        "transient_boost": 0.20,
        "mid_hpf": 30.0,
        "side_hpf": 120.0,
        "target_lufs": -5.0,
        "true_peak_mode": "strict_true_peak",
        "mastering_standard": "stage",
        "guidance_scale": 2.3,
        "ddim_steps": 35,
        "model_name": "basic",
        "max_input_cutoff_hz": 15500.0,
        "accent": "violet",
    },
    "bass_dnb": {
        "id": "bass_dnb",
        "name": "Bass Music / Dubstep / DnB / Trap",
        "short_name": "Bass / Dubstep / DnB",
        "badge": "20.5 kHz • HEAVY SUB",
        "tagline": "Sub sâu xuống 28 Hz, khóa Mono 125 Hz, khử chói FM screech & tăng snare snap.",
        "description": (
            "Chuyên Dubstep, Drum & Bass, Trap & Midtempo: giữ lực sub sâu 28 Hz, khóa pha Reese/Neuro "
            "dưới 125 Hz, gọt gắt vùng 12-16 kHz (-2.2 dB) và bơm lực transient snare/cymbal."
        ),
        "high_lpf_cutoff": 20500.0,
        "air_slope_db": -4.5,
        "deharsh_db": -2.2,
        "transient_boost": 0.24,
        "mid_hpf": 28.0,
        "side_hpf": 125.0,
        "target_lufs": -4.9,
        "true_peak_mode": "strict_true_peak",
        "mastering_standard": "stage",
        "guidance_scale": 2.0,
        "ddim_steps": 30,
        "model_name": "basic",
        "max_input_cutoff_hz": 15200.0,
        "accent": "fuchsia",
    },
    "pop_hiphop": {
        "id": "pop_hiphop",
        "name": "Pop / Hip-Hop / R&B / Acoustic",
        "short_name": "Pop / Hip-Hop",
        "badge": "20.0 kHz • STREAMING",
        "tagline": "Giữ độ động tự nhiên (-8.0 LUFS), Strict True Peak <= -0.3 dBTP chuẩn Spotify.",
        "description": (
            "Phục hồi dải vocal air trong trẻo tới 20.0 kHz mà không ép clipper kiểu Club; "
            "giữ stereo tự nhiên (Side HPF 90 Hz) và khóa True Peak an toàn tuyệt đối <= -0.3 dBTP."
        ),
        "high_lpf_cutoff": 20000.0,
        "air_slope_db": -4.5,
        "deharsh_db": -1.0,
        "transient_boost": 0.10,
        "mid_hpf": 26.0,
        "side_hpf": 95.0,
        "target_lufs": -8.0,
        "true_peak_mode": "strict_true_peak",
        "mastering_standard": "streaming",
        "guidance_scale": 1.9,
        "ddim_steps": 30,
        "model_name": "basic",
        "max_input_cutoff_hz": 15200.0,
        "accent": "emerald",
    },
    "vocal_acapella": {
        "id": "vocal_acapella",
        "name": "Vocal / Acapella / Podcast",
        "short_name": "Vocal / Acapella",
        "badge": "18.0 kHz • SPEECH AI",
        "tagline": "Cắt êm 18.0 kHz chống xì chữ S giả, dùng model Speech & dọn ù mic < 60 Hz.",
        "description": (
            "Chuyên dụng cho giọng hát tách nền (Acapella), Vocal Stem & Podcast: dùng mô hình Speech, "
            "cắt LPF 18.0 kHz chống xì chói, lọc ù trầm dưới 60 Hz và khóa True Peak sạch <= -0.3 dBTP."
        ),
        "high_lpf_cutoff": 18000.0,
        "air_slope_db": -6.5,
        "deharsh_db": -1.8,
        "transient_boost": 0.05,
        "mid_hpf": 60.0,
        "side_hpf": 100.0,
        "target_lufs": -10.0,
        "true_peak_mode": "strict_true_peak",
        "mastering_standard": "streaming",
        "guidance_scale": 1.8,
        "ddim_steps": 30,
        "model_name": "speech",
        "max_input_cutoff_hz": 14500.0,
        "accent": "sky",
    },
}


def get_genre_profile(genre_id: Optional[str] = None) -> Dict[str, Any]:
    """Return a copy of the requested genre profile (falls back safely to melodic_techno)."""
    if not genre_id:
        return dict(GENRE_PROFILES[DEFAULT_GENRE_ID])
    key = str(genre_id).strip().lower()
    if key in GENRE_PROFILES:
        return dict(GENRE_PROFILES[key])
    # Aliases for CLI convenience
    aliases = {
        "techno": "techno_dark",
        "hard_techno": "techno_dark",
        "minimal": "techno_dark",
        "melodic": "melodic_techno",
        "afterlife": "melodic_techno",
        "house": "house_groove",
        "tech_house": "house_groove",
        "edm": "festival_edm",
        "festival": "festival_edm",
        "trance": "festival_edm",
        "psytrance": "festival_edm",
        "bass": "bass_dnb",
        "dubstep": "bass_dnb",
        "dnb": "bass_dnb",
        "trap": "bass_dnb",
        "pop": "pop_hiphop",
        "hiphop": "pop_hiphop",
        "rnb": "pop_hiphop",
        "vocal": "vocal_acapella",
        "acapella": "vocal_acapella",
        "speech": "vocal_acapella",
    }
    resolved = aliases.get(key, DEFAULT_GENRE_ID)
    return dict(GENRE_PROFILES[resolved])


def list_genre_profiles() -> List[Dict[str, Any]]:
    """Return ordered list of all genre profiles for API & UI rendering."""
    return [dict(p) for p in GENRE_PROFILES.values()]


def get_genre_choices_gradio() -> List[Tuple[str, str]]:
    """Return (label, id) tuples for Gradio Dropdown components."""
    return [
        (f"{p['name']} ({p['high_lpf_cutoff']/1000:.1f} kHz • {p['target_lufs']:.1f} LUFS)", p["id"])
        for p in GENRE_PROFILES.values()
    ]


def suggest_genre_from_inspection(
    specs: Optional[Dict[str, Any]] = None,
    tempo: Optional[Dict[str, Any]] = None,
    tonal: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    """
    Spectral + Tempo Genre Suggestion using BPM, channel count, and 15-second Drop spectral features
    (`sub_to_mid_db`, `spectral_centroid_hz`, `drop_crest_db`) so tracks sharing the same BPM (e.g. 128 BPM)
    accurately separate Dark Techno vs Melodic Techno vs House / Tech House.
    Returns {'genre_id', 'genre_name', 'reason'}.
    """
    bpm = float((tempo or {}).get("primary_bpm", 128.0) or 128.0)
    channels = int((specs or {}).get("channels", 2) or 2)
    has_tonal = isinstance(tonal, dict) and ("sub_to_mid_db" in tonal)
    sub_mid = float((tonal or {}).get("sub_to_mid_db", 0.0) or 0.0)
    centroid = float((tonal or {}).get("spectral_centroid_hz", 1800.0) or 1800.0)
    crest = float((tonal or {}).get("drop_crest_db", 8.0) or 8.0)

    if channels == 1:
        p = GENRE_PROFILES["vocal_acapella"]
        return {
            "genre_id": p["id"],
            "genre_name": p["name"],
            "reason": "File Mono 1 kênh — phù hợp Vocal / Acapella (cắt êm 18.0 kHz).",
        }
    if bpm >= 158.0:
        p = GENRE_PROFILES["bass_dnb"]
        return {
            "genre_id": p["id"],
            "genre_name": p["name"],
            "reason": f"BPM cao ({bpm:.1f} BPM) — đặc trưng Drum & Bass / Hard Bass.",
        }
    if bpm >= 138.0:
        p = GENRE_PROFILES["techno_dark"]
        return {
            "genre_id": p["id"],
            "genre_name": p["name"],
            "reason": f"Nhịp nhanh ({bpm:.1f} BPM) — tối ưu Hard/Peak Techno (LPF 18.5 kHz giữ lực Kick/Rumble).",
        }
    if 122.0 <= bpm < 138.0:
        if has_tonal:
            # Heavy sub + dark centroid (e.g. Peak/Dark Techno at 128–137 BPM)
            if sub_mid >= 4.0 and centroid < 1550.0:
                p = GENRE_PROFILES["techno_dark"]
                return {
                    "genre_id": p["id"],
                    "genre_name": p["name"],
                    "reason": f"{bpm:.1f} BPM • Sub dày ({sub_mid:+.1f} dB) & phổ tối ({centroid:.0f} Hz) — chuẩn Dark/Peak Techno (18.5 kHz).",
                }
            # Open groove dynamics + brighter mid/high balance -> House / Tech House
            if (bpm < 129.5 and crest >= 9.5 and centroid >= 1750.0) or (bpm < 126.0 and sub_mid < 3.5):
                p = GENRE_PROFILES["house_groove"]
                return {
                    "genre_id": p["id"],
                    "genre_name": p["name"],
                    "reason": f"{bpm:.1f} BPM • Crest thoáng ({crest:.1f} dB) & trung-cao sáng ({centroid:.0f} Hz) — phù hợp House / Tech House (19.8 kHz).",
                }
            # Dense bright supersaw/festival profile
            if bpm >= 127.0 and centroid >= 2650.0 and crest <= 7.8:
                p = GENRE_PROFILES["festival_edm"]
                return {
                    "genre_id": p["id"],
                    "genre_name": p["name"],
                    "reason": f"{bpm:.1f} BPM • Phổ siêu sáng ({centroid:.0f} Hz) & nén dày ({crest:.1f} dB) — phù hợp Festival EDM / Trance (21.6 kHz).",
                }
        p = GENRE_PROFILES["melodic_techno"]
        return {
            "genre_id": p["id"],
            "genre_name": p["name"],
            "reason": f"Dải nhịp {bpm:.1f} BPM • Phổ cân bằng ({centroid:.0f} Hz) — phù hợp Melodic Techno / Club (19.5 kHz).",
        }
    if 116.0 <= bpm < 122.0:
        p = GENRE_PROFILES["house_groove"]
        return {
            "genre_id": p["id"],
            "genre_name": p["name"],
            "reason": f"Dải nhịp {bpm:.1f} BPM — phù hợp House / Tech House / Deep House (19.8 kHz).",
        }
    p = GENRE_PROFILES["pop_hiphop"]
    return {
        "genre_id": p["id"],
        "genre_name": p["name"],
        "reason": f"Nhịp {bpm:.1f} BPM — phù hợp Pop / Hip-Hop / R&B (Streaming True Peak ≤ -1.0 dBTP).",
    }

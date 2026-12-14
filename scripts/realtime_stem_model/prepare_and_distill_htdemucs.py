"""
Teacher HTDemucs v4 Distillation Dataset Builder (40 GB Mixed WAV/FLAC/MP3 -> Clean 4-Stem FLAC 16-bit).

Features:
- Recursively scans any messy music folder (.wav, .flac, .mp3, .m4a, .ogg, .aiff)
- Prioritizes lossless WAV/FLAC first, filters out low-bitrate MP3 (< 192 kbps), mono, or short (< 30s) clips
- Resumable: skips tracks already separated in `--out-dir`
- Supports `--max-minutes` and `--stop-file` so you can run distillation safely in timed batches!
- Uses local UVR HTDemucs v4 on RTX 4060 GPU FP16 (~7s per 4-min track) and saves 16-bit lossless FLAC stems
  (`vocals.flac`, `drums.flac`, `bass.flac`, `other.flac`) saving 3x disk space vs WAV.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
import soundfile as sf
import torch

# Ensure UTF-8 console output on Windows for Vietnamese/Japanese/Unicode track filenames
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
BACKEND_DIR = os.path.join(REPO_ROOT, "versatile_audio_super_resolution-main")
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

AUDIO_EXTS = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".aiff", ".aif"}
STEM_ORDER = ("vocals", "drums", "bass", "other")


def write_status(path: Optional[str], data: dict) -> None:
    if not path:
        return
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        os.replace(tmp, path)
    except Exception:
        pass


def scan_clean_audio_files(src_dir: str, max_tracks: int) -> List[Path]:
    root = Path(src_dir)
    if not root.is_dir():
        raise RuntimeError(f"Thư mục nguồn không tồn tại: {src_dir}")

    lossless: List[Path] = []
    lossy: List[Path] = []

    for p in root.rglob("*"):
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        if ext not in AUDIO_EXTS:
            continue
        try:
            sz = p.stat().st_size
            if sz < 500_000:  # < 500 KB -> likely SFX or tiny junk
                continue
        except Exception:
            continue
        if ext in (".wav", ".flac", ".aiff", ".aif"):
            lossless.append(p)
        else:
            lossy.append(p)

    # Prioritize lossless files first, then larger (higher bitrate) lossy files
    lossless.sort(key=lambda x: x.name.lower())
    lossy.sort(key=lambda x: x.stat().st_size, reverse=True)
    combined = lossless + lossy
    if max_tracks > 0:
        combined = combined[:max_tracks]
    return combined


def load_audio_44100_stereo(path: Path, max_sec: float = 480.0) -> Optional[np.ndarray]:
    """Load WAV/FLAC/MP3/M4A/OGG as float32 `[2, L]` at 44100 Hz; skip mono, < 30s, or low-bitrate MP3."""
    ext = path.suffix.lower()
    # Fast path via soundfile for WAV/FLAC/OGG/AIFF
    if ext in (".wav", ".flac", ".ogg", ".aiff", ".aif"):
        try:
            info = sf.info(str(path))
            sr = info.samplerate
            dur = info.frames / max(1, sr)
            if dur < 30.0 or info.channels < 2:
                return None
            max_frames = int(max_sec * sr)
            audio, sr = sf.read(str(path), frames=max_frames, dtype="float32", always_2d=True)
            wav = torch.from_numpy(audio[:, :2].T.copy())
            if sr != 44100:
                import torchaudio
                wav = torchaudio.functional.resample(wav, sr, 44100)
            return wav.numpy()
        except Exception:
            pass

    # Fallback via torchaudio (handles MP3/M4A/etc.)
    try:
        import torchaudio

        info = torchaudio.info(str(path))
        sr = info.sample_rate
        dur = info.num_frames / max(1, sr)
        if dur < 30.0 or info.num_channels < 2:
            return None
        if ext == ".mp3":
            kbps = (path.stat().st_size * 8.0 / 1000.0) / max(1.0, dur)
            if kbps < 185.0:
                return None

        max_frames = int(max_sec * sr)
        wav, sr = torchaudio.load(str(path), num_frames=max_frames)
        if wav.shape[0] < 2:
            return None
        wav = wav[:2].float()
        if sr != 44100:
            wav = torchaudio.functional.resample(wav, sr, 44100)
        return wav.numpy()
    except Exception:
        pass

    # Final fallback via ffmpeg CLI if installed on PATH
    try:
        import subprocess
        cmd = [
            "ffmpeg", "-v", "error", "-i", str(path),
            "-t", str(int(max_sec)), "-ac", "2", "-ar", "44100",
            "-f", "f32le", "pipe:1",
        ]
        raw = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=45)
        arr = np.frombuffer(raw, dtype=np.float32)
        frames = arr.size // 2
        if frames < 30 * 44100:
            return None
        return arr[: frames * 2].reshape(frames, 2).T.copy()
    except Exception:
        return None


def run_distill(args: argparse.Namespace) -> None:
    from stem_models import STEM_MODEL_HUB

    t0 = time.time()
    max_sec_budget = max(0.0, float(args.max_minutes) * 60.0)
    cd_every_sec = max(0.0, float(args.cooldown_every_minutes) * 60.0)
    cd_dur_sec = max(0.0, float(args.cooldown_duration_minutes) * 60.0)
    last_cd_time = time.time()
    cd_count = 0
    os.makedirs(args.out_dir, exist_ok=True)

    files = scan_clean_audio_files(args.src_dir, args.max_tracks)
    print(f"[DISTILL] Found {len(files)} candidate audio files in {args.src_dir}", flush=True)

    ht = STEM_MODEL_HUB.get_htdemucs()
    print("[DISTILL] Loaded Teacher HTDemucs v4 on GPU FP16.", flush=True)

    done = 0
    skipped = 0
    failed = 0

    for idx, fp in enumerate(files, 1):
        if args.stop_file and os.path.isfile(args.stop_file):
            print("[DISTILL] Stop signal detected -> stopping cleanly.", flush=True)
            break
        if max_sec_budget > 0 and (time.time() - t0) >= max_sec_budget:
            print("[DISTILL] Reached max_minutes budget -> stopping cleanly.", flush=True)
            break

        h = hashlib.md5(str(fp).encode("utf-8")).hexdigest()[:8]
        safe_stem = "".join(c if c.isalnum() or c in " -_" else "_" for c in fp.stem)[:48].strip()
        track_out = Path(args.out_dir) / f"{safe_stem}_{h}"

        if all((track_out / f"{s}.flac").is_file() for s in STEM_ORDER):
            skipped += 1
            continue

        stereo = load_audio_44100_stereo(fp, max_sec=args.max_track_sec)
        if stereo is None:
            skipped += 1
            continue

        try:
            t_tr = time.time()
            stems_dict = ht.separate_array(stereo, sample_rate=44100, shifts=0, overlap=0.25)
            track_out.mkdir(parents=True, exist_ok=True)
            for s in STEM_ORDER:
                arr = stems_dict[s]  # [2, L]
                sf.write(str(track_out / f"{s}.flac"), arr.T, 44100, subtype="PCM_16")
            done += 1
            dt = time.time() - t_tr
            print(f"[{idx}/{len(files)}] Separated -> {track_out.name} ({dt:.1f}s) | done={done} skip={skipped}", flush=True)
        except Exception as ex:
            failed += 1
            print(f"[{idx}/{len(files)}] Failed {fp.name}: {ex}", flush=True)

        next_cd = max(0.0, cd_every_sec - (time.time() - last_cd_time)) if (cd_every_sec > 0 and cd_dur_sec > 0) else -1.0
        write_status(
            args.status_json,
            {
                "state": "distilling",
                "index": idx,
                "total": len(files),
                "done": done,
                "skipped": skipped,
                "failed": failed,
                "elapsed_sec": round(time.time() - t0, 1),
                "cooldown_every_sec": round(cd_every_sec, 1),
                "cooldown_dur_sec": round(cd_dur_sec, 1),
                "next_cooldown_sec": round(next_cd, 1),
                "cooldown_rem_sec": 0.0,
                "cooldown_count": cd_count,
                "current_file": fp.name,
            },
        )

        # Scheduled periodic GPU cooldown break between tracks
        if cd_every_sec > 0 and cd_dur_sec > 0 and (time.time() - last_cd_time) >= cd_every_sec:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            cd_count += 1
            cd_end = time.time() + cd_dur_sec
            print(f"[DISTILL COOLDOWN #{cd_count}] Nghỉ làm mát GPU trong {args.cooldown_duration_minutes:g} phút...", flush=True)
            stopped_in_cd = False
            while time.time() < cd_end:
                if args.stop_file and os.path.isfile(args.stop_file):
                    stopped_in_cd = True
                    break
                if max_sec_budget > 0 and (time.time() - t0) >= max_sec_budget:
                    stopped_in_cd = True
                    break
                rem = max(0.0, cd_end - time.time())
                write_status(
                    args.status_json,
                    {
                        "state": "cooldown",
                        "index": idx,
                        "total": len(files),
                        "done": done,
                        "skipped": skipped,
                        "failed": failed,
                        "elapsed_sec": round(time.time() - t0, 1),
                        "cooldown_every_sec": round(cd_every_sec, 1),
                        "cooldown_dur_sec": round(cd_dur_sec, 1),
                        "next_cooldown_sec": 0.0,
                        "cooldown_rem_sec": round(rem, 1),
                        "cooldown_count": cd_count,
                        "current_file": f"COOLDOWN ({int(rem)}s)",
                    },
                )
                time.sleep(min(1.0, rem))
            last_cd_time = time.time()
            if stopped_in_cd:
                break
            print("[DISTILL COOLDOWN] Đã nghỉ xong — tiếp tục tách bài kế tiếp!", flush=True)

    write_status(
        args.status_json,
        {
            "state": "completed",
            "index": len(files),
            "total": len(files),
            "done": done,
            "skipped": skipped,
            "failed": failed,
            "elapsed_sec": round(time.time() - t0, 1),
            "current_file": "",
        },
    )
    print(f"[DISTILL DONE] done={done}, skipped={skipped}, failed={failed}, elapsed={(time.time() - t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", type=str, required=True)
    ap.add_argument("--out-dir", type=str, default=r"C:\Datasets\distill_stems")
    ap.add_argument("--max-tracks", type=int, default=1200)
    ap.add_argument("--max-track-sec", type=float, default=420.0, help="Cap long DJ mixes to first N seconds")
    ap.add_argument("--max-minutes", type=float, default=0.0)
    ap.add_argument("--cooldown-every-minutes", type=float, default=0.0)
    ap.add_argument("--cooldown-duration-minutes", type=float, default=5.0)
    ap.add_argument("--stop-file", type=str, default=None)
    ap.add_argument("--status-json", type=str, default=None)
    run_distill(ap.parse_args())

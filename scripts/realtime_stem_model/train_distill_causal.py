"""
Production Training & Knowledge Distillation Engine for Causal Band-SCNet (< 100 ms Real-Time Stems).

Features:
- Supports BOTH `.wav` (MUSDB18-HQ) and `.flac` (HTDemucs Teacher distilled stems) transparently
- Time-Budget Control: `--max-minutes N` automatically saves atomic checkpoint and exits cleanly when time is up
- Periodic Auto-Checkpoint: `--save-every-minutes M` atomically saves `band_scnet_causal_last.pt` (+ optional snapshot)
- Graceful Stop Signal: `--stop-file <path>` saves exact mid-epoch progress within 1 step and exits cleanly
- Laptop Thermal Guard: `--max-gpu-temp 82` briefly cools GPU if RTX 4060 laptop runs hot overnight
- Smart Silence Skip: retries crops with low RMS so every GPU step learns rich musical content
- Live JSON Telemetry (`--status-json`) for the Studio Trainer Web UI
- Optional `--auto-export` automatically exports FP16 & INT8 ONNX and syncs into VexalDSP Release folder on finish!
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from band_scnet_causal import (
    BandSCNetCausal,
    apply_crm_mixture_consistency,
)

STEM_NAMES = ("vocals", "drums", "bass", "other")
SR = 44100
N_FFT = 2048
HOP_LENGTH = 512


def find_stem_file(track_dir: Path, stem: str) -> Optional[Path]:
    for ext in (".wav", ".flac"):
        p = track_dir / f"{stem}{ext}"
        if p.is_file():
            return p
    return None


def atomic_torch_save(payload: Dict, dest_path: str) -> None:
    tmp_path = dest_path + ".tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, dest_path)


def atomic_write_json(data: Dict, dest_path: Optional[str]) -> None:
    if not dest_path:
        return
    try:
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        tmp = dest_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        os.replace(tmp, dest_path)
    except Exception:
        pass


def query_gpu_temp_c() -> Optional[int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            timeout=2,
        )
        return int(out.decode().strip().splitlines()[0])
    except Exception:
        return None


class MusdbStemDataset(Dataset):
    """Random-crop + silence-skip + cross-track remix augmentation dataset supporting WAV & FLAC stems."""

    def __init__(
        self,
        roots: List[str],
        segment_sec: float = 4.0,
        samples_per_epoch: int = 1600,
        augment: bool = True,
        instrumental_prob: float = 0.0,
    ):
        self.segment_len = int(round(segment_sec * SR))
        self.segment_len = (self.segment_len // HOP_LENGTH) * HOP_LENGTH + N_FFT
        self.samples_per_epoch = samples_per_epoch
        self.augment = augment
        self.instrumental_prob = float(max(0.0, min(1.0, instrumental_prob)))

        self.tracks: List[Dict[str, Path]] = []
        for r in roots:
            p = Path(r)
            if not p.is_dir():
                continue
            for sub in sorted(p.iterdir()):
                if not sub.is_dir():
                    continue
                files = {}
                ok = True
                for s in STEM_NAMES:
                    fp = find_stem_file(sub, s)
                    if fp is None:
                        ok = False
                        break
                    files[s] = fp
                if ok:
                    self.tracks.append(files)

        if not self.tracks:
            raise RuntimeError(f"Không tìm thấy thư mục track 4-stem hợp lệ (.wav/.flac) trong {roots}")

    def __len__(self) -> int:
        return self.samples_per_epoch

    def _read_crop(self, audio_path: Path, start: Optional[int] = None) -> Tuple[np.ndarray, int]:
        info = sf.info(str(audio_path))
        total = info.frames
        if total <= self.segment_len:
            audio, _ = sf.read(str(audio_path), dtype="float32", always_2d=True)
            if audio.shape[1] == 1:
                audio = np.repeat(audio, 2, axis=1)
            pad = self.segment_len - audio.shape[0]
            audio = np.pad(audio, ((0, pad), (0, 0)))
            return audio[:, :2].T, 0
        if start is None:
            start = random.randint(0, total - self.segment_len)
        else:
            start = min(start, total - self.segment_len)
        audio, _ = sf.read(str(audio_path), start=start, stop=start + self.segment_len, dtype="float32", always_2d=True)
        if audio.shape[1] == 1:
            audio = np.repeat(audio, 2, axis=1)
        return audio[:, :2].T, start

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # Retry up to 4 times if the cropped region is near-silent so every GPU step learns real signal
        best_mix = None
        best_stems = None
        best_rms = -1.0

        for attempt in range(4 if self.augment else 1):
            base_track = self.tracks[(idx + attempt * 7) % len(self.tracks)]
            _, base_start = self._read_crop(base_track["vocals"])

            stems = []
            for s in STEM_NAMES:
                if self.augment and random.random() < 0.40:
                    tr = random.choice(self.tracks)
                    seg, _ = self._read_crop(tr[s])
                else:
                    seg, _ = self._read_crop(base_track[s], start=base_start)

                if self.augment:
                    gain = 10.0 ** (random.uniform(-6.0, 3.0) / 20.0)
                    if random.random() < 0.5:
                        gain = -gain
                    seg = seg * gain
                    if random.random() < 0.5:
                        seg = seg[::-1].copy()
                stems.append(seg)

            stems_arr = np.stack(stems, axis=0)  # [4, 2, L]
            # Hybrid Multi-Task (Phase 4): with probability `instrumental_prob` (e.g. 50%),
            # feed vocal-free Instrumental (`drums + bass + other`, vocals=0) so Band-SCNet 2.60M
            # specializes for Stage 2 behind MDX-HQ3 while keeping full 4-stem Ultra-Low capability!
            if self.augment and self.instrumental_prob > 0.0 and random.random() < self.instrumental_prob:
                stems_arr[0].fill(0.0)
            mix_arr = stems_arr.sum(axis=0)      # [2, L]
            rms = float(np.sqrt(np.mean(mix_arr ** 2)))
            if rms > best_rms:
                best_rms = rms
                best_mix = mix_arr
                best_stems = stems_arr
            if rms >= 0.015:
                break

        peak = float(np.max(np.abs(best_mix)))
        if peak > 0.98:
            scale = 0.95 / peak
            best_stems *= scale
            best_mix *= scale

        return torch.from_numpy(best_mix), torch.from_numpy(best_stems)


def stft_rust_parity(wave: torch.Tensor, window: torch.Tensor) -> torch.Tensor:
    b, c, l = wave.shape
    flat = wave.reshape(b * c, l)
    spec = torch.stft(
        flat,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=N_FFT,
        window=window,
        center=False,
        normalized=False,
        return_complex=True,
    )
    spec = spec.reshape(b, 2, spec.shape[1], spec.shape[2])
    return torch.cat(
        [
            spec[:, 0].real.unsqueeze(1),
            spec[:, 0].imag.unsqueeze(1),
            spec[:, 1].real.unsqueeze(1),
            spec[:, 1].imag.unsqueeze(1),
        ],
        dim=1,
    )


def istft_rust_parity(packed: torch.Tensor, window: torch.Tensor, length: int) -> torch.Tensor:
    b, s, _, f, t = packed.shape
    l_c = torch.complex(packed[:, :, 0], packed[:, :, 1])
    r_c = torch.complex(packed[:, :, 2], packed[:, :, 3])
    both = torch.stack([l_c, r_c], dim=2).reshape(b * s * 2, f, t)

    frames = torch.fft.irfft(both, n=N_FFT, dim=1) * (window[None, :, None] * 0.5)
    out_len = (t - 1) * HOP_LENGTH + N_FFT
    wav = F.fold(
        frames,
        output_size=(1, out_len),
        kernel_size=(1, N_FFT),
        stride=(1, HOP_LENGTH),
    ).squeeze(1).squeeze(1)
    return wav[:, :length].reshape(b, s, 2, length)


def multi_res_stft_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    b, s, c, l = pred.shape
    p = pred.reshape(b * s * c, l)
    g = target.reshape(b * s * c, l)
    total = 0.0
    for n_fft in (512, 1024, 2048):
        hop = n_fft // 4
        win = torch.hann_window(n_fft, device=pred.device, dtype=pred.dtype)
        sp = torch.stft(p, n_fft, hop, n_fft, win, return_complex=True).abs()
        sg = torch.stft(g, n_fft, hop, n_fft, win, return_complex=True).abs()
        sc = torch.norm(sg - sp, p="fro") / (torch.norm(sg, p="fro") + 1e-6)
        mag = F.l1_loss(torch.log(sp + 1e-5), torch.log(sg + 1e-5))
        total = total + sc + 0.5 * mag
    return total / 3.0


def sisdr_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    b, s, c, l = pred.shape
    p = pred.reshape(b * s * c, l)
    t = target.reshape(b * s * c, l)
    energy = (t ** 2).sum(dim=-1)
    valid = energy > 1e-5
    if not valid.any():
        return torch.tensor(0.0, device=pred.device, dtype=pred.dtype)
    p = p[valid]
    t = t[valid]
    dot = (p * t).sum(dim=-1, keepdim=True)
    proj = dot * t / ((t ** 2).sum(dim=-1, keepdim=True) + eps)
    noise = p - proj
    ratio = (proj ** 2).sum(dim=-1) / ((noise ** 2).sum(dim=-1) + eps)
    return -(10.0 * torch.log10(ratio + eps)).mean()


def run_auto_export(ckpt_path: str, hidden: int, num_blocks: int, gru_hidden: int) -> None:
    try:
        from export_causal_onnx import export_all

        repo_root = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
        out_dir = os.path.join(repo_root, "assets", "models", "live_stems")
        print(f"[AUTO-EXPORT] Exporting {ckpt_path} -> {out_dir}", flush=True)
        export_all(
            out_dir=out_dir,
            checkpoint=ckpt_path,
            hidden=hidden,
            num_blocks=num_blocks,
            gru_hidden=gru_hidden,
            verify_frames=16,
        )
        rel_dir = os.path.join(repo_root, "desktop_app", "VexalDSP.Studio", "bin", "Release", "net10.0", "assets", "models", "live_stems")
        if os.path.isdir(os.path.dirname(os.path.dirname(os.path.dirname(rel_dir)))):
            os.makedirs(rel_dir, exist_ok=True)
            for fn in ("band_scnet_causal_fp16.onnx", "band_scnet_causal_int8.onnx"):
                src = os.path.join(out_dir, fn)
                if os.path.isfile(src):
                    shutil.copy2(src, os.path.join(rel_dir, fn))
        print("[AUTO-EXPORT] Synced ONNX FP16/INT8 into VexalDSP Release folder!", flush=True)
    except Exception as ex:
        print(f"[AUTO-EXPORT] Warning: export failed: {ex}", flush=True)


def train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_start = time.time()
    max_seconds = max(0.0, float(args.max_minutes) * 60.0)
    save_every_seconds = max(0.0, float(args.save_every_minutes) * 60.0)
    cooldown_every_seconds = max(0.0, float(args.cooldown_every_minutes) * 60.0)
    cooldown_dur_seconds = max(0.0, float(args.cooldown_duration_minutes) * 60.0)

    print(
        f"[TRAIN] Device={device} | hidden={args.hidden} blocks={args.num_blocks} gru={args.gru_hidden} "
        f"| max_min={args.max_minutes} | save_every_min={args.save_every_minutes} "
        f"| cooldown={args.cooldown_every_minutes:g}m/{args.cooldown_duration_minutes:g}m",
        flush=True,
    )

    hann = torch.hann_window(N_FFT, periodic=True, device=device, dtype=torch.float32)
    sqrt_hann = torch.sqrt(hann.clamp(min=0.0))

    roots = [os.path.join(args.musdb_root, "train")]
    if args.distill_root and os.path.isdir(args.distill_root):
        roots.append(args.distill_root)

    train_ds = MusdbStemDataset(
        roots,
        segment_sec=args.segment_sec,
        samples_per_epoch=args.steps_per_epoch * args.batch_size,
        augment=True,
        instrumental_prob=args.instrumental_prob,
    )
    val_ds = MusdbStemDataset(
        [os.path.join(args.musdb_root, "test")],
        segment_sec=args.segment_sec,
        samples_per_epoch=args.val_samples,
        augment=False,
    )
    print(f"[DATA] Train tracks={len(train_ds.tracks)} (from {roots}) | Val tracks={len(val_ds.tracks)}", flush=True)

    train_dl = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    val_dl = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=min(2, args.workers),
        pin_memory=(device.type == "cuda"),
    )

    model = BandSCNetCausal(hidden=args.hidden, num_blocks=args.num_blocks, gru_hidden=args.gru_hidden).to(device)
    params_m = model.count_parameters() / 1e6
    print(f"[MODEL] BandSCNetCausal parameters: {params_m:.2f}M", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.05)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    start_epoch = 0
    global_step = 0
    best_val = float("inf")
    loss_history: List[Dict] = []

    os.makedirs(args.ckpt_dir, exist_ok=True)
    best_ckpt = os.path.join(args.ckpt_dir, "band_scnet_causal_best.pt")
    last_ckpt = os.path.join(args.ckpt_dir, "band_scnet_causal_last.pt")

    if args.resume and os.path.isfile(args.resume):
        ck = torch.load(args.resume, map_location=device)
        cfg = ck.get("config", {})
        if cfg and (
            cfg.get("hidden") != args.hidden
            or cfg.get("num_blocks") != args.num_blocks
            or cfg.get("gru_hidden") != args.gru_hidden
        ):
            print(f"[WARN] Resume config mismatch ({cfg}) vs CLI args -> rebuilding model to match checkpoint!", flush=True)
            args.hidden = cfg["hidden"]
            args.num_blocks = cfg["num_blocks"]
            args.gru_hidden = cfg["gru_hidden"]
            model = BandSCNetCausal(hidden=args.hidden, num_blocks=args.num_blocks, gru_hidden=args.gru_hidden).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.05)

        model.load_state_dict(ck["model"])
        if "optimizer" in ck:
            try:
                optimizer.load_state_dict(ck["optimizer"])
            except Exception:
                pass
        if "scheduler" in ck:
            try:
                scheduler.load_state_dict(ck["scheduler"])
            except Exception:
                pass
        if "scaler" in ck:
            try:
                scaler.load_state_dict(ck["scaler"])
            except Exception:
                pass
        start_epoch = int(ck.get("epoch", 0))
        # If previous run finished full epoch, advance to next epoch
        if ck.get("epoch_finished", True):
            start_epoch += 1
        global_step = int(ck.get("global_step", 0))
        best_val = float(ck.get("best_val", float("inf")))
        loss_history = list(ck.get("history", []))
        print(f"[RESUME] Loaded {args.resume} -> epoch={start_epoch}, global_step={global_step}, best_val={best_val:.4f}", flush=True)

    last_save_time = time.time()
    last_cooldown_time = time.time()
    cooldown_rem_sec = 0.0
    cooldown_count = 0
    last_save_label = "Chưa lưu trong phiên này"
    saved_count = 0
    stop_reason = "completed"

    def make_payload(ep: int, ep_finished: bool) -> Dict:
        return {
            "epoch": ep,
            "epoch_finished": ep_finished,
            "global_step": global_step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "best_val": best_val,
            "history": loss_history[-300:],
            "config": {"hidden": args.hidden, "num_blocks": args.num_blocks, "gru_hidden": args.gru_hidden},
        }

    def save_checkpoint(ep: int, ep_finished: bool, reason: str, also_snapshot: bool = False) -> None:
        nonlocal last_save_time, last_save_label, saved_count
        payload = make_payload(ep, ep_finished)
        atomic_torch_save(payload, last_ckpt)
        if also_snapshot and args.keep_snapshots:
            snap_name = f"band_scnet_ep{ep + 1:03d}_step{global_step:06d}.pt"
            atomic_torch_save(payload, os.path.join(args.ckpt_dir, snap_name))
        last_save_time = time.time()
        saved_count += 1
        last_save_label = f"{time.strftime('%H:%M:%S')} ({reason})"
        print(f"[CHECKPOINT] Saved {last_ckpt} | {reason} (ep={ep + 1}, step={global_step})", flush=True)

    def publish_status(state: str, ep: int, step_in_ep: int, cur_loss: float, last_val: Optional[float]) -> None:
        now = time.time()
        elapsed = now - run_start
        remaining = max(0.0, max_seconds - elapsed) if max_seconds > 0 else -1.0
        next_save = max(0.0, save_every_seconds - (now - last_save_time)) if save_every_seconds > 0 else -1.0
        next_cd = max(0.0, cooldown_every_seconds - (now - last_cooldown_time)) if (cooldown_every_seconds > 0 and cooldown_dur_seconds > 0) else -1.0
        vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if device.type == "cuda" else 0.0
        atomic_write_json(
            {
                "state": state,
                "epoch": ep + 1,
                "total_epochs": args.epochs,
                "step_in_epoch": step_in_ep,
                "steps_per_epoch": len(train_dl),
                "global_step": global_step,
                "train_loss": round(cur_loss, 4) if cur_loss > 0 else None,
                "val_loss": round(last_val, 4) if last_val is not None else None,
                "best_val": round(best_val, 4) if best_val < 1e8 else None,
                "lr": scheduler.get_last_lr()[0],
                "vram_gb": round(vram_gb, 2),
                "gpu_temp_c": query_gpu_temp_c(),
                "params_m": round(params_m, 2),
                "train_tracks": len(train_ds.tracks),
                "elapsed_sec": round(elapsed, 1),
                "max_sec": round(max_seconds, 1),
                "remaining_sec": round(remaining, 1),
                "save_every_sec": round(save_every_seconds, 1),
                "next_save_sec": round(next_save, 1),
                "cooldown_every_sec": round(cooldown_every_seconds, 1),
                "cooldown_dur_sec": round(cooldown_dur_seconds, 1),
                "next_cooldown_sec": round(next_cd, 1),
                "cooldown_rem_sec": round(cooldown_rem_sec, 1),
                "cooldown_count": cooldown_count,
                "last_save_label": last_save_label,
                "saved_count": saved_count,
                "history": loss_history[-120:],
                "updated_at": time.time(),
            },
            args.status_json,
        )

    def should_stop_now() -> Optional[str]:
        if args.stop_file and os.path.isfile(args.stop_file):
            return "user_stop"
        if max_seconds > 0 and (time.time() - run_start) >= max_seconds:
            return "max_time_reached"
        return None

    last_val_loss: Optional[float] = None
    last_status_ts = 0.0
    last_temp_check_ts = 0.0
    stopped_early = False

    publish_status("running", start_epoch, 0, 0.0, last_val_loss)

    for epoch in range(start_epoch, args.epochs):
        model.train()
        ep_t0 = time.time()
        running_loss = 0.0
        steps_done = 0
        optimizer.zero_grad(set_to_none=True)

        for step, (mix, target_stems) in enumerate(train_dl):
            # Optional thermal safety pause for laptop overnight runs
            now = time.time()
            if args.max_gpu_temp > 0 and device.type == "cuda" and (now - last_temp_check_ts) >= 20.0:
                last_temp_check_ts = now
                temp = query_gpu_temp_c()
                if temp is not None and temp >= args.max_gpu_temp:
                    print(f"[THERMAL] GPU {temp}°C >= {args.max_gpu_temp}°C -> cooling down 15s...", flush=True)
                    publish_status("cooling", epoch, step, running_loss / max(1, steps_done), last_val_loss)
                    time.sleep(15.0)

            mix = mix.to(device, non_blocking=True)
            target_stems = target_stems.to(device, non_blocking=True)
            L = mix.shape[-1]

            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                mix_spec = stft_rust_parity(mix, sqrt_hann)
                masks = model(mix_spec)
                pred_specs = apply_crm_mixture_consistency(mix_spec, masks)
                gt_specs = torch.stack([stft_rust_parity(target_stems[:, s], sqrt_hann) for s in range(4)], dim=1)
                loss_spec = F.l1_loss(pred_specs, gt_specs)

            pred_wav = istft_rust_parity(pred_specs.float(), sqrt_hann, L)
            loss_mr = multi_res_stft_loss(pred_wav, target_stems.float())
            loss_sdr = sisdr_loss(pred_wav, target_stems.float())
            loss = (loss_spec + 0.5 * loss_mr + 0.05 * loss_sdr) / args.grad_accum

            scaler.scale(loss).backward()
            if (step + 1) % args.grad_accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

            step_loss = float(loss.item() * args.grad_accum)
            running_loss += step_loss
            steps_done += 1

            # Periodic time-based auto-checkpoint
            now = time.time()
            if save_every_seconds > 0 and (now - last_save_time) >= save_every_seconds:
                save_checkpoint(epoch, ep_finished=False, reason=f"auto-save {args.save_every_minutes:g}m", also_snapshot=True)

            # Live UI telemetry update every ~2 seconds
            if (now - last_status_ts) >= 2.0:
                last_status_ts = now
                publish_status("running", epoch, steps_done, running_loss / max(1, steps_done), last_val_loss)

            # Periodic scheduled GPU cooldown break (saves checkpoint, flushes VRAM, rests laptop VRM/charger)
            if cooldown_every_seconds > 0 and cooldown_dur_seconds > 0 and (now - last_cooldown_time) >= cooldown_every_seconds:
                save_checkpoint(epoch, ep_finished=False, reason="pre-cooldown", also_snapshot=False)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                cooldown_count += 1
                cd_end = time.time() + cooldown_dur_seconds
                print(f"[COOLDOWN #{cooldown_count}] Nghỉ làm mát GPU/VRM trong {args.cooldown_duration_minutes:g} phút...", flush=True)
                while time.time() < cd_end:
                    r_stop = should_stop_now()
                    if r_stop is not None:
                        stop_reason = r_stop
                        stopped_early = True
                        break
                    cooldown_rem_sec = max(0.0, cd_end - time.time())
                    publish_status("cooldown", epoch, steps_done, running_loss / max(1, steps_done), last_val_loss)
                    time.sleep(min(1.0, cooldown_rem_sec))
                cooldown_rem_sec = 0.0
                last_cooldown_time = time.time()
                if stopped_early:
                    break
                print(f"[COOLDOWN #{cooldown_count}] Đã làm mát xong — tiếp tục train!", flush=True)

            # Check time budget or UI Stop button
            reason = should_stop_now()
            if reason is not None:
                stop_reason = reason
                stopped_early = True
                save_checkpoint(epoch, ep_finished=False, reason=reason, also_snapshot=True)
                break

        if stopped_early:
            break

        scheduler.step()
        avg_train = running_loss / max(1, steps_done)

        # Validation pass
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for mix, target_stems in val_dl:
                mix = mix.to(device, non_blocking=True)
                target_stems = target_stems.to(device, non_blocking=True)
                L = mix.shape[-1]
                mix_spec = stft_rust_parity(mix, sqrt_hann)
                masks = model(mix_spec)
                pred_specs = apply_crm_mixture_consistency(mix_spec, masks)
                pred_wav = istft_rust_parity(pred_specs, sqrt_hann, L)
                val_loss += (F.l1_loss(pred_wav, target_stems) + 0.5 * multi_res_stft_loss(pred_wav, target_stems)).item()
        avg_val = val_loss / max(1, len(val_dl))
        last_val_loss = avg_val
        dt = time.time() - ep_t0
        vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if device.type == "cuda" else 0.0

        loss_history.append(
            {
                "epoch": epoch + 1,
                "train": round(avg_train, 4),
                "val": round(avg_val, 4),
                "elapsed_min": round((time.time() - run_start) / 60.0, 2),
            }
        )
        print(
            f"Epoch {epoch + 1:03d}/{args.epochs} | train={avg_train:.4f} | val={avg_val:.4f} "
            f"| lr={scheduler.get_last_lr()[0]:.2e} | vram={vram_gb:.2f}GB | {dt:.1f}s",
            flush=True,
        )

        # Always persist latest epoch & best validation checkpoint atomically
        if avg_val < best_val:
            best_val = avg_val
            atomic_torch_save(make_payload(epoch, ep_finished=True), best_ckpt)
            print(f"  -> New BEST saved: {best_ckpt} (val={best_val:.4f})", flush=True)

        # Save last_ckpt at epoch boundary if periodic timer elapsed or every epoch
        if save_every_seconds <= 0 or (time.time() - last_save_time) >= save_every_seconds:
            save_checkpoint(epoch, ep_finished=True, reason=f"epoch {epoch + 1}", also_snapshot=False)
        else:
            atomic_torch_save(make_payload(epoch, ep_finished=True), last_ckpt)

        publish_status("running", epoch, steps_done, avg_train, avg_val)

        reason = should_stop_now()
        if reason is not None:
            stop_reason = reason
            stopped_early = True
            save_checkpoint(epoch, ep_finished=True, reason=reason, also_snapshot=True)
            break

    # Optional auto-export best checkpoint to ONNX FP16/INT8 & sync to VexalDSP
    if args.auto_export:
        target_export = best_ckpt if os.path.isfile(best_ckpt) else last_ckpt
        if os.path.isfile(target_export):
            publish_status("exporting", min(args.epochs - 1, start_epoch), 0, 0.0, last_val_loss)
            run_auto_export(target_export, args.hidden, args.num_blocks, args.gru_hidden)

    final_state = "stopped" if stop_reason == "user_stop" else ("time_limit_done" if stop_reason == "max_time_reached" else "completed")
    publish_status(final_state, min(args.epochs - 1, max(start_epoch, len(loss_history) - 1)), 0, 0.0, last_val_loss)
    print(f"[DONE] Training finished cleanly (reason={stop_reason}, saved_count={saved_count}, best_val={best_val:.4f})", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--musdb-root", type=str, default=r"C:\Datasets\musdb18hq")
    ap.add_argument("--distill-root", type=str, default=r"C:\Datasets\distill_stems")
    ap.add_argument("--ckpt-dir", type=str, default=r"C:\Datasets\checkpoints_causal")
    ap.add_argument("--resume", type=str, default=None)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--steps-per-epoch", type=int, default=300)
    ap.add_argument("--val-samples", type=int, default=40)
    ap.add_argument("--segment-sec", type=float, default=4.0)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=80)
    ap.add_argument("--num-blocks", type=int, default=6)
    ap.add_argument("--gru-hidden", type=int, default=192)
    # Time-budget, auto-checkpoint, thermal guard & UI hooks
    ap.add_argument("--max-minutes", type=float, default=0.0, help="Max wall-clock runtime in minutes (0 = unlimited)")
    ap.add_argument("--save-every-minutes", type=float, default=15.0, help="Auto-save checkpoint every N minutes (0 = epoch-end only)")
    ap.add_argument("--cooldown-every-minutes", type=float, default=0.0, help="Take a scheduled GPU cooldown break every N minutes (0 = off)")
    ap.add_argument("--cooldown-duration-minutes", type=float, default=5.0, help="Duration of each scheduled GPU cooldown break in minutes")
    ap.add_argument("--keep-snapshots", action="store_true", help="Keep timestamped snapshot .pt files on each auto-save")
    ap.add_argument("--max-gpu-temp", type=int, default=84, help="Pause 15s to cool down if GPU temp >= N °C (0 = disable)")
    ap.add_argument("--stop-file", type=str, default=None, help="Graceful stop flag file checked every step")
    ap.add_argument("--status-json", type=str, default=None, help="Live JSON telemetry file for Trainer Studio UI")
    ap.add_argument("--auto-export", action="store_true", help="Auto-export ONNX FP16/INT8 & sync to VexalDSP on finish")
    ap.add_argument(
        "--instrumental-prob",
        type=float,
        default=0.5,
        help="Hybrid Multi-Task: probability (0..1) of feeding vocal-free Instrumental (3-stem) to optimize Stage 2 behind MDX-HQ3",
    )
    train(ap.parse_args())

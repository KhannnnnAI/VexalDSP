"""
VexalDSP — Causal Band-SCNet (< 100 ms) Training Studio Web Server (FastAPI)

Provides a sleek local studio dashboard at http://127.0.0.1:8765 with:
- Max runtime countdown timer (`--max-minutes`) & graceful stop-and-save
- Periodic atomic auto-checkpoint timer (`--save-every-minutes`) + snapshot management
- Real-time GPU Temp / VRAM / Util / Power monitor + laptop thermal guard
- Live Train/Val Loss charts + live streaming console logs
- Built-in 40 GB Mixed Audio -> HTDemucs v4 FLAC Distillation Builder
- 1-Click Export ONNX (FP16/INT8) + Auto-Sync directly into VexalDSP Release folder
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional

import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
VENV_PY = REPO_ROOT / "venv" / "Scripts" / "python.exe"
PY_EXE = str(VENV_PY) if VENV_PY.is_file() else sys.executable

STATE_DIR = Path(r"C:\Datasets\checkpoints_causal\.trainer_ui")
STATE_DIR.mkdir(parents=True, exist_ok=True)
TRAIN_STATUS_JSON = STATE_DIR / "train_status.json"
TRAIN_STOP_FILE = STATE_DIR / "train_stop.flag"
DISTILL_STATUS_JSON = STATE_DIR / "distill_status.json"
DISTILL_STOP_FILE = STATE_DIR / "distill_stop.flag"

app = FastAPI(title="VexalDSP Causal Stem Trainer Studio")


class ManagedJob:
    def __init__(self, name: str):
        self.name = name
        self.proc: Optional[subprocess.Popen] = None
        self.logs: deque[str] = deque(maxlen=400)
        self.lock = threading.Lock()
        self.started_at: float = 0.0
        self.last_exit_code: Optional[int] = None

    def is_running(self) -> bool:
        with self.lock:
            return self.proc is not None and self.proc.poll() is None

    def start(self, cmd: List[str], stop_file: Optional[Path] = None) -> tuple[bool, str]:
        with self.lock:
            if self.proc is not None and self.proc.poll() is None:
                return False, f"{self.name} đang chạy rồi."
            if stop_file and stop_file.exists():
                try:
                    stop_file.unlink()
                except Exception:
                    pass
            self.logs.clear()
            self.logs.append(f"$ {' '.join(cmd)}")
            self.started_at = time.time()
            self.last_exit_code = None

            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONIOENCODING"] = "utf-8"
            env["PYTHONUTF8"] = "1"
            self.proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                cwd=str(REPO_ROOT),
                env=env,
            )
            t = threading.Thread(target=self._reader_loop, args=(self.proc,), daemon=True)
            t.start()
            return True, "Started"

    def _reader_loop(self, proc: subprocess.Popen) -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            with self.lock:
                self.logs.append(line.rstrip("\r\n"))
        rc = proc.wait()
        with self.lock:
            self.last_exit_code = rc
            self.logs.append(f"[{self.name}] Process exited with code {rc}.")

    def request_graceful_stop(self, stop_file: Path) -> bool:
        if not self.is_running():
            return False
        stop_file.parent.mkdir(parents=True, exist_ok=True)
        stop_file.write_text("stop", encoding="utf-8")
        with self.lock:
            self.logs.append(f"[{self.name}] Đã gửi tín hiệu DỪNG AN TOÀN & LƯU CHECKPOINT...")
        return True

    def force_kill(self) -> bool:
        with self.lock:
            if self.proc is not None and self.proc.poll() is None:
                self.proc.terminate()
                self.logs.append(f"[{self.name}] Force terminated.")
                return True
            return False

    def get_logs(self) -> List[str]:
        with self.lock:
            return list(self.logs)


TRAIN_JOB = ManagedJob("TRAIN")
DISTILL_JOB = ManagedJob("DISTILL")
EXPORT_JOB = ManagedJob("EXPORT")


class TrainStartRequest(BaseModel):
    model_config = {"protected_namespaces": ()}
    raw_music_dir: str = ""
    auto_distill_first: bool = False
    distill_max_tracks: int = 1200
    musdb_root: str = r"C:\Datasets\musdb18hq"
    distill_root: str = r"C:\Datasets\distill_stems"
    ckpt_dir: str = r"C:\Datasets\checkpoints_causal"
    resume_file: str = ""
    model_preset: str = "standard_1.9m"  # "standard_1.9m" | "high_2.6m"
    max_minutes: float = 120.0
    save_every_minutes: float = 15.0
    cooldown_every_minutes: float = 45.0
    cooldown_duration_minutes: float = 5.0
    keep_snapshots: bool = True
    auto_export: bool = True
    hybrid_multitask: bool = True
    max_gpu_temp: int = 84
    epochs: int = 150
    steps_per_epoch: int = 300
    batch_size: int = 4
    grad_accum: int = 4
    segment_sec: float = 4.0
    lr: float = 5e-4
    workers: int = 4


class DistillStartRequest(BaseModel):
    src_dir: str
    out_dir: str = r"C:\Datasets\distill_stems"
    max_tracks: int = 1200
    max_minutes: float = 120.0
    cooldown_every_minutes: float = 45.0
    cooldown_duration_minutes: float = 5.0


class ExportRequest(BaseModel):
    ckpt_path: str
    sync_vexaldsp: bool = True


def query_gpu_info() -> Dict:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=2,
        ).decode().strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        return {
            "available": True,
            "name": parts[0],
            "temp_c": int(float(parts[1])),
            "util_pct": int(float(parts[2])),
            "vram_used_gb": round(float(parts[3]) / 1024.0, 2),
            "vram_total_gb": round(float(parts[4]) / 1024.0, 2),
            "power_w": round(float(parts[5]), 1) if parts[5] not in ("N/A", "[N/A]") else 0.0,
        }
    except Exception:
        return {"available": False, "name": "No NVIDIA GPU", "temp_c": 0, "util_pct": 0, "vram_used_gb": 0, "vram_total_gb": 0, "power_w": 0}


def read_json_safe(p: Path) -> Optional[Dict]:
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def list_checkpoints(ckpt_dir: str) -> List[Dict]:
    p = Path(ckpt_dir)
    if not p.is_dir():
        return []
    items = []
    for f in sorted(p.glob("*.pt"), key=lambda x: x.stat().st_mtime, reverse=True):
        st = f.stat()
        items.append(
            {
                "name": f.name,
                "path": str(f),
                "size_mb": round(st.st_size / (1024 * 1024), 2),
                "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)),
            }
        )
    return items


def count_stem_tracks(dir_path: str) -> int:
    p = Path(dir_path)
    if not p.is_dir():
        return 0
    return sum(1 for sub in p.iterdir() if sub.is_dir())


@app.get("/")
def index():
    return FileResponse(str(SCRIPT_DIR / "trainer_ui.html"))


@app.get("/api/state")
def get_state(
    musdb_root: str = r"C:\Datasets\musdb18hq",
    distill_root: str = r"C:\Datasets\distill_stems",
    ckpt_dir: str = r"C:\Datasets\checkpoints_causal",
):
    return {
        "gpu": query_gpu_info(),
        "train": {
            "running": TRAIN_JOB.is_running(),
            "exit_code": TRAIN_JOB.last_exit_code,
            "status": read_json_safe(TRAIN_STATUS_JSON),
            "logs": TRAIN_JOB.get_logs()[-140:],
        },
        "distill": {
            "running": DISTILL_JOB.is_running(),
            "exit_code": DISTILL_JOB.last_exit_code,
            "status": read_json_safe(DISTILL_STATUS_JSON),
            "logs": DISTILL_JOB.get_logs()[-80:],
        },
        "export": {
            "running": EXPORT_JOB.is_running(),
            "exit_code": EXPORT_JOB.last_exit_code,
            "logs": EXPORT_JOB.get_logs()[-60:],
        },
        "datasets": {
            "musdb_train": count_stem_tracks(os.path.join(musdb_root, "train")),
            "musdb_test": count_stem_tracks(os.path.join(musdb_root, "test")),
            "distill_tracks": count_stem_tracks(distill_root),
        },
        "checkpoints": list_checkpoints(ckpt_dir),
    }


@app.get("/api/scan-music")
def scan_music(folder: str = ""):
    if not folder or not os.path.isdir(folder):
        return {"ok": False, "count": 0, "lossless": 0, "lossy": 0, "size_gb": 0.0}
    lossless = 0
    lossy = 0
    total_bytes = 0
    exts_ll = {".wav", ".flac", ".aiff", ".aif"}
    exts_ls = {".mp3", ".m4a", ".ogg"}
    try:
        for root_dir, _, files in os.walk(folder):
            for fn in files:
                ext = os.path.splitext(fn)[1].lower()
                if ext in exts_ll or ext in exts_ls:
                    fp = os.path.join(root_dir, fn)
                    try:
                        sz = os.path.getsize(fp)
                    except OSError:
                        continue
                    if sz < 500_000:
                        continue
                    total_bytes += sz
                    if ext in exts_ll:
                        lossless += 1
                    else:
                        lossy += 1
    except Exception:
        pass
    return {
        "ok": True,
        "count": lossless + lossy,
        "lossless": lossless,
        "lossy": lossy,
        "size_gb": round(total_bytes / (1024 ** 3), 2),
    }


@app.post("/api/train/start")
def start_train(req: TrainStartRequest):
    if DISTILL_JOB.is_running():
        return JSONResponse({"ok": False, "error": "Đang chạy tách Teacher HTDemucs — hãy đợi xong hoặc dừng trước khi train."}, status_code=400)

    hidden, blocks, gru = (96, 6, 224) if req.model_preset == "high_2.6m" else (80, 6, 192)

    train_cmd = [
        PY_EXE,
        "-u",
        str(SCRIPT_DIR / "train_distill_causal.py"),
        "--musdb-root", req.musdb_root,
        "--distill-root", req.distill_root,
        "--ckpt-dir", req.ckpt_dir,
        "--epochs", str(req.epochs),
        "--steps-per-epoch", str(req.steps_per_epoch),
        "--batch-size", str(req.batch_size),
        "--grad-accum", str(req.grad_accum),
        "--segment-sec", str(req.segment_sec),
        "--lr", str(req.lr),
        "--workers", str(req.workers),
        "--hidden", str(hidden),
        "--num-blocks", str(blocks),
        "--gru-hidden", str(gru),
        "--max-minutes", str(req.max_minutes),
        "--save-every-minutes", str(req.save_every_minutes),
        "--cooldown-every-minutes", str(req.cooldown_every_minutes),
        "--cooldown-duration-minutes", str(req.cooldown_duration_minutes),
        "--instrumental-prob", "0.5" if req.hybrid_multitask else "0.0",
        "--max-gpu-temp", str(req.max_gpu_temp),
        "--stop-file", str(TRAIN_STOP_FILE),
        "--status-json", str(TRAIN_STATUS_JSON),
    ]
    if req.resume_file and os.path.isfile(req.resume_file):
        train_cmd += ["--resume", req.resume_file]
    if req.keep_snapshots:
        train_cmd.append("--keep-snapshots")
    if req.auto_export:
        train_cmd.append("--auto-export")

    if TRAIN_STATUS_JSON.exists():
        try:
            TRAIN_STATUS_JSON.unlink()
        except Exception:
            pass

    if req.auto_distill_first and req.raw_music_dir and os.path.isdir(req.raw_music_dir):
        distill_cmd = [
            PY_EXE,
            "-u",
            str(SCRIPT_DIR / "prepare_and_distill_htdemucs.py"),
            "--src-dir", req.raw_music_dir,
            "--out-dir", req.distill_root,
            "--max-tracks", str(req.distill_max_tracks),
            "--cooldown-every-minutes", str(req.cooldown_every_minutes),
            "--cooldown-duration-minutes", str(req.cooldown_duration_minutes),
            "--stop-file", str(TRAIN_STOP_FILE),
            "--status-json", str(DISTILL_STATUS_JSON),
        ]
        # Chain Stage 1 (HTDemucs Teacher FLAC) -> Stage 2 (Causal Band-SCNet Train) in one click
        wrapper_code = (
            "import subprocess, sys, os; "
            f"rc = subprocess.call({distill_cmd!r}); "
            f"sys.exit(rc) if (rc != 0 or os.path.isfile({str(TRAIN_STOP_FILE)!r})) else sys.exit(subprocess.call({train_cmd!r}))"
        )
        ok, msg = TRAIN_JOB.start([PY_EXE, "-u", "-c", wrapper_code], stop_file=TRAIN_STOP_FILE)
        return {"ok": ok, "message": "Bắt đầu Tách 4 Stems HTDemucs → Tự động chuyển sang Train!" if ok else msg}

    ok, msg = TRAIN_JOB.start(train_cmd, stop_file=TRAIN_STOP_FILE)
    return {"ok": ok, "message": msg}


@app.post("/api/train/stop")
def stop_train(force: bool = False):
    if force:
        ok = TRAIN_JOB.force_kill()
        return {"ok": ok, "message": "Đã dừng khẩn cấp."}
    ok = TRAIN_JOB.request_graceful_stop(TRAIN_STOP_FILE)
    return {"ok": ok, "message": "Đã yêu cầu lưu checkpoint an toàn và dừng (sẽ dừng sau ~1-2 giây)."}


@app.post("/api/distill/start")
def start_distill(req: DistillStartRequest):
    if TRAIN_JOB.is_running():
        return JSONResponse({"ok": False, "error": "Đang chạy Training — hãy dừng Training trước khi chạy Teacher HTDemucs."}, status_code=400)
    if not os.path.isdir(req.src_dir):
        return JSONResponse({"ok": False, "error": f"Thư mục nguồn không tồn tại: {req.src_dir}"}, status_code=400)

    cmd = [
        PY_EXE,
        "-u",
        str(SCRIPT_DIR / "prepare_and_distill_htdemucs.py"),
        "--src-dir", req.src_dir,
        "--out-dir", req.out_dir,
        "--max-tracks", str(req.max_tracks),
        "--max-minutes", str(req.max_minutes),
        "--cooldown-every-minutes", str(req.cooldown_every_minutes),
        "--cooldown-duration-minutes", str(req.cooldown_duration_minutes),
        "--stop-file", str(DISTILL_STOP_FILE),
        "--status-json", str(DISTILL_STATUS_JSON),
    ]
    ok, msg = DISTILL_JOB.start(cmd, stop_file=DISTILL_STOP_FILE)
    return {"ok": ok, "message": msg}


@app.post("/api/distill/stop")
def stop_distill():
    ok = DISTILL_JOB.request_graceful_stop(DISTILL_STOP_FILE)
    return {"ok": ok, "message": "Đã gửi tín hiệu dừng sau khi tách xong bài hiện tại."}


@app.post("/api/export")
def export_checkpoint(req: ExportRequest):
    if not os.path.isfile(req.ckpt_path):
        return JSONResponse({"ok": False, "error": f"Không tìm thấy checkpoint: {req.ckpt_path}"}, status_code=400)

    # Read hidden/blocks/gru from checkpoint config automatically
    import torch
    ck = torch.load(req.ckpt_path, map_location="cpu")
    cfg = ck.get("config", {"hidden": 80, "num_blocks": 6, "gru_hidden": 192})

    out_dir = REPO_ROOT / "assets" / "models" / "live_stems"
    rel_dir = REPO_ROOT / "desktop_app" / "VexalDSP.Studio" / "bin" / "Release" / "net10.0" / "assets" / "models" / "live_stems"

    inline = (
        f"import sys, os, shutil; sys.path.insert(0, r'{SCRIPT_DIR}'); "
        f"from export_causal_onnx import export_all; "
        f"export_all(out_dir=r'{out_dir}', checkpoint=r'{req.ckpt_path}', "
        f"hidden={cfg.get('hidden', 80)}, num_blocks={cfg.get('num_blocks', 6)}, gru_hidden={cfg.get('gru_hidden', 192)}, verify_frames=16); "
        + (
            f"os.makedirs(r'{rel_dir}', exist_ok=True); "
            f"[shutil.copy2(os.path.join(r'{out_dir}', f), os.path.join(r'{rel_dir}', f)) for f in ('band_scnet_causal_fp16.onnx', 'band_scnet_causal_int8.onnx')]; "
            f"print('SYNCED TO VEXALDSP RELEASE OK!')"
            if req.sync_vexaldsp
            else ""
        )
    )
    ok, msg = EXPORT_JOB.start([PY_EXE, "-u", "-c", inline])
    return {"ok": ok, "message": msg}


@app.get("/api/browse-folder")
def browse_folder():
    try:
        out = subprocess.check_output(
            [
                PY_EXE,
                "-c",
                "import tkinter as tk; from tkinter import filedialog; r = tk.Tk(); r.withdraw(); r.attributes('-topmost', True); print(filedialog.askdirectory() or '')",
            ],
            timeout=60,
        ).decode("utf-8", errors="replace").strip()
        return {"path": out}
    except Exception as ex:
        return {"path": "", "error": str(ex)}


def main():
    port = int(os.environ.get("TRAINER_UI_PORT", "8765"))
    url = f"http://127.0.0.1:{port}"
    print(f"VexalDSP Causal Stem Trainer Studio -> {url}", flush=True)
    if os.environ.get("TRAINER_UI_NO_BROWSER") != "1":
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()

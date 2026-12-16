"""
VexalDSP — Pure Local Native AI/DSP Sidecar Server.
Serves ONLY the C# Avalonia 12 Native Desktop Studio over local loopback (127.0.0.1):
- Zero HTML / Zero Browser / Zero Gradio / Zero Multipart Upload overhead
- Zero-Copy Local File Paths (/api/v2/*-local)
- Accelerated by unified Rust Core (`vexaldsp_native.pyd`, AVX2+FMA + Rayon)
- Real-Time WebSocket DDIM / Dual-GPU / VRAM Telemetry (/ws/progress/{job_id})
- Parent PID Watchdog + Clean Graceful VRAM Release (/api/shutdown)
"""

import os
import sys
import time
import uuid
import asyncio
import logging
import argparse
import threading
from typing import Dict, Any, Optional

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

_WATCHDOG_STARTED = False


def _early_parse_parent_pid() -> int:
    for idx, arg in enumerate(sys.argv):
        if arg == "--parent-pid" and idx + 1 < len(sys.argv):
            try:
                return int(sys.argv[idx + 1])
            except ValueError:
                return 0
        if arg.startswith("--parent-pid="):
            try:
                return int(arg.split("=", 1)[1])
            except ValueError:
                return 0
    return 0


def _hard_exit_now(reason: str = "") -> None:
    if reason:
        try:
            print(reason, flush=True)
        except Exception:
            pass
    # Guaranteed fallback hard exit even if CUDA/OpenVINO hangs during cleanup
    threading.Timer(1.2, lambda: os._exit(0)).start()
    try:
        if "audiosr.igpu_engine" in sys.modules:
            sys.modules["audiosr.igpu_engine"].shutdown_igpu_workers()
    except Exception:
        pass
    try:
        if "app" in sys.modules:
            sys.modules["app"].release_vram(keep_in_cpu=False)
    except Exception:
        pass
    os._exit(0)


def _start_parent_pid_watchdog(parent_pid: int):
    """
    Instant-wake OS kernel parent PID watchdog.
    Starts BEFORE heavy torch/OpenVINO imports so even closing the desktop app
    during initial boot immediately terminates Python with 0 ms polling delay.
    """
    global _WATCHDOG_STARTED
    if parent_pid <= 0 or _WATCHDOG_STARTED:
        return
    _WATCHDOG_STARTED = True

    def _watch():
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes
            SYNCHRONIZE = 0x00100000
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            INFINITE = 0xFFFFFFFF
            STILL_ACTIVE = 259

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            kernel32.OpenProcess.restype = wintypes.HANDLE
            kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            kernel32.WaitForSingleObject.restype = wintypes.DWORD
            kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
            kernel32.GetExitCodeProcess.restype = wintypes.BOOL
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
            kernel32.CloseHandle.restype = wintypes.BOOL

            h = kernel32.OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, False, int(parent_pid))
            if not h:
                # Parent already exited before sidecar finished starting
                _hard_exit_now(f"[Watchdog] Parent PID {parent_pid} already gone -> exiting immediately.")
                return
            try:
                # Block on OS kernel handle (0% CPU) until parent VexalDSP.exe terminates!
                kernel32.WaitForSingleObject(h, INFINITE)
                code = wintypes.DWORD(0)
                if not kernel32.GetExitCodeProcess(h, ctypes.byref(code)) or int(code.value) != STILL_ACTIVE:
                    _hard_exit_now(f"[Watchdog] Host process {parent_pid} exited -> releasing VRAM & shutting down.")
            finally:
                kernel32.CloseHandle(h)
        else:
            while True:
                time.sleep(1.0)
                try:
                    os.kill(parent_pid, 0)
                except OSError:
                    _hard_exit_now(f"[Watchdog] Host process {parent_pid} exited -> shutting down.")
                    return

    threading.Thread(target=_watch, name="ParentPidWatchdog", daemon=True).start()


# Arm watchdog IMMEDIATELY at startup (before slow torch/diffusers/OpenVINO imports!)
_EARLY_PARENT_PID = _early_parse_parent_pid()
if _EARLY_PARENT_PID > 0:
    _start_parent_pid_watchdog(_EARLY_PARENT_PID)

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict
import uvicorn
import numpy as np
import soundfile as sf

from genre_profiles import (
    DEFAULT_GENRE_ID,
    get_genre_profile,
    list_genre_profiles,
    suggest_genre_from_inspection,
)

# Lazy-loaded heavy AI/DSP modules so FastAPI boots & serves /api/health in < 1.5s!
_AI_STACK_LOCK = threading.Lock()
_AI_STACK_READY = False
_TORCH_MOD = None
_AUDIOSR_MOD = None
_APP_MOD = None


def _ensure_torch():
    global _TORCH_MOD
    if _TORCH_MOD is None:
        with _AI_STACK_LOCK:
            if _TORCH_MOD is None:
                import torch as _t
                _TORCH_MOD = _t
    return _TORCH_MOD


def _ensure_audiosr():
    global _AUDIOSR_MOD
    if _AUDIOSR_MOD is None:
        _ensure_torch()
        with _AI_STACK_LOCK:
            if _AUDIOSR_MOD is None:
                import audiosr as _asr
                _AUDIOSR_MOD = _asr
    return _AUDIOSR_MOD


def _ensure_app():
    global _APP_MOD, _AI_STACK_READY
    if _APP_MOD is None:
        _ensure_audiosr()
        with _AI_STACK_LOCK:
            if _APP_MOD is None:
                import app as _app
                _APP_MOD = _app
                _AI_STACK_READY = True
    return _APP_MOD


try:
    import vexaldsp_native as _rust_dsp
    _HAS_RUST_DSP = True
    _RUST_ENGINE_INFO = _rust_dsp.engine_info()
except Exception:
    _rust_dsp = None
    _HAS_RUST_DSP = False
    _RUST_ENGINE_INFO = "Python Fallback"

app = FastAPI(title="VexalDSP Native AI Sidecar", docs_url=None, redoc_url=None, openapi_url=None)

TEMP_DIR = os.path.join(_THIS_DIR, "temp_audio")
OUTPUT_DIR = os.path.join(_THIS_DIR, "output")
os.makedirs(TEMP_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


class JobProgressTracker:
    """Thread-safe progress and per-step DDIM telemetry store for active inference jobs."""

    def __init__(self, job_id: str, initial_stage: str = "Đang khởi tạo...", ddim_total: int = 30):
        self.job_id = job_id
        self._lock = threading.Lock()
        self.created_at = time.time()
        self.updated_at = self.created_at
        self._chunk_start_at = self.created_at
        self.status = "running"
        self.stage = initial_stage
        self.overall_pct = 1.0
        self.ddim_step = 0
        self.ddim_total = max(1, int(ddim_total))
        self.chunk_idx = 0
        self.chunk_total = 0
        self.channel_idx = 0
        self.total_channels = 0
        self.steps_per_sec = 0.0
        self.eta_sec: Optional[float] = None
        self.error: Optional[str] = None
        self.hybrid_active = False
        self.igpu_name: Optional[str] = None
        self.dgpu_chunks = 0
        self.igpu_chunks = 0
        self.igpu_poststage_chunks = 0
        self.active_batch_size = 1

    def __call__(self, frac: float, desc: str = ""):
        now = time.time()
        with self._lock:
            self.overall_pct = round(max(0.0, min(1.0, float(frac))) * 100.0, 1)
            if desc:
                self.stage = str(desc)
            self.updated_at = now

    def on_ddim_step(
        self,
        step: int,
        total_steps: int,
        chunk_idx: int = 1,
        total_chunks: int = 1,
        channel_idx: int = 1,
        total_channels: int = 1,
    ):
        now = time.time()
        with self._lock:
            new_chunk = (chunk_idx != self.chunk_idx) or (channel_idx != self.channel_idx)
            if new_chunk or step == 0:
                self._chunk_start_at = now
            self.ddim_step = max(0, int(step))
            self.ddim_total = max(1, int(total_steps))
            self.chunk_idx = max(1, int(chunk_idx))
            self.chunk_total = max(1, int(total_chunks))
            self.channel_idx = max(1, int(channel_idx))
            self.total_channels = max(1, int(total_channels))
            elapsed_chunk = max(0.001, now - self._chunk_start_at)
            if self.ddim_step > 0:
                self.steps_per_sec = round(self.ddim_step / elapsed_chunk, 2)
                rem_steps = max(0, self.ddim_total - self.ddim_step)
                self.eta_sec = round(rem_steps / max(0.05, self.steps_per_sec), 1)
            else:
                self.steps_per_sec = 0.0
                self.eta_sec = None
            self.updated_at = now

    def on_dual_gpu_update(self, snap: Dict[str, Any]):
        now = time.time()
        with self._lock:
            self.hybrid_active = bool(snap.get("hybrid_active", False))
            if snap.get("igpu_name"):
                self.igpu_name = str(snap["igpu_name"])
            self.dgpu_chunks = int(snap.get("dgpu_chunks", self.dgpu_chunks))
            self.igpu_chunks = int(snap.get("igpu_chunks", self.igpu_chunks))
            self.igpu_poststage_chunks = int(snap.get("igpu_poststage_chunks", self.igpu_poststage_chunks))
            self.active_batch_size = max(1, int(snap.get("active_batch_size", 1)))
            self.ddim_step = max(0, int(snap.get("ddim_step", self.ddim_step)))
            self.ddim_total = max(1, int(snap.get("ddim_total", self.ddim_total)))
            self.chunk_total = max(1, int(snap.get("total_chunks", max(1, self.chunk_total))))
            done_chunks = int(snap.get("completed_chunks", 0))
            self.chunk_idx = min(self.chunk_total, done_chunks + (0 if done_chunks >= self.chunk_total else 1))
            self.channel_idx = 1
            self.total_channels = 1
            eff_sps = float(snap.get("effective_steps_per_sec", 0.0))
            if eff_sps > 0:
                self.steps_per_sec = round(eff_sps, 2)
                rem_chunks = max(0, self.chunk_total - done_chunks)
                rem_steps_total = rem_chunks * self.ddim_total
                self.eta_sec = round(rem_steps_total / max(0.2, eff_sps), 1)
            self.updated_at = now

    def mark_done(self, stage: str = "Hoàn tất xử lý."):
        with self._lock:
            self.status = "completed"
            self.overall_pct = 100.0
            if self.ddim_total > 0 and self.ddim_step > 0:
                self.ddim_step = self.ddim_total
            self.stage = stage
            self.eta_sec = 0.0
            self.updated_at = time.time()

    def mark_error(self, err_msg: str):
        with self._lock:
            self.status = "error"
            self.error = err_msg
            self.stage = f"Lỗi: {err_msg}"
            self.updated_at = time.time()

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            elapsed = round(max(0.0, time.time() - self.created_at), 1)
            ddim_pct = round((self.ddim_step / max(1, self.ddim_total)) * 100.0, 1)
            return {
                "found": True,
                "job_id": self.job_id,
                "status": self.status,
                "stage": self.stage,
                "overall_pct": self.overall_pct,
                "ddim_step": self.ddim_step,
                "ddim_total": self.ddim_total,
                "ddim_pct": ddim_pct,
                "chunk_idx": self.chunk_idx,
                "chunk_total": self.chunk_total,
                "channel_idx": self.channel_idx,
                "total_channels": self.total_channels,
                "steps_per_sec": self.steps_per_sec,
                "eta_sec": self.eta_sec,
                "elapsed_sec": elapsed,
                "error": self.error,
                "hybrid_active": self.hybrid_active,
                "igpu_name": self.igpu_name,
                "dgpu_chunks": self.dgpu_chunks,
                "igpu_chunks": self.igpu_chunks,
                "igpu_poststage_chunks": self.igpu_poststage_chunks,
                "active_batch_size": self.active_batch_size,
            }


_JOB_STORE: Dict[str, JobProgressTracker] = {}
_JOB_LOCK = threading.Lock()


class _ProgressAccessLogFilter(logging.Filter):
    """Suppress noisy /api/progress/* polling logs so console output stays crisp."""

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        if "/api/progress/" not in msg:
            return True
        args = getattr(record, "args", None)
        if isinstance(args, tuple) and len(args) >= 5:
            try:
                return int(args[4]) >= 500
            except (TypeError, ValueError):
                pass
        return False


def _install_access_log_filter() -> None:
    access_logger = logging.getLogger("uvicorn.access")
    if not any(isinstance(f, _ProgressAccessLogFilter) for f in access_logger.filters):
        access_logger.addFilter(_ProgressAccessLogFilter())


_install_access_log_filter()


@app.on_event("startup")
async def _on_startup_install_log_filter():
    _install_access_log_filter()

    def _bg_warmup_ai_and_igpu():
        try:
            asr = _ensure_audiosr()
            asr.prewarm_igpu_from_cache(model_name="basic", enable_unet_worker=True)
        except Exception:
            pass

    threading.Thread(
        target=_bg_warmup_ai_and_igpu,
        name="LazyAIAndIGPUWarmup",
        daemon=True,
    ).start()


def _register_job(job_id: Optional[str], initial_stage: str, ddim_total: int = 30) -> JobProgressTracker:
    jid = (job_id or "").strip() or uuid.uuid4().hex
    now = time.time()
    tracker = JobProgressTracker(jid, initial_stage=initial_stage, ddim_total=ddim_total)
    with _JOB_LOCK:
        stale = [k for k, v in _JOB_STORE.items() if (now - v.updated_at) > 3600.0]
        for k in stale:
            _JOB_STORE.pop(k, None)
        _JOB_STORE[jid] = tracker
    return tracker


def _current_vram_snapshot() -> Dict[str, float]:
    t = _TORCH_MOD
    if t is None or not t.cuda.is_available():
        return {"vram_allocated_mb": 0.0, "vram_reserved_mb": 0.0}
    return {
        "vram_allocated_mb": round(t.cuda.memory_allocated(0) / (1024 ** 2), 1),
        "vram_reserved_mb": round(t.cuda.memory_reserved(0) / (1024 ** 2), 1),
    }


def _compute_waveform_peaks_from_array(audio_arr: Optional[np.ndarray], n_bins: int = 300) -> list:
    """Zero-disk peak envelope [0..1] directly from in-memory stereo/mono numpy array (< 3 ms)."""
    try:
        if audio_arr is None or getattr(audio_arr, "size", 0) == 0:
            return []
        arr = np.asarray(audio_arr, dtype=np.float32)
        if arr.ndim == 2:
            mono = np.mean(np.abs(arr), axis=1) if arr.shape[0] >= arr.shape[1] else np.mean(np.abs(arr), axis=0)
        else:
            mono = np.abs(arr)
        n = len(mono)
        if n == 0:
            return []
        bins = max(32, min(int(n_bins), n))
        trim_n = (n // bins) * bins
        if trim_n >= bins:
            peaks_arr = np.max(mono[:trim_n].reshape(bins, -1), axis=1)
        else:
            peaks_arr = mono[:bins]
        mx = float(np.max(peaks_arr)) if len(peaks_arr) > 0 else 1.0
        if mx > 1e-6:
            peaks_arr = peaks_arr / mx
        return [round(float(v), 4) for v in peaks_arr]
    except Exception:
        return []


def _compute_waveform_peaks(file_path: str, n_bins: int = 300) -> list:
    """Fast lightweight normalized peak envelope [0..1] (uses Rust Symphonia decoder when available)."""
    try:
        if not file_path or not os.path.exists(file_path):
            return []
        if _HAS_RUST_DSP:
            try:
                stereo, _, _, _, _ = _rust_dsp.decode_audio_stereo(file_path)
                mono = np.mean(np.abs(stereo), axis=1)
            except Exception:
                data, _ = sf.read(file_path, dtype="float32", always_2d=True)
                mono = np.mean(np.abs(data), axis=1)
        else:
            data, _ = sf.read(file_path, dtype="float32", always_2d=True)
            mono = np.mean(np.abs(data), axis=1)
        n = len(mono)
        if n == 0:
            return []
        bins = max(32, min(int(n_bins), n))
        trim_n = (n // bins) * bins
        if trim_n >= bins:
            peaks_arr = np.max(mono[:trim_n].reshape(bins, -1), axis=1)
        else:
            peaks_arr = mono[:bins]
        mx = float(np.max(peaks_arr)) if len(peaks_arr) > 0 else 1.0
        if mx > 1e-6:
            peaks_arr = peaks_arr / mx
        return [round(float(v), 4) for v in peaks_arr]
    except Exception:
        return []


# =============================================================================
# SYSTEM & HEALTH ENDPOINTS
# =============================================================================

@app.get("/api/health")
async def health_check():
    t = _TORCH_MOD
    cuda_ok = bool(t.cuda.is_available()) if t is not None else False
    asr = _AUDIOSR_MOD
    igpu_info = asr.get_igpu_info() if asr is not None else {
        "available": False,
        "name": None,
        "igpu_status": "warming",
        "igpu_mode": "warming",
        "igpu_reason": "Đang nạp nền PyTorch / OpenVINO...",
        "display_summary": "",
        "circuit_open": False,
    }
    vram_info = {}
    if cuda_ok and t is not None:
        vram_info = {
            "vram_allocated_mb": round(t.cuda.memory_allocated(0) / (1024 ** 2), 1),
            "vram_reserved_mb": round(t.cuda.memory_reserved(0) / (1024 ** 2), 1),
            "vram_total_mb": round(t.cuda.get_device_properties(0).total_memory / (1024 ** 2), 1),
        }
    return {
        "status": "online",
        "cuda_available": cuda_ok,
        "device_name": t.cuda.get_device_name(0) if (cuda_ok and t is not None) else ("Đang nạp GPU..." if t is None else "CPU"),
        "igpu_available": bool(igpu_info.get("available", False) and not igpu_info.get("circuit_open", False)),
        "igpu_name": igpu_info.get("name"),
        "igpu_status": igpu_info.get("igpu_status", "unavailable"),
        "igpu_mode": igpu_info.get("igpu_mode", "cuda_only"),
        "igpu_reason": igpu_info.get("igpu_reason", ""),
        "display_summary": igpu_info.get("display_summary", ""),
        "circuit_open": bool(igpu_info.get("circuit_open", False)),
        "hybrid_default": bool(cuda_ok and igpu_info.get("available", False) and not igpu_info.get("circuit_open", False)),
        "rust_dsp_available": _HAS_RUST_DSP,
        "rust_engine_info": _RUST_ENGINE_INFO,
        **vram_info,
    }


@app.post("/api/igpu/display-changed")
async def api_igpu_display_changed():
    """Recycle isolated OpenVINO Intel iGPU context cleanly after monitor plug/unplug or Win+P."""
    asr = await asyncio.to_thread(_ensure_audiosr)
    res = await asyncio.to_thread(asr.notify_display_changed, "basic", "DisplaySettingsChanged")
    return JSONResponse({"success": True, **res})


@app.post("/api/igpu/reset")
async def api_igpu_reset():
    """Clear Dual-GPU Circuit Breaker and re-initialize Intel iGPU worker cleanly."""
    asr = await asyncio.to_thread(_ensure_audiosr)
    res = await asyncio.to_thread(asr.reset_igpu_engine, "basic", "manual_reset")
    return JSONResponse({"success": True, **res})


@app.post("/api/clear-vram")
async def api_clear_vram(unload_cpu: bool = False):
    if _APP_MOD is not None:
        _APP_MOD.release_vram(keep_in_cpu=not unload_cpu)
    try:
        from stem_models import STEM_MODEL_HUB
        STEM_MODEL_HUB.release_vram()
    except Exception:
        pass
    t = _TORCH_MOD
    cuda_ok = bool(t.cuda.is_available()) if t is not None else False
    return {
        "success": True,
        "vram_allocated_mb": round(t.cuda.memory_allocated(0) / (1024 ** 2), 1) if (cuda_ok and t is not None) else 0.0,
        "vram_reserved_mb": round(t.cuda.memory_reserved(0) / (1024 ** 2), 1) if (cuda_ok and t is not None) else 0.0,
    }


@app.get("/api/genre-profiles")
async def api_get_genre_profiles():
    return JSONResponse({
        "success": True,
        "default_genre": DEFAULT_GENRE_ID,
        "profiles": list_genre_profiles(),
    })


@app.get("/api/progress/{job_id}")
async def api_get_progress(job_id: str):
    with _JOB_LOCK:
        tracker = _JOB_STORE.get(job_id)
    if tracker is None:
        return JSONResponse({
            "found": False,
            "job_id": job_id,
            "status": "pending",
            "stage": "Đang khởi tạo phiên xử lý...",
            "overall_pct": 0.0,
            "ddim_step": 0,
            "ddim_total": 0,
            "ddim_pct": 0.0,
            "chunk_idx": 0,
            "chunk_total": 0,
            "channel_idx": 0,
            "total_channels": 0,
            "steps_per_sec": 0.0,
            "eta_sec": None,
            "elapsed_sec": 0.0,
            "error": None,
        })
    return JSONResponse(tracker.snapshot())


# =============================================================================
# DESKTOP SIDECAR v2 API (Zero-Copy Local Paths + WebSocket Telemetry)
# =============================================================================

class _LocalPathBase(BaseModel):
    model_config = ConfigDict(protected_namespaces=())


class LocalInspectRequest(_LocalPathBase):
    file_path: str


class LocalUpscaleRequest(_LocalPathBase):
    file_path: str
    model_name: str = "basic"
    guidance_scale: float = 2.1
    ddim_steps: int = 30
    enable_edm: bool = True
    target_lufs: float = -8.5
    crossover_freq: float = 10000.0
    auto_crossover: bool = True
    enable_tempo_sync: bool = True
    target_bpm: str = ""
    hybrid_dual_gpu: bool = True
    chunk_batch_size: int = 6
    sampler_type: str = "ddim"
    vocoder_precision: str = "fp16_hybrid"
    genre_profile: str = DEFAULT_GENRE_ID
    high_lpf_cutoff: Optional[float] = None
    mastering_standard: Optional[str] = None
    export_sr: int = 48000
    export_subtype: str = "PCM_24"
    trim_silence: bool = True
    job_id: str = ""


class LocalMasterRequest(_LocalPathBase):
    orig_path: str
    sr_path: str
    crossover_freq: float = 14300.0
    target_lufs: float = -8.5
    enable_limiting: bool = True
    genre_profile: str = DEFAULT_GENRE_ID
    high_lpf_cutoff: Optional[float] = None
    mastering_standard: Optional[str] = None
    export_sr: int = 48000
    export_subtype: str = "PCM_24"
    trim_silence: bool = True


class LocalHybridInspectRequest(_LocalPathBase):
    hq_path: str
    visual_path: str
    target_bpm: str = ""


class LocalHybridRequest(_LocalPathBase):
    hq_path: str
    visual_path: str
    model_name: str = "basic"
    guidance_scale: float = 2.1
    ddim_steps: int = 30
    sfx_sensitivity: float = 0.65
    sfx_gain_db: float = 0.0
    unmask_depth: float = 0.18
    sub_policy: str = "smart_breakdown"
    upscale_hq_if_lossy: bool = True
    enable_tempo_sync: bool = True
    target_bpm: str = ""
    enable_edm: bool = True
    target_lufs: float = -5.0
    genre_profile: str = DEFAULT_GENRE_ID
    high_lpf_cutoff: Optional[float] = None
    job_id: str = ""


class LocalClubQcRequest(_LocalPathBase):
    original_path: Optional[str] = None
    upscaled_path: Optional[str] = None
    mastered_path: Optional[str] = None
    benchmark_profile: str = "club"
    save_json_path: Optional[str] = None


class LocalAutoFixQcRequest(_LocalPathBase):
    input_path: str
    original_path: Optional[str] = None
    upscaled_path: Optional[str] = None
    target_standard: str = "club"
    export_sr: Optional[int] = 48000
    export_subtype: Optional[str] = "PCM_24"
    high_lpf_cutoff: Optional[float] = None
    trim_silence: bool = True


@app.post("/api/v2/inspect-local")
async def api_v2_inspect_local(req: LocalInspectRequest):
    path = os.path.abspath(req.file_path)
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail=f"Không tìm thấy file: {path}")
    try:
        from audio_inspector import inspect_audio_file
        res = await asyncio.to_thread(inspect_audio_file, path)
        suggested = suggest_genre_from_inspection(res["specs"], res["tempo"], res.get("tonal"))
        peaks = await asyncio.to_thread(_compute_waveform_peaks, path, 300)
        return JSONResponse({
            "success": True,
            "file_path": path,
            "specs": res["specs"],
            "tempo": res["tempo"],
            "tonal": res.get("tonal", {}),
            "suggested_genre": suggested,
            "waveform_peaks": peaks,
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


def _schedule_bg_club_qc_export(
    original_path: Optional[str],
    upscaled_path: Optional[str],
    mastered_path: Optional[str],
    benchmark_profile: str,
    save_json_path: str,
) -> None:
    """Export qc_metadata.json asynchronously in the background without blocking HTTP response."""
    async def _run():
        try:
            from club_qc_analyzer import analyze_club_stage_qc
            await asyncio.to_thread(
                analyze_club_stage_qc,
                original_path=original_path,
                upscaled_path=upscaled_path,
                mastered_path=mastered_path,
                benchmark_profile=benchmark_profile,
                save_json_path=save_json_path,
            )
        except Exception:
            pass

    try:
        asyncio.create_task(_run())
    except RuntimeError:
        pass


@app.post("/api/v2/upscale-local")
async def api_v2_upscale_local(req: LocalUpscaleRequest):
    path = os.path.abspath(req.file_path)
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail=f"Không tìm thấy file: {path}")

    tracker = _register_job(
        req.job_id,
        initial_stage="Đang khởi tạo Pipeline 100% Dual-GPU + Rust DSP...",
        ddim_total=int(req.ddim_steps),
    )
    prof = get_genre_profile(req.genre_profile)
    eff_lpf_hz = float(req.high_lpf_cutoff) if req.high_lpf_cutoff is not None else float(prof["high_lpf_cutoff"])

    try:
        app_mod = await asyncio.to_thread(_ensure_app)
        sr_tuple, sr_out_path, master_tuple, master_out_path, qc_md, qc_dict = await asyncio.to_thread(
            app_mod.inference,
            audio_file=path,
            model_name=req.model_name,
            guidance_scale=float(req.guidance_scale),
            ddim_steps=int(req.ddim_steps),
            enable_edm_postprocess=bool(req.enable_edm),
            target_lufs=float(req.target_lufs),
            crossover_freq=float(req.crossover_freq),
            enable_tempo_sync=bool(req.enable_tempo_sync),
            target_bpm=req.target_bpm if req.target_bpm else None,
            hybrid_dual_gpu=bool(req.hybrid_dual_gpu),
            chunk_batch_size=max(1, min(8, int(req.chunk_batch_size))),
            sampler_type=str(req.sampler_type or "ddim"),
            vocoder_precision=str(req.vocoder_precision or "fp16_hybrid"),
            auto_crossover=bool(req.auto_crossover),
            genre_profile=prof["id"],
            high_lpf_cutoff=req.high_lpf_cutoff,
            mastering_standard=req.mastering_standard,
            export_sr=int(req.export_sr or 48000),
            export_subtype=str(req.export_subtype or "PCM_24"),
            trim_silence=bool(req.trim_silence),
            progress=tracker,
            return_qc_dict=True,
        )

        tracker.mark_done(f"Hoàn tất xuất VexalDSP 48kHz & Master [{prof['short_name']}]!")

        sr_abs = os.path.abspath(sr_out_path) if sr_out_path else None
        ms_abs = os.path.abspath(master_out_path) if master_out_path else None

        qc_dict = dict(qc_dict or {})
        if qc_dict:
            qc_dict["genre_id"] = prof["id"]
            qc_dict["genre_name"] = prof["name"]
            qc_dict["target_lpf_khz"] = round(eff_lpf_hz / 1000.0, 1)
            qc_dict["true_peak_mode"] = prof["true_peak_mode"]
            qc_dict["target_lufs"] = round(float(req.target_lufs), 1)

        # Compute waveform peaks directly from in-RAM master/SR array (0 disk I/O!)
        in_mem_audio = master_tuple[1] if (master_tuple is not None and len(master_tuple) >= 2) else (
            sr_tuple[1] if (sr_tuple is not None and len(sr_tuple) >= 2) else None
        )
        out_peaks = _compute_waveform_peaks_from_array(in_mem_audio, 300) if in_mem_audio is not None else []

        def _fmt_out_label(p):
            if not p:
                return None
            parent = os.path.basename(os.path.dirname(p))
            base = os.path.basename(p)
            return f"{parent}/{base}" if parent and parent.lower() != "output" else base

        # Auto-export standardized `qc_metadata.json` in background (never blocks HTTP response!)
        qc_meta_path = None
        anchor_out = ms_abs if (ms_abs and os.path.exists(ms_abs)) else sr_abs
        if anchor_out:
            qc_meta_path = os.path.join(os.path.dirname(anchor_out), "qc_metadata.json")
            _schedule_bg_club_qc_export(
                original_path=path,
                upscaled_path=sr_abs,
                mastered_path=ms_abs if (ms_abs and os.path.exists(ms_abs)) else None,
                benchmark_profile="stage" if str(req.mastering_standard or "").lower() in ("stage", "festival") else "club",
                save_json_path=qc_meta_path,
            )

        return JSONResponse({
            "success": True,
            "job_id": tracker.job_id,
            "sr_file_path": sr_abs,
            "sr_filename": _fmt_out_label(sr_abs),
            "master_file_path": ms_abs,
            "master_filename": _fmt_out_label(ms_abs),
            "has_master": bool(ms_abs and os.path.exists(ms_abs)),
            "qc_metrics": qc_dict,
            "qc_markdown": qc_md,
            "qc_metadata_path": qc_meta_path,
            "output_peaks": out_peaks,
            "orig_integrated_lufs": qc_dict.get("orig_integrated_lufs"),
            "sr_integrated_lufs": qc_dict.get("sr_integrated_lufs"),
            "master_integrated_lufs": qc_dict.get("integrated_lufs"),
        })
    except Exception as e:
        tracker.mark_error(str(e))
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v2/master-local")
async def api_v2_master_local(req: LocalMasterRequest):
    orig_abs = os.path.abspath(req.orig_path)
    sr_abs = os.path.abspath(req.sr_path)
    if not os.path.isfile(orig_abs) or not os.path.isfile(sr_abs):
        raise HTTPException(status_code=404, detail="Không tìm thấy File Gốc hoặc File 48 kHz.")

    prof = get_genre_profile(req.genre_profile)
    eff_lpf_hz = float(req.high_lpf_cutoff) if req.high_lpf_cutoff is not None else float(prof["high_lpf_cutoff"])
    try:
        from edm_postprocess import (
            run_edm_mastering_postprocess,
            create_timestamped_output_dir,
            sanitize_output_name,
        )

        def _run_standalone_fast():
            eff_lpf = (
                float(np.clip(float(req.high_lpf_cutoff), 16500.0, 24000.0))
                if (req.high_lpf_cutoff is not None and str(req.high_lpf_cutoff).strip() != "")
                else float(prof["high_lpf_cutoff"])
            )
            raw_base = os.path.splitext(os.path.basename(orig_abs))[0]
            base_name = sanitize_output_name(raw_base)
            out_dir = create_timestamped_output_dir(OUTPUT_DIR, base_name)
            ms_path = os.path.join(out_dir, f"MASTER_{base_name}.wav")
            eff_exp_sr = int(req.export_sr) if int(req.export_sr or 48000) in (44100, 48000) else 48000
            eff_exp_sub = str(req.export_subtype or "PCM_24")
            if eff_exp_sub not in ("PCM_16", "PCM_24"):
                eff_exp_sub = "PCM_16" if eff_exp_sr == 44100 else "PCM_24"
            eff_std = str(req.mastering_standard or prof.get("mastering_standard", "club")).lower()
            m_audio, qc_m, qc_md = run_edm_mastering_postprocess(
                original_audio=orig_abs,
                sr_audio=sr_abs,
                output_path=ms_path,
                crossover_freq=float(req.crossover_freq),
                target_lufs=float(req.target_lufs),
                ceiling_dbtp=-0.38 if eff_std in ("stage", "festival") else -1.00,
                high_lpf_cutoff=eff_lpf,
                enable_limiting=bool(req.enable_limiting),
                export_sr=eff_exp_sr,
                export_subtype=eff_exp_sub,
                sr=48000,
                genre_profile=prof["id"],
                mastering_standard=req.mastering_standard,
                trim_silence=bool(req.trim_silence),
            )
            return m_audio, ms_path, qc_md, qc_m

        master_audio, master_out_path, qc_md, qc_dict = await asyncio.to_thread(_run_standalone_fast)
        ms_abs = os.path.abspath(master_out_path)
        qc_dict = dict(qc_dict or {})
        qc_dict["genre_id"] = prof["id"]
        qc_dict["genre_name"] = prof["name"]
        qc_dict["target_lpf_khz"] = round(eff_lpf_hz / 1000.0, 1)
        qc_dict["true_peak_mode"] = prof["true_peak_mode"]
        qc_dict["target_lufs"] = round(float(req.target_lufs), 1)
        out_peaks = _compute_waveform_peaks_from_array(master_audio, 300)

        ms_parent = os.path.basename(os.path.dirname(ms_abs))
        ms_label = f"{ms_parent}/{os.path.basename(ms_abs)}" if ms_parent and ms_parent.lower() != "output" else os.path.basename(ms_abs)

        qc_meta_path = os.path.join(os.path.dirname(ms_abs), "qc_metadata.json")
        _schedule_bg_club_qc_export(
            original_path=orig_abs,
            upscaled_path=sr_abs,
            mastered_path=ms_abs,
            benchmark_profile="stage" if str(req.mastering_standard or "").lower() in ("stage", "festival") else "club",
            save_json_path=qc_meta_path,
        )

        return JSONResponse({
            "success": True,
            "master_file_path": ms_abs,
            "master_filename": ms_label,
            "qc_metrics": qc_dict,
            "qc_markdown": qc_md,
            "qc_metadata_path": qc_meta_path,
            "output_peaks": out_peaks,
            "orig_integrated_lufs": qc_dict.get("orig_integrated_lufs"),
            "sr_integrated_lufs": qc_dict.get("sr_integrated_lufs"),
            "master_integrated_lufs": qc_dict.get("integrated_lufs"),
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v2/inspect-hybrid-local")
async def api_v2_inspect_hybrid_local(req: LocalHybridInspectRequest):
    hq_abs = os.path.abspath(req.hq_path)
    vis_abs = os.path.abspath(req.visual_path)
    if not os.path.isfile(hq_abs) or not os.path.isfile(vis_abs):
        raise HTTPException(status_code=404, detail="Không tìm thấy Nguồn A hoặc Nguồn B.")
    parsed_bpm = None
    if req.target_bpm and str(req.target_bpm).strip():
        try:
            val = float(str(req.target_bpm).strip())
            if 60.0 <= val <= 200.0:
                parsed_bpm = val
        except ValueError:
            parsed_bpm = None
    try:
        from hybrid_fusion import inspect_hybrid_pair
        res = await asyncio.to_thread(inspect_hybrid_pair, hq_abs, vis_abs, parsed_bpm)
        return JSONResponse({"success": True, **res})
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v2/hybrid-local")
async def api_v2_hybrid_local(req: LocalHybridRequest):
    hq_abs = os.path.abspath(req.hq_path)
    vis_abs = os.path.abspath(req.visual_path)
    if not os.path.isfile(hq_abs) or not os.path.isfile(vis_abs):
        raise HTTPException(status_code=404, detail="Không tìm thấy Nguồn A hoặc Nguồn B.")

    tracker = _register_job(
        req.job_id,
        initial_stage="Đang khởi tạo Hợp Nhất Đa Nguồn (Rust DSP + Dual-GPU)...",
        ddim_total=int(req.ddim_steps),
    )
    parsed_bpm = None
    if req.target_bpm and str(req.target_bpm).strip():
        try:
            val = float(str(req.target_bpm).strip())
            if 60.0 <= val <= 200.0:
                parsed_bpm = val
        except ValueError:
            parsed_bpm = None

    def _run_hyb():
        app_mod = _ensure_app()
        from hybrid_fusion import run_hybrid_visual_fusion
        audiosr_model = app_mod.get_or_load_model(model_name=req.model_name)
        try:
            return run_hybrid_visual_fusion(
                hq_file=hq_abs,
                visual_file=vis_abs,
                audiosr_model=audiosr_model,
                process_channel_fn=app_mod.process_audio_channel,
                model_name=req.model_name,
                guidance_scale=float(req.guidance_scale),
                ddim_steps=int(req.ddim_steps),
                sfx_sensitivity=float(req.sfx_sensitivity),
                sfx_gain_db=float(req.sfx_gain_db),
                unmask_depth=float(req.unmask_depth),
                sub_policy=str(req.sub_policy),
                upscale_hq_if_lossy=bool(req.upscale_hq_if_lossy),
                enable_tempo_sync=bool(req.enable_tempo_sync),
                target_bpm=parsed_bpm,
                enable_edm_mastering=bool(req.enable_edm),
                target_lufs=float(req.target_lufs),
                genre_profile=req.genre_profile,
                high_lpf_cutoff=req.high_lpf_cutoff,
                progress=tracker,
            )
        finally:
            app_mod.schedule_idle_vram_offload()

    try:
        res = await asyncio.to_thread(_run_hyb)
        tracker.mark_done("Hoàn tất Hợp Nhất HQ + Visual Effect!")
        return JSONResponse({
            "success": True,
            "job_id": tracker.job_id,
            "stem_sfx_path": os.path.abspath(res["stem_sfx_path"]) if res.get("stem_sfx_path") else None,
            "hybrid_sr_path": os.path.abspath(res["hybrid_sr_path"]) if res.get("hybrid_sr_path") else None,
            "master_file_path": os.path.abspath(res["master_path"]) if res.get("master_path") else None,
            "video_master_path": os.path.abspath(res["video_master_path"]) if res.get("video_master_path") else None,
            "qc_metrics": res.get("qc_metrics", {}),
            "qc_markdown": res.get("qc_markdown", ""),
            "fusion_diagnostics": res.get("fusion_diagnostics", {}),
        })
    except Exception as e:
        tracker.mark_error(str(e))
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.websocket("/ws/progress/{job_id}")
async def ws_progress(websocket: WebSocket, job_id: str):
    await websocket.accept()
    try:
        while True:
            with _JOB_LOCK:
                tracker = _JOB_STORE.get(job_id)
            if tracker is None:
                payload = {
                    "found": False,
                    "job_id": job_id,
                    "status": "pending",
                    "stage": "Đang khởi tạo tiến trình...",
                    "overall_pct": 0.0,
                    "ddim_step": 0,
                    "ddim_total": 0,
                    "steps_per_sec": 0.0,
                    **_current_vram_snapshot(),
                }
            else:
                payload = {**tracker.snapshot(), **_current_vram_snapshot()}
            await websocket.send_json(payload)
            if payload.get("status") in ("completed", "error"):
                break
            await asyncio.sleep(0.12)
    except (WebSocketDisconnect, Exception):
        pass


@app.post("/api/v2/club-qc-analyze")
async def api_v2_club_qc_analyze(req: LocalClubQcRequest):
    orig_p = os.path.abspath(req.original_path) if req.original_path and os.path.isfile(req.original_path) else None
    up_p = os.path.abspath(req.upscaled_path) if req.upscaled_path and os.path.isfile(req.upscaled_path) else None
    mast_p = os.path.abspath(req.mastered_path) if req.mastered_path and os.path.isfile(req.mastered_path) else None

    if not orig_p and not up_p and not mast_p:
        raise HTTPException(status_code=404, detail="Không tìm thấy file âm thanh hợp lệ để kiểm định Club/Stage QC.")

    save_p = os.path.abspath(req.save_json_path) if req.save_json_path else None
    try:
        from club_qc_analyzer import analyze_club_stage_qc
        report = await asyncio.to_thread(
            analyze_club_stage_qc,
            original_path=orig_p,
            upscaled_path=up_p,
            mastered_path=mast_p,
            benchmark_profile=req.benchmark_profile,
            save_json_path=save_p,
        )
        return JSONResponse({"success": True, **report})
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v2/auto-fix-qc-local")
async def api_v2_auto_fix_qc_local(req: LocalAutoFixQcRequest):
    in_abs = os.path.abspath(req.input_path)
    if not os.path.isfile(in_abs):
        raise HTTPException(status_code=404, detail=f"Không tìm thấy file cần chuẩn hóa: {in_abs}")

    orig_p = os.path.abspath(req.original_path) if req.original_path and os.path.isfile(req.original_path) else None
    up_p = os.path.abspath(req.upscaled_path) if req.upscaled_path and os.path.isfile(req.upscaled_path) else None
    raw_std = str(req.target_standard or "club").strip().lower()
    std_key = (
        "stage" if raw_std in ("stage", "festival") else
        "streaming_norm" if raw_std in ("streaming_norm", "spotify") else
        "streaming_loud" if raw_std in ("streaming", "streaming_loud") else
        "club"
    )

    try:
        from edm_postprocess import run_standalone_qc_autofix
        from club_qc_analyzer import analyze_club_stage_qc
        fix_res = await asyncio.to_thread(
            run_standalone_qc_autofix,
            input_path=in_abs,
            target_standard=std_key,
            orig_path=orig_p,
            export_sr=req.export_sr,
            export_subtype=req.export_subtype,
            high_lpf_cutoff=req.high_lpf_cutoff,
            trim_silence=bool(req.trim_silence),
        )
        fixed_path = str(fix_res["output_path"])
        qc_meta_path = os.path.join(os.path.dirname(fixed_path), "qc_metadata.json")
        # Compare against Slot A original (or the pre-fix file if Slot A wasn't loaded!)
        ref_orig = orig_p if orig_p else in_abs
        report = await asyncio.to_thread(
            analyze_club_stage_qc,
            original_path=ref_orig,
            upscaled_path=up_p,
            mastered_path=fixed_path,
            benchmark_profile="stage" if std_key == "stage" else "club",
            save_json_path=qc_meta_path,
        )
        peaks = _compute_waveform_peaks_from_array(fix_res.get("fixed_audio"), 300)
        if not peaks:
            peaks = await asyncio.to_thread(_compute_waveform_peaks, fixed_path, 300)
        return JSONResponse({
            "success": True,
            "fixed_file_path": fixed_path,
            "fixed_filename": str(fix_res["output_filename"]),
            "target_standard": std_key,
            "export_sr": int(fix_res["export_sr"]),
            "export_subtype": str(fix_res["export_subtype"]),
            "output_peaks": peaks,
            "qc_report": report,
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/shutdown")
async def api_shutdown():
    def _delayed_exit():
        time.sleep(0.15)
        _hard_exit_now("[Sidecar] Graceful /api/shutdown received -> releasing VRAM & exiting.")

    threading.Thread(target=_delayed_exit, name="SidecarShutdown", daemon=True).start()
    return JSONResponse({"success": True, "message": "Shutting down sidecar cleanly..."})


# =============================================================================
# MODULE 1 (LIVE STEMS FOR TAB TEST) & MODULE 2 (SAMPLE / STEM EXTRACTOR)
# =============================================================================

_STEM_EVENT_LOCK = threading.Lock()
_STEM_EVENT_LOG: Dict[str, list] = {}


class LocalStemSeparateRequest(BaseModel):
    file_path: str
    preset: str = "fast_4stem"
    job_id: str = ""
    progressive: bool = True
    chunk_sec: float = 10.0
    use_residual: bool = True
    post_denoise: bool = False
    shifts: int = 0


class DetectSlicesRequest(BaseModel):
    stem_path: str
    mode: str = "transients"
    sensitivity: float = 0.55
    min_slice_ms: float = 120.0
    max_slices: int = 32
    bpm: float = 0.0
    bars_per_slice: int = 4
    start_sec: float = 0.0
    end_sec: float = 0.0


class ExportSamplesRequest(BaseModel):
    source_name: str = "Track"
    stem_label: str = "Drums"
    stem_paths: list = []
    stem_gains_db: Optional[list] = None
    residual_path: Optional[str] = None
    residual_gain: float = 0.0
    slices: list = []
    output_dir: Optional[str] = None
    format: str = "wav24"
    fade_ms: float = 3.0
    normalize_peak_db: Optional[float] = None
    bpm: float = 0.0


@app.get("/api/v2/stems/models")
async def api_v2_stems_models():
    from stem_models import STEM_MODEL_HUB
    STEM_MODEL_HUB.locator.refresh()
    return JSONResponse(STEM_MODEL_HUB.locator.inventory_payload())


@app.post("/api/v2/stems/separate-local")
async def api_v2_stems_separate_local(req: LocalStemSeparateRequest):
    from stem_separator import separate_track_progressive

    in_abs = os.path.abspath(req.file_path)
    if not os.path.isfile(in_abs):
        raise HTTPException(status_code=404, detail=f"Không tìm thấy file âm thanh: {in_abs}")

    job_id = (req.job_id or uuid.uuid4().hex[:12]).strip()
    with _STEM_EVENT_LOCK:
        _STEM_EVENT_LOG[job_id] = []

    def _push_event(ev: Dict[str, Any]):
        with _STEM_EVENT_LOCK:
            log = _STEM_EVENT_LOG.setdefault(job_id, [])
            log.append(ev)

    try:
        res = await asyncio.to_thread(
            separate_track_progressive,
            file_path=in_abs,
            temp_root=TEMP_DIR,
            preset=req.preset,
            job_id=job_id,
            progressive=bool(req.progressive),
            chunk_sec=float(req.chunk_sec),
            use_residual=bool(req.use_residual),
            shifts=int(req.shifts),
            on_event=_push_event,
        )
        return JSONResponse({"success": True, **res})
    except Exception as e:
        import traceback
        traceback.print_exc()
        _push_event({
            "type": "error",
            "job_id": job_id,
            "progress": 1.0,
            "stage": "ERROR",
            "message": str(e),
            "error": str(e),
        })
        raise HTTPException(status_code=500, detail=str(e))


@app.websocket("/ws/stems/{job_id}")
async def ws_stems_progress(websocket: WebSocket, job_id: str):
    await websocket.accept()
    cursor = 0
    try:
        while True:
            batch = []
            with _STEM_EVENT_LOCK:
                log = _STEM_EVENT_LOG.get(job_id)
                if log and cursor < len(log):
                    batch = log[cursor:]
                    cursor = len(log)

            done = False
            for ev in batch:
                await websocket.send_json(ev)
                if ev.get("type") in ("completed", "error"):
                    done = True
            if done:
                break
            await asyncio.sleep(0.08)
    except (WebSocketDisconnect, Exception):
        pass


@app.post("/api/v2/stems/detect-slices")
async def api_v2_stems_detect_slices(req: DetectSlicesRequest):
    from stem_separator import detect_stem_slices

    try:
        res = await asyncio.to_thread(
            detect_stem_slices,
            stem_path=req.stem_path,
            mode=req.mode,
            sensitivity=req.sensitivity,
            min_slice_ms=req.min_slice_ms,
            max_slices=req.max_slices,
            bpm=req.bpm,
            bars_per_slice=req.bars_per_slice,
            start_sec=req.start_sec,
            end_sec=req.end_sec,
        )
        return JSONResponse({"success": True, **res})
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v2/stems/export-samples")
async def api_v2_stems_export_samples(req: ExportSamplesRequest):
    from stem_separator import export_stem_samples

    try:
        res = await asyncio.to_thread(
            export_stem_samples,
            source_name=req.source_name,
            stem_label=req.stem_label,
            stem_paths=req.stem_paths,
            slices=req.slices,
            default_output_root=OUTPUT_DIR,
            stem_gains_db=req.stem_gains_db,
            residual_path=req.residual_path,
            residual_gain=req.residual_gain,
            output_dir=req.output_dir,
            fmt=req.format,
            fade_ms=req.fade_ms,
            normalize_peak_db=req.normalize_peak_db,
            bpm=req.bpm,
        )
        return JSONResponse({"success": True, **res})
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.websocket("/ws/live-stems")
async def ws_live_stems(websocket: WebSocket):
    """
    Binary low-latency WebSocket for Module 1 (`TAB TEST -> LIVE SYSTEM AUDIO -> LIVE STEMS`).
    - Text JSON messages configure/switch mode (`4stem_htdemucs` / `2stem_mdx`).
    - Binary messages carry raw interleaved float32 stereo PCM hops and return multi-stem binary frames.
    """
    import json as _json
    from live_stem_worker import LiveStemStreamProcessor

    await websocket.accept()
    processor: Optional[LiveStemStreamProcessor] = None
    try:
        while True:
            msg = await websocket.receive()
            if msg.get("type") == "websocket.disconnect":
                break

            text_data = msg.get("text")
            if text_data is not None:
                try:
                    cmd = _json.loads(text_data)
                except Exception:
                    continue
                ctype = cmd.get("type", "")
                if ctype in ("config", "switch_mode"):
                    mode = str(cmd.get("mode", "4stem_htdemucs"))
                    sr = int(cmd.get("sample_rate", 48000))
                    hop = int(cmd.get("hop_frames", 12288))
                    processor = await asyncio.to_thread(
                        LiveStemStreamProcessor,
                        mode=mode,
                        sample_rate=sr,
                        hop_frames=hop,
                    )
                    await websocket.send_json(processor.config_summary())
                continue

            bin_data = msg.get("bytes")
            if bin_data is not None and processor is not None:
                out_bytes = await asyncio.to_thread(processor.process_hop_bytes, bin_data)
                if out_bytes:
                    await websocket.send_bytes(out_bytes)
    except (WebSocketDisconnect, Exception) as e:
        if not isinstance(e, WebSocketDisconnect):
            try:
                await websocket.send_json({"type": "error", "message": str(e)})
            except Exception:
                pass


def main():
    parser = argparse.ArgumentParser(description="VexalDSP Native AI/DSP Local Sidecar")
    parser.add_argument("--host", default="127.0.0.1", help="Local loopback host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=7860, help="Local RPC port (default: 7860)")
    parser.add_argument("--parent-pid", type=int, default=0, help="Hosting C# Avalonia PID watchdog")
    args = parser.parse_args()

    if args.parent_pid > 0:
        _start_parent_pid_watchdog(args.parent_pid)

    print(f"\n=======================================================")
    print(f"🚀 VEXALDSP TRI-NATIVE AI SIDECAR (ZERO-HTML)")
    print(f"🦀 DSP Core:  {_RUST_ENGINE_INFO}")
    print(f"🌐 Local IPC: http://{args.host}:{args.port}")
    print(f"📁 Output:    {OUTPUT_DIR}")
    if args.parent_pid > 0:
        print(f"🛡️ Host PID:  {args.parent_pid}")
    print(f"=======================================================\n", flush=True)

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()

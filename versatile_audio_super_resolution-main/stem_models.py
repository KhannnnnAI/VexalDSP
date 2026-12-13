"""
Shared UVR Model Locator, Smart VRAM Coordinator & GPU Stem Inference Runners.

Directly reuses installed weights from Ultimate Vocal Remover (`models/`) with ZERO re-downloads:
- HTDemucs v4 (4-Stem: Vocals, Drums, Bass, Other) via PyTorch CUDA FP16
- MDX-Net HQ3 (2-Stem: Vocals, Instrumental) via ONNX Runtime CUDA
- VR DeNoise / DeNoise-Lite (optional clean-up metadata detection)

Shared by BOTH:
- Module 1: `live_stem_worker.py` (Real-Time Live Stems in Tab TEST -> LIVE SYSTEM AUDIO)
- Module 2: `stem_separator.py` (Studio Sample & Stem Extractor in Tab SAMPLES)
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.signal import resample_poly

DEFAULT_UVR_ROOT = os.environ.get(
    "UVR_MODELS_ROOT",
    os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Ultimate Vocal Remover"),
)

# Canonical 4-stem display order across Python, Rust StemMixerEngine, and C# UI
CANONICAL_4STEM_ORDER = ["vocals", "drums", "bass", "other"]
CANONICAL_2STEM_ORDER = ["vocals", "instrumental"]


def _uvr_tail_md5(file_path: str) -> str:
    """Compute UVR's signature MD5 hash of the last 10 MB of a model file."""
    h = hashlib.md5()
    with open(file_path, "rb") as f:
        try:
            f.seek(-10000 * 1024, os.SEEK_END)
        except OSError:
            f.seek(0)
        h.update(f.read())
    return h.hexdigest()


def resample_stereo(audio_2xn: np.ndarray, orig_sr: int, target_sr: int, target_frames: Optional[int] = None) -> np.ndarray:
    """High-precision polyphase stereo resampler for shape `(2, N)` float32."""
    x = np.asarray(audio_2xn, dtype=np.float32)
    if x.ndim == 1:
        x = np.stack([x, x], axis=0)
    if orig_sr == target_sr:
        out = x
    else:
        from math import gcd
        g = gcd(int(orig_sr), int(target_sr))
        up = int(target_sr) // g
        down = int(orig_sr) // g
        out = resample_poly(x, up, down, axis=1).astype(np.float32, copy=False)

    if target_frames is not None:
        cur = out.shape[1]
        if cur > target_frames:
            out = out[:, :target_frames]
        elif cur < target_frames:
            out = np.pad(out, ((0, 0), (0, target_frames - cur)), mode="constant")
    return np.ascontiguousarray(out, dtype=np.float32)


@dataclass
class UvrModelEntry:
    id: str
    name: str
    arch: str  # "htdemucs" | "mdx_onnx" | "vr"
    path: str
    size_mb: float
    stems: List[str]
    params: Dict = field(default_factory=dict)
    available: bool = True

    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "name": self.name,
            "arch": self.arch,
            "path": self.path,
            "size_mb": round(self.size_mb, 2),
            "stems": self.stems,
            "available": self.available,
        }


class UvrModelLocator:
    """Scans Ultimate Vocal Remover's local `models/` folder and resolves exact weights + params."""

    def __init__(self, uvr_root: str = DEFAULT_UVR_ROOT):
        self.uvr_root = uvr_root
        self.models_dir = os.path.join(uvr_root, "models")
        self._inventory: Dict[str, UvrModelEntry] = {}
        self.refresh()

    def refresh(self) -> Dict[str, UvrModelEntry]:
        inv: Dict[str, UvrModelEntry] = {}

        # 1. Demucs v4 HTDemucs (4-stem or 6-stem)
        demucs_repo = os.path.join(self.models_dir, "Demucs_Models", "v3_v4_repo")
        if os.path.isdir(demucs_repo):
            for fn in sorted(os.listdir(demucs_repo)):
                if not fn.endswith(".th"):
                    continue
                fp = os.path.join(demucs_repo, fn)
                sz = os.path.getsize(fp) / (1024 * 1024)
                # Detect 4-stem vs 6-stem by known checkpoint hash / filename
                is_6s = "5c90dfd2" in fn.lower() or "6s" in fn.lower()
                stems = (
                    ["vocals", "drums", "bass", "other", "guitar", "piano"]
                    if is_6s
                    else list(CANONICAL_4STEM_ORDER)
                )
                key = "htdemucs_6s" if is_6s else "htdemucs_4s"
                if key not in inv:
                    inv[key] = UvrModelEntry(
                        id=key,
                        name="HTDemucs v4 (6-Stem)" if is_6s else "HTDemucs v4 (4-Stem)",
                        arch="htdemucs",
                        path=fp,
                        size_mb=sz,
                        stems=stems,
                    )

        # 2. MDX-Net ONNX models + model_data.json
        mdx_dir = os.path.join(self.models_dir, "MDX_Net_Models")
        mdx_meta: Dict = {}
        mdx_json = os.path.join(mdx_dir, "model_data", "model_data.json")
        if os.path.isfile(mdx_json):
            try:
                with open(mdx_json, "r", encoding="utf-8") as f:
                    mdx_meta = json.load(f)
            except Exception:
                mdx_meta = {}

        if os.path.isdir(mdx_dir):
            for fn in sorted(os.listdir(mdx_dir)):
                if not fn.endswith(".onnx"):
                    continue
                fp = os.path.join(mdx_dir, fn)
                sz = os.path.getsize(fp) / (1024 * 1024)
                h = _uvr_tail_md5(fp)
                meta = mdx_meta.get(h, {})
                primary = str(meta.get("primary_stem", "Instrumental"))
                params = {
                    "n_fft": int(meta.get("mdx_n_fft_scale_set", 6144)),
                    "dim_f": int(meta.get("mdx_dim_f_set", 3072)),
                    "dim_t_pow": int(meta.get("mdx_dim_t_set", 8)),
                    "hop_length": 1024,
                    "compensate": float(meta.get("compensate", 1.022)),
                    "primary_stem": primary,
                }
                entry_id = "mdx_inst_hq3" if "inst_hq" in fn.lower() else f"mdx_{os.path.splitext(fn)[0].lower()}"
                inv[entry_id] = UvrModelEntry(
                    id=entry_id,
                    name=os.path.splitext(fn)[0],
                    arch="mdx_onnx",
                    path=fp,
                    size_mb=sz,
                    stems=list(CANONICAL_2STEM_ORDER),
                    params=params,
                )

        # 3. VR models (for inventory visibility)
        vr_dir = os.path.join(self.models_dir, "VR_Models")
        if os.path.isdir(vr_dir):
            for fn in sorted(os.listdir(vr_dir)):
                if not fn.endswith(".pth"):
                    continue
                fp = os.path.join(vr_dir, fn)
                sz = os.path.getsize(fp) / (1024 * 1024)
                low = fn.lower()
                stems = ["noise", "no_noise"] if "denoise" in low else ["vocals", "instrumental"]
                entry_id = f"vr_{os.path.splitext(fn)[0].lower()}"
                inv[entry_id] = UvrModelEntry(
                    id=entry_id,
                    name=os.path.splitext(fn)[0],
                    arch="vr",
                    path=fp,
                    size_mb=sz,
                    stems=stems,
                )

        self._inventory = inv
        return inv

    def get(self, key: str) -> Optional[UvrModelEntry]:
        return self._inventory.get(key)

    def first_mdx(self) -> Optional[UvrModelEntry]:
        if "mdx_inst_hq3" in self._inventory:
            return self._inventory["mdx_inst_hq3"]
        for v in self._inventory.values():
            if v.arch == "mdx_onnx":
                return v
        return None

    def first_htdemucs(self) -> Optional[UvrModelEntry]:
        if "htdemucs_4s" in self._inventory:
            return self._inventory["htdemucs_4s"]
        if "htdemucs_6s" in self._inventory:
            return self._inventory["htdemucs_6s"]
        return None

    def inventory_payload(self) -> Dict:
        has_cuda = torch.cuda.is_available()
        dev_name = torch.cuda.get_device_name(0) if has_cuda else "CPU"
        onnx_cuda = False
        try:
            import onnxruntime as ort
            onnx_cuda = "CUDAExecutionProvider" in ort.get_available_providers()
        except Exception:
            onnx_cuda = False

        has_ht = self.first_htdemucs() is not None
        has_mdx = self.first_mdx() is not None

        presets = [
            {
                "id": "fast_4stem",
                "name": "HTDemucs v4 (4-Stem Fast)",
                "description": "Tách nhanh 4 lớp Vocals / Drums / Bass / Other bằng HTDemucs GPU FP16 (~5-8s/bài).",
                "stems": list(CANONICAL_4STEM_ORDER),
                "available": has_ht,
            },
            {
                "id": "hq_hybrid_4stem",
                "name": "HQ Hybrid (MDX-HQ3 + HTDemucs)",
                "description": "2-Pass chuẩn UVR Pro: MDX-HQ3 tách Vocal siêu sạch, rồi HTDemucs tách Drums / Bass / Other từ Instrumental.",
                "stems": list(CANONICAL_4STEM_ORDER),
                "available": has_ht and has_mdx,
            },
            {
                "id": "vocal_2stem_hq",
                "name": "MDX-Net Inst HQ3 (2-Stem Vocal/Inst)",
                "description": "Tách siêu sạch Vocals / Instrumental bằng ONNX Runtime CUDA (~3-5s/bài).",
                "stems": list(CANONICAL_2STEM_ORDER),
                "available": has_mdx,
            },
        ]

        return {
            "uvr_root": self.uvr_root,
            "cuda_available": has_cuda,
            "onnx_cuda": onnx_cuda,
            "device_name": dev_name,
            "models": [m.to_dict() for m in self._inventory.values()],
            "presets": presets,
        }


def _offload_audiosr_if_loaded() -> None:
    """Safely offload AudioSR Diffusion from RTX 4060 VRAM before loading Stem engines (prevents 8GB OOM)."""
    try:
        if "app" in sys.modules and hasattr(sys.modules["app"], "release_vram"):
            sys.modules["app"].release_vram(keep_in_cpu=True)
    except Exception:
        pass
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class HTDemucsRunner:
    """Cached PyTorch CUDA FP16 runner for UVR's HTDemucs v4 checkpoint."""

    def __init__(self, model_entry: UvrModelEntry):
        self.entry = model_entry
        self._lock = threading.RLock()
        self._model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_sr = 44100
        self.sources: List[str] = ["drums", "bass", "other", "vocals"]

    def _ensure_loaded(self):
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            _offload_audiosr_if_loaded()
            from demucs.states import load_model
            t0 = time.perf_counter()
            model = load_model(self.entry.path)
            model.eval()
            model.to(self.device)
            self.model_sr = int(getattr(model, "samplerate", 44100))
            self.sources = [str(s).lower() for s in getattr(model, "sources", ["drums", "bass", "other", "vocals"])]
            self._model = model
            print(
                f"[StemModels] Loaded {self.entry.name} ({self.sources}) on {self.device} in {time.perf_counter()-t0:.2f}s",
                flush=True,
            )
            return self._model

    def unload(self):
        with self._lock:
            if self._model is not None:
                try:
                    self._model.to("cpu")
                except Exception:
                    pass
                self._model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def infer_window_fp16(self, audio_44k_2xn: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Ultra-fast single-window FP16 forward pass for real-time Live Stems (no shifts, ~95ms on RTX 4060).
        Input: `(2, N)` float32 @ 44.1 kHz (N <= 343980, ~7.8s).
        Returns dict keyed by canonical stem name (`vocals`, `drums`, `bass`, `other`) each `(2, N)` float32.
        """
        model = self._ensure_loaded()
        x_np = np.ascontiguousarray(audio_44k_2xn, dtype=np.float32)
        orig_len = x_np.shape[1]

        # Standardize like demucs.apply for numerical stability
        ref_mean = float(x_np.mean())
        ref_std = float(x_np.std())
        if ref_std < 1e-6:
            return {k: np.zeros_like(x_np) for k in CANONICAL_4STEM_ORDER}

        with self._lock:
            x_t = torch.from_numpy((x_np - ref_mean) / (ref_std + 1e-8)).unsqueeze(0).to(self.device, non_blocking=True)
            with torch.no_grad():
                if self.device.type == "cuda":
                    with torch.cuda.amp.autocast(enabled=True):
                        out_t = model(x_t)
                else:
                    out_t = model(x_t)
            out_np = out_t[0].float().cpu().numpy() * ref_std + ref_mean  # (S, 2, N)

        result: Dict[str, np.ndarray] = {}
        for idx, name in enumerate(self.sources):
            stem = out_np[idx, :, :orig_len]
            result[name] = np.ascontiguousarray(stem, dtype=np.float32)
        return result

    def separate_array(
        self,
        audio_2xn: np.ndarray,
        sample_rate: int,
        shifts: int = 1,
        overlap: float = 0.25,
    ) -> Dict[str, np.ndarray]:
        """Studio-grade overlap-add separation using `demucs.apply.apply_model` on CUDA FP16."""
        model = self._ensure_loaded()
        from demucs.apply import apply_model

        orig_frames = audio_2xn.shape[1]
        wav_44k = resample_stereo(audio_2xn, sample_rate, self.model_sr)

        with self._lock:
            x_t = torch.from_numpy(wav_44k).unsqueeze(0).to(self.device)
            with torch.no_grad():
                if self.device.type == "cuda":
                    with torch.cuda.amp.autocast(enabled=True):
                        est = apply_model(
                            model,
                            x_t,
                            shifts=max(0, int(shifts)),
                            split=True,
                            overlap=float(overlap),
                            progress=False,
                            device=self.device,
                        )
                else:
                    est = apply_model(
                        model,
                        x_t,
                        shifts=max(0, int(shifts)),
                        split=True,
                        overlap=float(overlap),
                        progress=False,
                        device=self.device,
                    )
            est_np = est[0].float().cpu().numpy()  # (S, 2, N_44k)

        result: Dict[str, np.ndarray] = {}
        for idx, name in enumerate(self.sources):
            stem_out = resample_stereo(est_np[idx], self.model_sr, sample_rate, target_frames=orig_frames)
            result[name] = stem_out
        return result


class MdxOnnxRunner:
    """Cached ONNX Runtime CUDA runner for UVR MDX-Net models (e.g. `UVR-MDX-NET-Inst_HQ_3.onnx`)."""

    def __init__(self, model_entry: UvrModelEntry):
        self.entry = model_entry
        self._lock = threading.RLock()
        self._session = None
        self._input_name = "input"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_sr = 44100

        p = model_entry.params
        self.n_fft = int(p.get("n_fft", 6144))
        self.hop_length = int(p.get("hop_length", 1024))
        self.dim_f = int(p.get("dim_f", 3072))
        self.dim_t = 2 ** int(p.get("dim_t_pow", 8))
        self.n_bins = self.n_fft // 2 + 1
        self.chunk_size = self.hop_length * (self.dim_t - 1)  # 261,120 samples (~5.92s @ 44.1 kHz)
        self.compensate = float(p.get("compensate", 1.022))
        self.primary_stem = str(p.get("primary_stem", "Instrumental")).lower()
        self._window_t: Optional[torch.Tensor] = None

    def _ensure_loaded(self):
        if self._session is not None:
            return self._session
        with self._lock:
            if self._session is not None:
                return self._session
            _offload_audiosr_if_loaded()
            import onnxruntime as ort
            t0 = time.perf_counter()
            avail = ort.get_available_providers()
            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if "CUDAExecutionProvider" in avail
                else ["CPUExecutionProvider"]
            )
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess = ort.InferenceSession(self.entry.path, sess_options=opts, providers=providers)
            self._input_name = sess.get_inputs()[0].name
            self._window_t = torch.hann_window(self.n_fft, periodic=True, device=self.device)
            self._session = sess
            print(
                f"[StemModels] Loaded {self.entry.name} ONNX ({sess.get_providers()[0]}) in {time.perf_counter()-t0:.2f}s",
                flush=True,
            )
            return self._session

    def unload(self):
        with self._lock:
            self._session = None
            self._window_t = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _run_chunk_batch(self, chunks_2xc: np.ndarray) -> np.ndarray:
        """
        Run one or more exact-length chunks `(B, 2, chunk_size)` float32 @ 44.1 kHz through STFT -> ONNX -> iSTFT.
        Returns primary stem `(B, 2, chunk_size)` float32.
        """
        sess = self._ensure_loaded()
        batch_size = chunks_2xc.shape[0]
        x_t = torch.from_numpy(np.ascontiguousarray(chunks_2xc, dtype=np.float32)).to(self.device)
        flat = x_t.reshape(batch_size * 2, self.chunk_size)

        # STFT -> (B*2, n_bins, dim_t) complex
        spec_c = torch.stft(
            flat,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=self._window_t,
            center=True,
            return_complex=True,
        )
        # Convert to UVR MDX layout: (B, 4, dim_f, dim_t) = [L_re, L_im, R_re, R_im]
        spec_ri = torch.view_as_real(spec_c)  # (B*2, n_bins, dim_t, 2)
        spec_ri = spec_ri.reshape(batch_size, 2, self.n_bins, self.dim_t, 2)
        spec_4ch = spec_ri.permute(0, 1, 4, 2, 3).reshape(batch_size, 4, self.n_bins, self.dim_t)
        spec_in = spec_4ch[:, :, : self.dim_f, :].contiguous().cpu().numpy()

        # ONNX Runtime GPU forward
        out_spec_np = sess.run(None, {self._input_name: spec_in})[0]  # (B, 4, dim_f, dim_t)

        # Reconstruct full n_bins complex tensor -> iSTFT
        out_t = torch.from_numpy(out_spec_np).to(self.device)
        if self.n_bins > self.dim_f:
            pad = torch.zeros((batch_size, 4, self.n_bins - self.dim_f, self.dim_t), device=self.device, dtype=out_t.dtype)
            out_t = torch.cat([out_t, pad], dim=2)
        out_ri = out_t.reshape(batch_size, 2, 2, self.n_bins, self.dim_t).permute(0, 1, 3, 4, 2).contiguous()
        out_c = torch.view_as_complex(out_ri.reshape(batch_size * 2, self.n_bins, self.dim_t, 2))
        wav_out = torch.istft(
            out_c,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=self._window_t,
            center=True,
            length=self.chunk_size,
        )
        return wav_out.reshape(batch_size, 2, self.chunk_size).cpu().numpy() * self.compensate

    def infer_window(self, audio_44k_2xn: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Fast single-window inference for Real-Time Live Stems (~111 ms on RTX 4060).
        Pads/crops input to `chunk_size` on the right (keeping latest samples aligned at tail).
        """
        x = np.ascontiguousarray(audio_44k_2xn, dtype=np.float32)
        orig_len = x.shape[1]
        if orig_len < self.chunk_size:
            # Left-pad so newest audio is at the end (aligned with causal live hop)
            buf = np.zeros((2, self.chunk_size), dtype=np.float32)
            buf[:, self.chunk_size - orig_len :] = x
            pad_left = self.chunk_size - orig_len
        elif orig_len > self.chunk_size:
            buf = x[:, orig_len - self.chunk_size :]
            pad_left = 0
        else:
            buf = x
            pad_left = 0

        with self._lock:
            prim_full = self._run_chunk_batch(buf[None, :, :])[0]

        prim = prim_full[:, pad_left : pad_left + orig_len] if orig_len <= self.chunk_size else prim_full
        mix_ref = x[:, -prim.shape[1] :]
        sec = mix_ref - prim

        if "vocal" in self.primary_stem:
            return {"vocals": np.ascontiguousarray(prim), "instrumental": np.ascontiguousarray(sec)}
        return {"vocals": np.ascontiguousarray(sec), "instrumental": np.ascontiguousarray(prim)}

    def separate_array(
        self,
        audio_2xn: np.ndarray,
        sample_rate: int,
        overlap: float = 0.25,
    ) -> Dict[str, np.ndarray]:
        """Studio-grade Hann overlap-add separation across arbitrary track lengths."""
        orig_frames = audio_2xn.shape[1]
        wav_44k = resample_stereo(audio_2xn, sample_rate, self.model_sr)
        n_total = wav_44k.shape[1]

        trim = self.n_fft // 2
        gen_size = self.chunk_size - 2 * trim
        step = max(self.hop_length, int(gen_size * (1.0 - np.clip(overlap, 0.0, 0.75))))

        # Pad left and right by `trim` so chunk edges never suffer STFT boundary artifacts
        padded = np.pad(wav_44k, ((0, 0), (trim, trim + self.chunk_size)), mode="reflect")
        out_acc = np.zeros((2, n_total + self.chunk_size), dtype=np.float32)
        win_acc = np.zeros((1, n_total + self.chunk_size), dtype=np.float32)
        fade_win = np.hanning(gen_size).astype(np.float32)[None, :]
        # Keep flat unity in middle if overlap is small
        fade_win = np.clip(fade_win * 2.0, 1e-4, 1.0)

        with self._lock:
            pos = 0
            while pos < n_total:
                chunk = padded[:, pos : pos + self.chunk_size]
                if chunk.shape[1] < self.chunk_size:
                    chunk = np.pad(chunk, ((0, 0), (0, self.chunk_size - chunk.shape[1])), mode="constant")
                prim = self._run_chunk_batch(chunk[None, :, :])[0]
                valid = prim[:, trim : trim + gen_size]
                out_acc[:, pos : pos + gen_size] += valid * fade_win
                win_acc[:, pos : pos + gen_size] += fade_win
                pos += step

        prim_44k = out_acc[:, :n_total] / np.maximum(win_acc[:, :n_total], 1e-5)
        sec_44k = wav_44k - prim_44k

        prim_out = resample_stereo(prim_44k, self.model_sr, sample_rate, target_frames=orig_frames)
        sec_out = resample_stereo(sec_44k, self.model_sr, sample_rate, target_frames=orig_frames)

        if "vocal" in self.primary_stem:
            return {"vocals": prim_out, "instrumental": sec_out}
        return {"vocals": sec_out, "instrumental": prim_out}


class SharedStemModelHub:
    """Process-wide singleton managing UVR model inventory & lazy GPU runners."""

    def __init__(self, uvr_root: str = DEFAULT_UVR_ROOT):
        self.locator = UvrModelLocator(uvr_root)
        self._lock = threading.RLock()
        self._htdemucs: Optional[HTDemucsRunner] = None
        self._mdx: Optional[MdxOnnxRunner] = None

    def get_htdemucs(self) -> HTDemucsRunner:
        with self._lock:
            if self._htdemucs is None:
                entry = self.locator.first_htdemucs()
                if entry is None:
                    raise FileNotFoundError(
                        f"Không tìm thấy model HTDemucs (.th) trong {self.locator.models_dir}"
                    )
                self._htdemucs = HTDemucsRunner(entry)
            return self._htdemucs

    def get_mdx(self) -> MdxOnnxRunner:
        with self._lock:
            if self._mdx is None:
                entry = self.locator.first_mdx()
                if entry is None:
                    raise FileNotFoundError(
                        f"Không tìm thấy model MDX-Net (.onnx) trong {self.locator.models_dir}"
                    )
                self._mdx = MdxOnnxRunner(entry)
            return self._mdx

    def release_vram(self) -> None:
        with self._lock:
            if self._htdemucs is not None:
                self._htdemucs.unload()
            if self._mdx is not None:
                self._mdx.unload()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


STEM_MODEL_HUB = SharedStemModelHub()

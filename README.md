# VexalDSP

**Tri-Native AI Audio Super-Resolution, Mastering, Club/Stage Acoustic QC, Real-Time Live Stems & Sample Extractor Suite for Windows.**

Built with a unified 3-layer native architecture:
- **Desktop UI & Audio I/O**: C# / **.NET 10** + **Avalonia UI 12** + **NAudio** (WASAPI Shared/Exclusive, ASIO, Dual-Out Booth/Cue, Windows 11 Process-Exclude Loopback)
- **Zero-GC SIMD DSP Core**: **Rust** (`audiosr-dsp-core`, `audiosr-ffi`, `audiosr-py`) compiled with AVX2+FMA & Rayon — shared single source of truth between C# (`audiosr_ffi.dll`) and Python (`audiosr_native.pyd`)
- **Dual-GPU AI Sidecar**: **Python 3.9 + FastAPI + WebSockets** (NVIDIA CUDA + Intel iGPU OpenVINO hybrid acceleration)

---

## Core Modules

| Workspace Tab | Capabilities |
| :--- | :--- |
| **MASTERING** | Full AudioSR 48 kHz super-resolution + EDM/Club mastering chain, loudness-matched A/B/C playback, live mastering preview. |
| **HYBRID** | Hybrid spectral fusion combining low/mid fidelity of the original track with AI-reconstructed high frequencies. |
| **PHASE 2** | Standalone studio mastering processor with genre profiles, True Peak limiting, and stereo imaging. |
| **TEST (6-in-1 Lab + LIVE STEMS)** | MiniMeters-grade 60 FPS analyzer (65K FFT Spectrum, Linear 0–24 kHz Spectrogram, Multiband Waveform, EBU R128 LUFS, Vectorscope, Oscilloscope) for both local files and **Windows Live System Audio**. Includes **Real-Time Live Stems** (`Vocals / Drums / Bass / Other` mute/solo directly on the active playback device using Windows 11 Process-Exclude Loopback + Zero-Bleed isolation). |
| **STAGE TEST** | Standardized Studio / Stage / Club acoustic simulator (real-time IR convolution, PA limiter, Mono/Sub/Harshness diagnostic modes, Blind A/B test, Club QC auto-fix). |
| **SAMPLES** | Dedicated Studio Stem Separator & Sample Pack Extractor powered by **HTDemucs v4** & **MDX-Net HQ3 ONNX** with progressive streaming playback (0 ms click-free Rust StemMixerEngine), A-B BPM Bar Loop cutter, Auto-Transient one-shot slicer, WAV/FLAC export, and 1-click **Send to MASTERING / AudioSR**. |
| **CONSOLE** | Real-time sidecar health, Dual-GPU telemetry, VRAM controls, and engine logs. |

---

## Repository Layout

```text
├── desktop_app/                    # C# Avalonia 12 (.NET 10) Desktop Studio
│   └── AudioSR.Studio/
├── native_core/                    # Unified Rust DSP Core (AVX2+FMA)
│   └── crates/
│       ├── audiosr-dsp-core/       # FFT, EBU R128, Mastering, Club Sim, StemMixerEngine
│       ├── audiosr-ffi/            # C-ABI DLL (audiosr_ffi.dll) for C#
│       └── audiosr-py/             # PyO3 extension (audiosr_native.pyd) for Python
├── versatile_audio_super_resolution-main/
│   ├── server.py                   # Local FastAPI/WebSocket AI Sidecar
│   ├── stem_models.py              # UVR HTDemucs & MDX-Net ONNX GPU runners
│   ├── live_stem_worker.py         # Low-latency sliding-window Live Stems worker
│   ├── stem_separator.py           # Progressive stem separation & sample slicer
│   └── ...                         # AudioSR inference, Hybrid Fusion, Club QC
├── assets/ir/                      # Club & Stage Impulse Responses + presets.json
├── scripts/build_all.ps1           # Unified Tri-Native build script (Rust + Python + C#)
└── Launch_VexalDSP.bat             # One-click build-if-needed & launch script
```

---

## Prerequisites & Setup (Windows 11)

1. **Toolchains**:
   - [.NET 10 SDK](https://dotnet.microsoft.com/)
   - [Rust / Cargo](https://rustup.rs/) (MSVC toolchain)
   - Python 3.9 (64-bit) + NVIDIA CUDA 11.8 compatible GPU (recommended: RTX 3060 / 4060+ with ≥ 8 GB VRAM)
2. **Create Python virtual environment & install dependencies**:
   ```powershell
   python -m venv venv
   .\venv\Scripts\pip.exe install -r versatile_audio_super_resolution-main\requirements.txt
   ```
3. **Optional — UVR Stem Models** (for `LIVE STEMS` and `SAMPLES`):
   - Automatically detects models installed by [Ultimate Vocal Remover 5](https://github.com/Anjok07/ultimatevocalremovergui) at `%LOCALAPPDATA%\Programs\Ultimate Vocal Remover\models` (or set custom path via `UVR_MODELS_ROOT` env var):
     - `Demucs_Models/v3_v4_repo/955717e8-8726e21a.th` (HTDemucs v4 4-stem)
     - `MDX_Net_Models/UVR-MDX-NET-Inst_HQ_3.onnx` (MDX-Net Inst HQ3)
   - For true `-∞ dB` zero-bleed Live Stems routing, installing [VB-CABLE](https://vb-audio.com/Cable/) is automatically detected; otherwise Zero-Driver Deep Sub-Audible Lock (`<= -110 dB`) activates out of the box.
4. **Clone, Build & Launch**:
   ```powershell
   git clone https://github.com/KhannnnnAI/VexalDSP.git
   cd VexalDSP
   .\scripts\build_all.ps1
   .\Launch_VexalDSP.bat
   ```

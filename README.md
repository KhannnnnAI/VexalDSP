# VexalDSP

**Tri-Native AI Audio Super-Resolution, Mastering, Club/Stage Acoustic QC, Real-Time Live Stems & Sample Extractor Suite for Windows.**

> Built upon a modified and restructured version of [AudioSR (`haoheliu/versatile_audio_super_resolution`)](https://github.com/haoheliu/versatile_audio_super_resolution), re-architected into a unified Windows desktop mastering & real-time DSP workstation.

Built with a unified 3-layer native architecture:
- **Desktop UI & Audio I/O**: C# / **.NET 10** + **Avalonia UI 12** + **NAudio** (WASAPI Shared/Exclusive, ASIO, Dual-Out Booth/Cue, Windows 11 Process-Exclude & Per-Process Loopback, plus a floating **Always-on-Top MiniMeters Dock Mode**)
- **Zero-GC SIMD DSP & Native Inference Core**: **Rust** (`audiosr-dsp-core`, `audiosr-live-stems`, `audiosr-ffi`, `audiosr-py`) compiled with AVX2+FMA, Rayon & DirectML/ONNX Runtime — shared single source of truth between C# (`audiosr_ffi.dll`) and Python (`audiosr_native.pyd`)
- **Dual-GPU AI Sidecar**: **Python 3.9 + FastAPI + WebSockets** (NVIDIA CUDA + Intel iGPU OpenVINO hybrid acceleration)

---

## Core Modules

| Workspace Tab | Capabilities |
| :--- | :--- |
| **MASTERING** | Full AudioSR 48 kHz super-resolution + EDM/Club mastering chain, loudness-matched A/B/C playback, live mastering preview. |
| **HYBRID** | Hybrid spectral fusion combining low/mid fidelity of the original track with AI-reconstructed high frequencies. |
| **PHASE 2** | Standalone studio mastering processor with genre profiles, True Peak limiting, and stereo imaging. |
| **TEST (6-in-1 Lab + LIVE STEMS + MINI BAR)** | MiniMeters-grade 60 FPS analyzer (65K FFT Multiband Spectrum, Linear 0–24 kHz Spectrogram with interactive frequency/pitch ruler, Multiband Waveform, EBU R128 LUFS, 10-ring Phase Wheel / Vectorscope, Oscilloscope) for both local files and **Windows Live System Audio**. Includes a 1-click floating **MiniMeters Dock Mode (`MINI BAR`, `Ctrl+Shift+M`)** with corner/edge snapping, draggable splitters, single-module corner widget focus, and per-module customization, plus **Real-Time Live Stems** (`Vocals / Drums / Bass / Other` mute/solo with Rust Native DirectML `<60–148 ms` engine and Per-Process Loopback). |
| **STAGE TEST** | Standardized Studio / Stage / Club acoustic simulator (real-time IR convolution, PA limiter, Mono/Sub/Harshness diagnostic modes, Blind A/B test, Club QC auto-fix). |
| **SAMPLES** | Dedicated Studio Stem Separator & Sample Pack Extractor powered by **HTDemucs v4** & **MDX-Net HQ3 ONNX** with progressive streaming playback (0 ms click-free Rust StemMixerEngine), A-B BPM Bar Loop cutter, Auto-Transient one-shot slicer, WAV/FLAC export, and 1-click **Send to MASTERING / AudioSR**. |
| **CONSOLE** | Real-time sidecar health, Dual-GPU telemetry, VRAM controls, and engine logs. |

---

## Repository Layout

```text
├── desktop_app/                    # C# Avalonia 12 (.NET 10) Desktop Studio + MiniMeters Dock
│   └── AudioSR.Studio/
├── native_core/                    # Unified Rust DSP & Native Live Stems Core (AVX2+FMA + DirectML)
│   └── crates/
│       ├── audiosr-dsp-core/       # FFT, EBU R128, Mastering, Club Sim, StemMixerEngine
│       ├── audiosr-live-stems/     # Low-latency Rust DirectML/ONNX causal live stem engine
│       ├── audiosr-ffi/            # C-ABI DLL (audiosr_ffi.dll) for C#
│       └── audiosr-py/             # PyO3 extension (audiosr_native.pyd) for Python
├── versatile_audio_super_resolution-main/   # Modified & restructured from haoheliu/versatile_audio_super_resolution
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

---

## Upstream Source, Modifications & Credits

### AudioSR (`versatile_audio_super_resolution-main`)
The `versatile_audio_super_resolution-main/` module in this repository is derived from the official **AudioSR: Versatile Audio Super-Resolution at Scale** project and has been **extensively modified and restructured** for VexalDSP:

- **Original Repository**: [https://github.com/haoheliu/versatile_audio_super_resolution](https://github.com/haoheliu/versatile_audio_super_resolution)
- **Original Authors**: Haohe Liu, Ke Chen, Qiao Tian, Wenwu Wang, Mark D. Plumbley
- **Paper & Project Page**: [arXiv:2309.07314](https://arxiv.org/abs/2309.07314) · [audioldm.github.io/audiosr](https://audioldm.github.io/audiosr)
- **Original License**: MIT License (preserved in `versatile_audio_super_resolution-main/LICENSE`)

**Summary of Modifications & Restructuring in VexalDSP**:
- Re-architected the original CLI/Gradio scripts into a persistent local **FastAPI + WebSocket AI/DSP Sidecar** (`server.py`) with Dual-GPU scheduling (NVIDIA CUDA + Intel iGPU OpenVINO) and on-demand VRAM offloading.
- Added **Hybrid Spectral Fusion**, genre-specific mastering chains, acoustic **Club/Stage QC**, and unified Rust PyO3 DSP bindings (`audiosr_native.pyd`).
- Integrated additional real-time and offline stem separation modules (`stem_models.py`, `stem_separator.py`, `live_stem_worker.py`) alongside the standalone **C# Avalonia 12 Desktop Studio**, **MiniMeters Dock Mode**, and **Rust SIMD / DirectML** core (`desktop_app/` and `native_core/`).

### Citation
If you use the AudioSR super-resolution engine from this repository, please cite the original paper:

```bibtex
@inproceedings{liu2024audiosr,
  title={{AudioSR}: Versatile audio super-resolution at scale},
  author={Liu, Haohe and Chen, Ke and Tian, Qiao and Wang, Wenwu and Plumbley, Mark D},
  booktitle={IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  pages={1076--1080},
  year={2024},
  organization={IEEE}
}
```

### Additional Open-Source Acknowledgements
- Stem model architecture compatibility with [Ultimate Vocal Remover 5 (UVR)](https://github.com/Anjok07/ultimatevocalremovergui) (HTDemucs v4 & MDX-Net HQ3).
- Desktop UI & Windows audio stack powered by [Avalonia UI](https://avaloniaui.net/) and [NAudio](https://github.com/naudio/NAudio).

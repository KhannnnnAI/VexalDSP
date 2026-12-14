# VexalDSP

🌐 **English** | [Tiếng Việt](README.vi.md)

[![Platform](https://img.shields.io/badge/Platform-Windows%2011%20x64-0078D6?style=flat-square&logo=windows)](https://github.com/KhannnnnAI/VexalDSP)
[![.NET](https://img.shields.io/badge/.NET-10%20%7C%20Avalonia%2012-8B5CF6?style=flat-square&logo=dotnet)](https://avaloniaui.net/)
[![Rust](https://img.shields.io/badge/Rust-AVX2%2BFMA%20%7C%20DirectML-F97316?style=flat-square&logo=rust)](https://www.rust-lang.org/)
[![Python](https://img.shields.io/badge/Python-3.9%20%7C%20FastAPI%20%7C%20CUDA%20%2B%20OpenVINO-22D3EE?style=flat-square&logo=python)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-10B981?style=flat-square)](LICENSE)

**Tri-Native AI Audio Super-Resolution, Mastering, Club/Stage Acoustic QC, Real-Time Live Stems & MiniMeters Studio Suite for Windows.**

> Built upon a modified and restructured version of **[AudioSR (`haoheliu/versatile_audio_super_resolution`)](https://github.com/haoheliu/versatile_audio_super_resolution)**, re-architected into a unified Windows desktop mastering, metering, and real-time DSP workstation.
>
> 📖 **Tài liệu hướng dẫn sử dụng chi tiết (Tiếng Việt)**: xem tại **[`docs/USER_GUIDE.md`](docs/USER_GUIDE.md)**

---

## Architecture Overview

VexalDSP cleanly separates presentation & audio I/O, zero-GC SIMD DSP/DirectML inference, and Dual-GPU deep learning across four layered subsystems. For the full deep-dive (60 FPS metering flow, `< 60–148 ms` Live Stems pipeline, Dual-GPU self-healing sequence, and component matrix), see **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)**.

```mermaid
flowchart TB
    classDef ui fill:#111625,stroke:#8B5CF6,stroke-width:1.6px,color:#F1F5F9
    classDef meter fill:#0B1320,stroke:#22D3EE,stroke-width:1.5px,color:#E0F2FE
    classDef rust fill:#1B120C,stroke:#F97316,stroke-width:1.6px,color:#FFEDD5
    classDef py fill:#0C1A16,stroke:#10B981,stroke-width:1.6px,color:#D1FAE5
    classDef hw fill:#13151C,stroke:#64748B,stroke-width:1.4px,color:#CBD5E1
    classDef bridge fill:#1A132B,stroke:#A78BFA,stroke-width:1.4px,stroke-dasharray: 4 3,color:#EDE9FE

    subgraph L1["1. Desktop Workstation & Audio I/O — C# .NET 10 + Avalonia 12 (desktop_app/)"]
        direction LR
        UI_STUDIO["Studio Console (7 Tabs)\nMastering • Hybrid • Phase 2\nTest • Stage • Samples • Console"]:::ui
        UI_MINI["MiniMeters Dock Mode\nAlways-on-Top • 6-in-1 / Focus\nGridSplitters • Stealth Hover"]:::ui
        UI_BUS["60 FPS OLED Meter Bus\n65K Spectrum • 24k Spectrogram\n10-Ring Phase • LUFS • Osc • Wave"]:::meter
        AUDIO_IO["DJ Audio I/O & Capture\nWASAPI Shared/Excl • ASIO\nDual-Out • Per-Process Loopback"]:::meter
    end

    subgraph L2["2. Zero-GC Rust SIMD & DirectML Core (native_core/)"]
        direction LR
        FFI["C-ABI Bridge\nvexaldsp_ffi.dll"]:::bridge
        DSP["vexaldsp-dsp-core (AVX2+FMA)\n65K FFT • EBU R128 • 4× True Peak\nFIR X-Over • Live DSP <5ms\nClub/Stage IR • 0ms StemMixer"]:::rust
        STEMS["vexaldsp-live-stems (DirectML)\n75% COLA STFT (<-120 dBFS)\nBand-SCNet + MDX-HQ3 (<60-148ms)\nPI Drift ASRC • Thermal Governor"]:::rust
        PYO3["PyO3 Bridge\nvexaldsp_native.pyd"]:::bridge
    end

    subgraph L3["3. Dual-GPU AI Inference Sidecar — Python 3.9 FastAPI (ai_sidecar/)"]
        direction LR
        API["FastAPI + WebSocket\n127.0.0.1 Zero-Copy Paths\nParent PID Watchdog"]:::py
        ASR["AudioSR 48 kHz Diffusion\nNVIDIA CUDA + VRAM Guard\nIsolated Intel iGPU OpenVINO\nSelf-Healing Circuit Breaker"]:::py
        PIPE["Fusion, QC & UVR Pipeline\nHybrid Fusion • EDM Post\nClub QC • HTDemucs / MDX-HQ3"]:::py
    end

    subgraph L4["4. Windows 11 OS & Heterogeneous Compute Hardware"]
        direction LR
        OS_AUD["Windows Audio Stack\nWASAPI • ASIO • VB-CABLE • JobObject"]:::hw
        GPU_HW["Compute Engines\nNVIDIA RTX CUDA/DirectML • Intel iGPU OpenVINO • CPU AVX2+FMA"]:::hw
    end

    UI_STUDIO <--> UI_BUS
    UI_MINI <--> UI_BUS
    AUDIO_IO --> UI_BUS
    AUDIO_IO <-->|"P/Invoke"| FFI
    FFI <--> DSP
    FFI <--> STEMS
    UI_STUDIO <-->|"HTTP + WS"| API
    API --> ASR
    API --> PIPE
    ASR <--> PYO3
    PIPE <--> PYO3
    PYO3 <--> DSP
    AUDIO_IO <--> OS_AUD
    STEMS <--> GPU_HW
    ASR <--> GPU_HW
    DSP <--> GPU_HW
```

---

## Core Modules

| Workspace / Feature | Capabilities |
| :--- | :--- |
| **MASTERING** | Full AudioSR 48 kHz super-resolution + EDM/Club mastering chain, loudness-matched A/B/C playback, live `< 5 ms` Rust DSP preview. |
| **HYBRID** | Hybrid spectral fusion combining original low/mid fidelity with AI-reconstructed high-frequency air (`16–24 kHz`). |
| **PHASE 2** | Standalone studio mastering processor with genre profiles, True Peak limiting, Mid/Side sub-mono control, and stereo imaging. |
| **TEST (6-in-1 Lab + LIVE STEMS)** | 60 FPS OLED analyzer (**65K FFT Multiband Spectrum**, **Linear 0–24 kHz Spectrogram** with interactive MiniMeters frequency/pitch ruler & click-to-pin, **Multiband Waveform**, **ITU-R BS.1770-4 LUFS**, **10-Ring Phase Wheel / Vectorscope**, **Oscilloscope**) for both local files and **Windows Live System Audio**. Includes **Real-Time Live Stems** (`Vocals / Drums / Bass / Other` mute/solo with Rust Native DirectML `< 60–148 ms` engine + Per-Process Loopback). |
| **MINI BAR (MiniMeters Dock Mode)** | 1-click floating `Always-on-Top` OLED meter bar (`Ctrl+Shift+M`) with 6 corner/edge snap presets, magnetic edge docking, draggable column `GridSplitter`s, single-module corner widget focus (`Phase Wheel`, `Spectrum`, `Waveform`, etc.), stealth hover controls, and per-module live customization. |
| **STAGE TEST** | Standardized **Studio / Stage / Club** acoustic simulator (real-time IR convolution, PA limiter, Mono/Sub/Harshness diagnostic solos, Blind X/Y A/B test, Club QC auto-fix). |
| **SAMPLES** | Dedicated Studio Stem Separator & Sample Pack Extractor powered by **HTDemucs v4** & **MDX-Net HQ3 ONNX** with progressive streaming playback (0 ms click-free Rust `StemMixerEngine`), A-B BPM Bar Loop cutter, Auto-Transient one-shot slicer, WAV/FLAC export, and 1-click **Send to MASTERING**. |
| **CONSOLE** | Real-time sidecar health, Dual-GPU (RTX CUDA + Intel iGPU OpenVINO) telemetry, VRAM offload controls, and engine logs. |

---

## Repository Structure

```text
VexalDSP/
├── desktop_app/                          # C# / .NET 10 / Avalonia 12 Desktop Workstation
│   ├── VexalDSP.Studio.sln
│   └── VexalDSP.Studio/
│       ├── Controls/                     # Custom 60 FPS OLED meters & MiniMeters scopes
│       ├── Interop/                      # Rust FFI P/Invoke & Windows JobObject
│       ├── Models/                       # DTOs, AudioAnalysisFrame, MiniBarSettings
│       ├── Services/                     # WASAPI/ASIO, Loopback, Sidecar, Live Stems
│       ├── Styles/                       # Anodized Obsidian DAW tokens & controls
│       ├── ViewModels/                   # MVVM ViewModels (including MiniBarViewModel)
│       └── Views/                        # Studio Views & MiniMetersDockWindow
│
├── native_core/                          # Unified Rust SIMD DSP & DirectML Core
│   ├── Cargo.toml
│   ├── crates/
│   │   ├── vexaldsp-dsp-core/             # FFT, EBU R128, Mastering, Club Sim, StemMixerEngine
│   │   ├── vexaldsp-live-stems/           # Low-latency Causal ONNX/DirectML Live Stems Engine
│   │   ├── vexaldsp-ffi/                  # C-ABI DLL (vexaldsp_ffi.dll) for C#
│   │   └── vexaldsp-py/                   # PyO3 extension (vexaldsp_native.pyd) for Python
│   └── vendor/onnxruntime/win-x64/       # ONNX Runtime / DirectML version metadata
│
├── ai_sidecar/                           # Python AI/DSP Sidecar (modified from AudioSR)
│   ├── server.py                         # FastAPI + WebSocket Dual-GPU Sidecar entry point
│   ├── app.py                            # Model lifecycle & VRAM offload manager
│   ├── inference.py                      # AudioSR 48 kHz inference pipeline
│   ├── hybrid_fusion.py                  # Hybrid spectral fusion engine
│   ├── edm_postprocess.py                # Genre-aware mastering post-processor
│   ├── genre_profiles.py                 # Genre DSP presets
│   ├── club_qc_analyzer.py               # Club / Stage acoustic QC analyzer
│   ├── audio_inspector.py                # Deep spectral cutoff & BPM inspector
│   ├── stem_models.py                    # UVR HTDemucs & MDX-Net ONNX GPU runners
│   ├── stem_separator.py                 # Progressive stem separation & sample slicer
│   ├── live_stem_worker.py               # Legacy GPU Live Stems worker
│   ├── audiosr/                          # Core AudioSR latent diffusion + OpenVINO iGPU engine
│   ├── requirements.txt
│   ├── LICENSE                           # Original AudioSR MIT License
│   └── UPSTREAM_README.md                # Preserved original AudioSR documentation
│
├── assets/                               # Acoustic Runtime Assets
│   └── ir/                               # Studio / Stage / Club Impulse Responses + presets.json
│
├── docs/                                 # Consolidated Architecture, User Guide, Design & Plans
│   ├── ARCHITECTURE.md                   # Detailed Tri-Native Architecture & Signal Flows
│   ├── USER_GUIDE.md                     # Detailed Vietnamese User Manual (all 7 tabs + Mini Bar)
│   ├── architecture/                     # System specs, EDM AudioSR model & latency design
│   ├── design/                           # Studio design system & console mockup
│   └── plans/                            # Staged engineering execution plans
│
├── scripts/                              # Build, Packaging & Training Tooling
│   ├── build_all.ps1                     # Unified Tri-Native build (Rust -> Python -> C#)
│   ├── generate_club_stage_irs.py        # Impulse Response generator
│   ├── package_installer.iss             # Inno Setup 6 Windows installer script
│   └── realtime_stem_model/              # Causal Band-SCNet distillation & ONNX export suite
│
├── Launch_VexalDSP.bat                   # One-click build-if-needed & launch Studio
├── Launch_StemTrainer_UI.bat             # One-click launch Causal Stem Trainer UI
├── LICENSE                               # Root MIT License
├── README.md                             # English Documentation
└── README.vi.md                          # Vietnamese Documentation (Tiếng Việt)
```

---

## Prerequisites & Quickstart (Windows 11)

1. **Toolchains**:
   - [.NET 10 SDK](https://dotnet.microsoft.com/)
   - [Rust / Cargo](https://rustup.rs/) (MSVC toolchain)
   - Python 3.9 (64-bit) + NVIDIA CUDA 11.8 compatible GPU (recommended: RTX 3060 / 4060+ with ≥ 8 GB VRAM)

2. **Clone & Set Up Python Virtual Environment**:
   ```powershell
   git clone https://github.com/KhannnnnAI/VexalDSP.git
   cd VexalDSP
   python -m venv venv
   .\venv\Scripts\pip.exe install -r ai_sidecar\requirements.txt
   ```

3. **Optional — UVR Stem Models & Native Live Stems Assets**:
   - Automatically detects models installed by [Ultimate Vocal Remover 5](https://github.com/Anjok07/ultimatevocalremovergui) at `%LOCALAPPDATA%\Programs\Ultimate Vocal Remover\models` (or set custom path via `UVR_MODELS_ROOT`):
     - `Demucs_Models/v3_v4_repo/955717e8-8726e21a.th` (HTDemucs v4 4-stem)
     - `MDX_Net_Models/UVR-MDX-NET-Inst_HQ_3.onnx` (MDX-Net Inst HQ3)
   - For the Rust DirectML Native Live Stems engine, place `onnxruntime.dll` / `DirectML.dll` (version pinned in `native_core/vendor/onnxruntime/win-x64/VERSION.txt`) in `native_core/vendor/onnxruntime/win-x64/` and causal ONNX weights under `assets/models/live_stems/`.
   - For `-∞ dB` zero-bleed Live Stems isolation, [VB-CABLE](https://vb-audio.com/Cable/) is detected automatically; otherwise Zero-Driver Deep Sub-Audible Lock (`<= -110 dB`) activates out of the box.

4. **Build & Launch**:
   ```powershell
   .\scripts\build_all.ps1
   .\Launch_VexalDSP.bat
   ```

---

## Upstream Source, Modifications & Credits

### AudioSR (`ai_sidecar/`, originally `versatile_audio_super_resolution-main`)
The `ai_sidecar/` directory is derived from the official **AudioSR: Versatile Audio Super-Resolution at Scale** repository and has been **modified, extended, and restructured** for VexalDSP:

- **Original Repository**: [https://github.com/haoheliu/versatile_audio_super_resolution](https://github.com/haoheliu/versatile_audio_super_resolution)
- **Original Authors**: Haohe Liu, Ke Chen, Qiao Tian, Wenwu Wang, Mark D. Plumbley
- **Paper & Project Page**: [arXiv:2309.07314](https://arxiv.org/abs/2309.07314) · [audioldm.github.io/audiosr](https://audioldm.github.io/audiosr)
- **Original License**: MIT License (preserved in [`ai_sidecar/LICENSE`](ai_sidecar/LICENSE))

**Key Modifications & Restructuring**:
- Renamed and consolidated `versatile_audio_super_resolution-main/` into [`ai_sidecar/`](ai_sidecar/) while removing legacy Replicate/CLI demo clutter and preserving upstream license & documentation (`UPSTREAM_README.md`).
- Re-architected inference into a persistent local **FastAPI + WebSocket Dual-GPU Sidecar** (`server.py`) with NVIDIA CUDA + Intel iGPU OpenVINO hybrid scheduling and on-demand VRAM offloading.
- Extended with **Hybrid Spectral Fusion**, EDM/Club mastering chains, acoustic **Club/Stage QC**, progressive Stem Separation / Sample Extraction, and direct Rust PyO3 DSP acceleration (`vexaldsp_native.pyd`).
- Paired with the native **C# Avalonia 12 Studio**, floating **MiniMeters Dock Mode**, and **Rust AVX2+FMA / DirectML** core (`desktop_app/` and `native_core/`).

### Citation
If you use the AudioSR super-resolution engine from this project, please cite the original work:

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
- Stem model compatibility with [Ultimate Vocal Remover 5 (UVR)](https://github.com/Anjok07/ultimatevocalremovergui) (HTDemucs v4 & MDX-Net HQ3).
- Desktop UI & Windows audio stack powered by [Avalonia UI](https://avaloniaui.net/) and [NAudio](https://github.com/naudio/NAudio).

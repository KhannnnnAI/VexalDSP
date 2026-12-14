# VexalDSP — Kiến Trúc Hệ Thống Chi Tiết (System Architecture)

Tài liệu này mô tả toàn diện kiến trúc kỹ thuật **Tri-Native (C# .NET 10 + Rust SIMD/DirectML + Python Dual-GPU)** của **VexalDSP**, bao gồm phân lớp thành phần, luồng tín hiệu thời gian thực, ngân sách độ trễ (latency budget), giao thức FFI/IPC và cơ chế chống treo (self-healing fault tolerance).

---

## 1. Sơ Đồ Kiến Trúc Tổng Thể (Layered Tri-Native Architecture)

```mermaid
flowchart TB
    %% ==================== STYLING ====================
    classDef ui fill:#111625,stroke:#8B5CF6,stroke-width:1.6px,color:#F1F5F9
    classDef meter fill:#0B1320,stroke:#22D3EE,stroke-width:1.5px,color:#E0F2FE
    classDef rust fill:#1B120C,stroke:#F97316,stroke-width:1.6px,color:#FFEDD5
    classDef py fill:#0C1A16,stroke:#10B981,stroke-width:1.6px,color:#D1FAE5
    classDef hw fill:#13151C,stroke:#64748B,stroke-width:1.4px,color:#CBD5E1
    classDef bridge fill:#1A132B,stroke:#A78BFA,stroke-width:1.4px,stroke-dasharray: 4 3,color:#EDE9FE

    %% ==================== LAYER 1: DESKTOP APP ====================
    subgraph L1["LAYER 1 — C# .NET 10 + Avalonia UI 12 Workstation (desktop_app/)"]
        direction LR
        UI_STUDIO["Studio Console (7 Tabs)\nMASTERING • HYBRID • PHASE 2\nTEST • STAGE TEST • SAMPLES • CONSOLE"]:::ui
        UI_MINI["MiniMeters Dock Mode\nAlways-on-Top • 6-in-1 / Focus\nGridSplitters • Stealth Hover"]:::ui
        UI_BUS["60 FPS Analysis Bus\nAudioAnalysisFrame\nIsEffectivelyVisible Gating"]:::meter
        AUDIO_IO["DJ Audio I/O & Capture\nWASAPI Shared/Exclusive • ASIO\nDual-Out Booth • Per-Process Loopback"]:::meter
    end

    %% ==================== LAYER 2: NATIVE CORE ====================
    subgraph L2["LAYER 2 — Unified Rust SIMD & DirectML Core (native_core/)"]
        direction LR
        FFI["C-ABI Bridge\nvexaldsp_ffi.dll\nZero-GC LibraryImport"]:::bridge
        DSP["vexaldsp-dsp-core (AVX2+FMA)\n65K FFT • EBU R128 • 4× True Peak\nFIR X-Over • Live DSP <5ms\nClub/Stage IR • StemMixer 0ms"]:::rust
        STEMS["vexaldsp-live-stems (DirectML)\n75% COLA STFT (<-120 dBFS)\nBand-SCNet + MDX-HQ3 Hybrid\nPI Drift ASRC • Thermal Governor"]:::rust
        PYO3["PyO3 Extension\nvexaldsp_native.pyd\nSingle Source of Truth"]:::bridge
    end

    %% ==================== LAYER 3: PYTHON AI SIDECAR ====================
    subgraph L3["LAYER 3 — Dual-GPU AI Inference Sidecar (ai_sidecar/)"]
        direction LR
        API["FastAPI + WebSocket Plane\n127.0.0.1 Zero-Copy Paths\nParent PID Watchdog"]:::py
        ASR["AudioSR 48 kHz Diffusion\nNVIDIA CUDA Main + VRAM Guard\nIsolated Intel iGPU OpenVINO\nSelf-Healing Circuit Breaker"]:::py
        PIPE["Mastering, Fusion & UVR\nHybrid Spectral Fusion • Club QC\nHTDemucs v4 • MDX-HQ3 Stems"]:::py
    end

    %% ==================== LAYER 4: HARDWARE & OS ====================
    subgraph L4["LAYER 4 — Windows 11 OS & Compute Hardware"]
        direction LR
        OS_AUD["Windows Audio Stack\nWASAPI • ASIO • VB-CABLE\nWindows JobObject Guard"]:::hw
        GPU_HW["Heterogeneous Compute\nNVIDIA RTX CUDA / DirectML\nIntel UHD iGPU (OpenVINO)\nMulti-Core CPU AVX2+FMA"]:::hw
    end

    %% ==================== CONNECTIONS ====================
    UI_STUDIO <--> UI_BUS
    UI_MINI <--> UI_BUS
    AUDIO_IO --> UI_BUS

    AUDIO_IO <-->|"P/Invoke C-ABI"| FFI
    FFI <--> DSP
    FFI <--> STEMS

    UI_STUDIO <-->|"HTTP + WS (Zero-Copy)"| API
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

## 2. Nguyên Tắc Thiết Kế Cốt Lõi

| Nguyên tắc | Giải pháp kỹ thuật trong VexalDSP | Lợi ích đạt được |
| :--- | :--- | :--- |
| **Single Source of Truth (DSP)** | Toàn bộ thuật toán DSP quan trọng (FIR Crossover, EBU R128, 4× True Peak, Mastering, Club IR, StemMixer) viết **một lần duy nhất bằng Rust** (`vexaldsp-dsp-core`), đóng gói ra cả `vexaldsp_ffi.dll` (C#) và `vexaldsp_native.pyd` (Python). | Nghe thử thời gian thực trên C# và file xuất ra từ Python trùng khớp tuyệt đối 100%, không lệch pha hay sai số triển khai. |
| **Zero-Copy Local IPC** | Giao tiếp giữa C# UI và Python Sidecar chỉ truyền **đường dẫn file nội bộ + tham số JSON** qua `127.0.0.1` và tiến độ qua WebSocket — không bao giờ upload HTTP multipart file WAV hàng trăm MB. | Độ trễ khởi tạo gần như 0 ms, tiết kiệm RAM và ổ đĩa tạm. |
| **Zero-GC Audio Thread** | Đường tín hiệu âm thanh trong Rust & C# dùng buffer cố định (ring buffer, ping-pong state pool), không cấp phát heap trong callback âm thanh. | Không bao giờ bị drop-out, click/pop ngay cả ở buffer WASAPI/ASIO 10–20 ms. |
| **Zero-Waste UI Rendering** | Cả `MainWindow` và `MiniMetersDockWindow` chia sẻ 1 bus `AudioAnalysisFrame` 60 FPS duy nhất; mọi control đo kiểm tra `IsEffectivelyVisible` trước khi vẽ. | Khi ẩn Studio để dùng Mini Bar (hoặc ngược lại), 0% CPU/GPU bị lãng phí cho cửa sổ đang ẩn. |
| **Guaranteed Process & VRAM Hygiene** | Kết hợp **Windows JobObject (`KILL_ON_JOB_CLOSE`)** ở C# + **Parent PID Watchdog** + `/api/shutdown` ở Python Sidecar. | Đóng ứng dụng (hoặc ngay cả khi crash) luôn tự dọn sạch tiến trình con và giải phóng 100% VRAM GPU. |

---

## 3. Luồng Tín Hiệu Thời Gian Thực 60 FPS & MiniMeters Dock

```mermaid
flowchart LR
    classDef src fill:#0F172A,stroke:#38BDF8,color:#E0F2FE
    classDef dsp fill:#1B120C,stroke:#F97316,color:#FFEDD5
    classDef bus fill:#1A132B,stroke:#8B5CF6,color:#EDE9FE
    classDef view fill:#0C1A16,stroke:#10B981,color:#D1FAE5

    S1["StudioAudioPlayer\nFile A / B / C\n+ Live DSP / Club Sim"]:::src
    S2["SystemLoopbackService\nWASAPI / Per-Process PID\n125 Hz Smooth Present Queue"]:::src

    CORE["AudioDspAnalyzerCore\n65K FFT • 2048-pt STFT\nEBU R128 • 4× True Peak\n5ms WaveMicroSlices • BPM"]:::dsp

    FRAME["MainWindowViewModel\nLiveAnalysis (60 FPS)"]:::bus

    V1["MainWindow (Tab TEST + Master Dock)\nNgưng vẽ khi IsVisible == false"]:::view
    V2["MiniMetersDockWindow (Topmost)\n6-in-1 Bar / Single Corner Widget\nSpectrogram Ruler • GridSplitters"]:::view

    S1 -->|"When Loopback OFF"| CORE
    S2 -->|"When Loopback ON"| CORE
    CORE --> FRAME
    FRAME --> V1
    FRAME --> V2
```

- **Độ mượt Spectrogram & Waveform**: Cả `StudioAudioPlayer` lẫn `SystemLoopbackService` đều dùng hàng đợi trình chiếu theo timestamp (`125 Hz` drain timer) giúp từng lát `WaveMicroSlice` (~2.6–5 ms) và cột Spectrogram `2048-pt STFT` cập nhật đều 60 FPS, không bị giật cục theo chu kỳ đọc ~50 ms của WASAPI.
- **Tối ưu Spectrogram vs Spectrum**:
  - **Spectrum (`PitchSpectrumControl`)**: dùng **FFT 65,536 điểm** để đạt độ phân giải siêu sắc ở dải Sub-bass (chính xác từng cent nốt nhạc như `36.89 Hz | D1 + 8 Cents`).
  - **Spectrogram (`ScrollingSpectrogramControl`)**: dùng nhánh **STFT 2,048 điểm riêng (42.7 ms)** để hiển thị transient sắc nét (không bị nhòe thời gian 1.36 giây của cửa sổ 65K) kèm thanh đo tần số tương tác và ghim mốc.

---

## 4. Kiến Trúc Tách Live Stems Thời Gian Thực (`< 60–148 ms` E2E)

```mermaid
flowchart LR
    classDef cap fill:#0F172A,stroke:#22D3EE,color:#E0F2FE
    classDef rust fill:#1B120C,stroke:#F97316,color:#FFEDD5
    classDef gpu fill:#1A132B,stroke:#8B5CF6,color:#EDE9FE
    classDef out fill:#0C1A16,stroke:#10B981,color:#D1FAE5

    CAP["Per-Process / Process-Exclude\nWASAPI Loopback Capture\n+ AudioSessionDucker / VB-CABLE"]:::cap
    STFT["CausalStftProcessor\n75% Overlap STFT\nCOLA Residual < -120 dBFS"]:::rust
    INFER["In-Process ONNX Runtime (ort)\n• Mode 0: Band-SCNet FP16/INT8 (<60ms)\n• Mode 1: MDX-HQ3 t32 FP16 (~135ms)\n• Mode 2: 4-Stem Hybrid HQ (~148ms)"]:::gpu
    GOV["AdaptiveLoadGovernor\nThermal & Frame Budget Guard"]:::rust
    MIX["StemMixerEngine (0 ms)\nVocals / Drums / Bass / Other\nMute • Solo • Trim • Peak Telemetry"]:::rust
    DRIFT["ClockDriftResampler\nPI Controller + 4-pt Cubic Hermite\nZero Underrun / Clock Slip"]:::rust
    OUT["Direct WASAPI / ASIO Out\n10–40 ms Low-Latency Buffer"]:::out

    CAP --> STFT
    STFT --> INFER
    GOV -.->|"Auto-Throttle"| INFER
    INFER -->|"cRM + Mixture Consistency"| MIX
    MIX --> DRIFT
    DRIFT --> OUT
```

### Ngân sách độ trễ End-to-End (Latency Budget)

| Chế độ Engine (`LiveEngineMode`) | Mô hình suy luận | Độ trễ thuật toán + suy luận | Độ trễ I/O | Tổng E2E mục tiêu |
| :--- | :--- | :---: | :---: | :---: |
| **Ultra-Low GPU** | Causal Band-SCNet 2.6M (DirectML FP16) | ~32–40 ms | ~18 ms | **< 60 ms** |
| **Ultra-Low CPU** | Causal Band-SCNet 2.6M (ONNX INT8) | ~38–45 ms | ~18 ms | **< 65 ms** |
| **2-Stem HQ Fast** | MDX-HQ3 t32 Sliding STFT (DirectML FP16) | ~115 ms | ~20 ms | **~135 ms** |
| **4-Stem Hybrid HQ** | MDX-HQ3 (Vocals) + Band-SCNet (Drums/Bass/Other) | ~128 ms | ~20 ms | **~148 ms** |

---

## 5. Kiến Trúc AudioSR 48 kHz Dual-GPU & Tự Phục Hồi (Self-Healing)

```mermaid
sequenceDiagram
    autonumber
    participant UI as C# Studio (FullPipeline / Hybrid)
    participant API as FastAPI Sidecar (server.py)
    participant CUDA as NVIDIA RTX (CUDA Main)
    participant IGPU as Intel UHD iGPU (OpenVINO Subprocess)
    participant RUST as Rust PyO3 (vexaldsp_native.pyd)

    UI->>API: POST /api/v2/upscale-local (Zero-Copy Path + Genre Params)
    UI-->>API: WS /ws/progress/{job_id} (Live DDIM + VRAM Telemetry)
    API->>RUST: Inspect cutoff, BPM, loudness & waveform peaks
    par Heterogeneous Dual-GPU Chunk Dispatch
        API->>CUDA: Main AudioSR DDIM chunks (VRAM Guard >= 1.4 GB DWM headroom)
        API->>IGPU: Parallel chunks via isolated killable worker (Heartbeat ~190 ms)
    end
    alt Intel iGPU Stall (> 4.0s) or Win+P Display Change
        API->>IGPU: Instant OS kill() + Circuit Breaker OPEN
        API->>CUDA: Seamlessly reclaim tail chunk (~0.6s, 0% hang!)
    end
    CUDA-->>API: Merged 48 kHz AI High-Band Audio
    API->>RUST: Linear-Phase FIR Crossover + Phase 2 Mastering + 4× True Peak + QC
    RUST-->>API: Mastered WAV + Full QC Metrics
    API-->>UI: Job Complete -> Auto-Load Slots A (Orig) / B (48K) / C (Master)
```

- **Kháng lỗi đổi màn hình (`Win+P` / cắm rút HDMI-DP)**: `MainWindow` lắng nghe sự kiện `Screens.Changed` của Avalonia, debounce `1.5s` rồi thông báo `ai_sidecar` tự động tái chế context OpenVINO iGPU mà không bao giờ treo ứng dụng.
- **Bảo vệ VRAM màn hình ngoài**: Trước mỗi batch, `igpu_engine.py` đọc `torch.cuda.mem_get_info()` và luôn chừa tối thiểu `1.4 GB` VRAM cho Windows DWM để tránh tràn sang Shared System RAM gây tụt tốc độ 10×.

---

## 6. Bản Đồ Thành Phần & Trách Nhiệm (Component Matrix)

| Lớp | Module / Crate | Trách nhiệm chính |
| :--- | :--- | :--- |
| **Desktop UI (`desktop_app/`)** | `Views/MainWindow.*`, `Views/MiniMetersDockWindow.*` | Cửa sổ Studio 7 Tab & cửa sổ nổi MiniMeters Dock (DPI-aware `WorkingArea` snap, `GridSplitter`, stealth hover). |
| | `Controls/*` (`PitchSpectrumControl`, `ScrollingSpectrogramControl`, `VectorscopeControl`, `MultibandWaveformControl`, `CompactLufsBarControl`, `OscilloscopeControl`) | 6 bộ đồng hồ custom vẽ trực tiếp bằng Avalonia `DrawingContext` / `WriteableBitmap` ở 60 FPS. |
| | `Services/StudioAudioPlayer.cs`, `AudioDeviceEnumeratorService.cs` | Phát A/B/C đồng bộ mẫu, Dual-Out Master + Booth/Headphones, WASAPI Shared/Exclusive & ASIO Pro. |
| | `Services/SystemLoopbackService.cs`, `PerProcessLoopbackCapture.cs`, `AudioSessionDucker.cs` | Bắt âm thanh toàn hệ thống hoặc theo PID ứng dụng, tự cô lập tiếng gốc / VB-CABLE. |
| | `Services/PythonSidecarService.cs`, `Interop/WindowsJobObject.cs` | Khởi tạo, giám sát vòng đời & thu hồi sạch Python Sidecar. |
| **Rust Core (`native_core/`)** | `vexaldsp-dsp-core` | 10 module DSP AVX2+FMA: `analyzer_rt`, `club_stage_sim`, `ebur128`, `filters`, `fusion`, `inspector`, `live_preview`, `mastering`, `stem_mixer`, `waveform`. |
| | `vexaldsp-live-stems` | 6 module tách stem thời gian thực: `stft_stream`, `inference`, `mdx_stream`, `drift`, `governor`, `engine`. |
| | `vexaldsp-ffi` & `vexaldsp-py` | Cầu nối C-ABI (`vexaldsp_ffi.dll`) cho C# và PyO3 (`vexaldsp_native.pyd`) cho Python. |
| **AI Sidecar (`ai_sidecar/`)** | `server.py`, `app.py`, `inference.py` | Máy chủ FastAPI/WebSocket nội bộ, quản lý vòng đời model AudioSR & VRAM offload. |
| | `audiosr/igpu_engine.py`, `audiosr/igpu_worker.py` | Điều phối Dual-GPU CUDA + OpenVINO iGPU cô lập tiến trình + Circuit Breaker. |
| | `hybrid_fusion.py`, `edm_postprocess.py`, `club_qc_analyzer.py`, `stem_models.py`, `stem_separator.py` | Ghép phổ lai, hậu kỳ mastering, kiểm chuẩn Club QC và tách Stem UVR (HTDemucs v4 / MDX-HQ3). |

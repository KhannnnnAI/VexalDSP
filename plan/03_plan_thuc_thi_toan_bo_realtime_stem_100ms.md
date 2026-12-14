# Plan 03 — Kế Hoạch Thực Thi Toàn Bộ Hệ Thống Tách Stem Thời Gian Thực (< 100 ms)

> **Vai trò:** Đây là **Plan 3/3** — bản kế hoạch kỹ thuật thực thi đầy đủ từ A đến Z, phân tích trực tiếp bản thiết kế gốc [ki_n_tr_c_h_th_ng_t_ch_stem_realtime_100ms.md](file:///f:/Project%20Code/versatile_audio_super_resolution-main/plan/ki_n_tr_c_h_th_ng_t_ch_stem_realtime_100ms.md) trên nền tảng **VexalDSP** (`.NET 10 / Avalonia 12` + `Rust native_core`).
> - **Điều kiện tiên quyết:** Hoàn tất chuẩn bị theo **[Plan 01](file:///f:/Project%20Code/versatile_audio_super_resolution-main/plan/01_plan_chuan_bi_realtime_stem_100ms.md)** và vượt qua cổng kiểm tra tương ứng tại **[Plan 02](file:///f:/Project%20Code/versatile_audio_super_resolution-main/plan/02_plan_kiem_tra_san_sang_realtime_stem_100ms.md)** (`GATE A` cho GĐ 0–1, `GATE B` cho GĐ 2, `GATE C` cho GĐ 4).

---

## 1. Phân Tích Nút Thắt Hiện Tại & 5 Rủi Ro Kỹ Thuật Trọng Yếu

### 1.1. Hiện trạng VexalDSP (`380–500 ms`) vs. Mục tiêu (`< 100 ms`)

| Tầng xử lý | Codebase hiện tại | Mục tiêu < 100 ms | Thay đổi cốt lõi |
| :--- | :--- | :--- | :--- |
| **Audio Capture** | [ProcessExcludeLoopbackCapture.cs](file:///f:/Project%20Code/versatile_audio_super_resolution-main/desktop_app/AudioSR.Studio/Services/ProcessExcludeLoopbackCapture.cs) — chỉ có `EXCLUDE`, polling `Thread.Sleep(4)`, buffer 100 ms | Per-Process `INCLUDE`/`EXCLUDE`, Event-Driven, gói `10 ms`, MMCSS `Pro Audio` | Nâng cấp sang Event-Driven + chọn đúng PID ứng dụng |
| **Cô lập âm gốc** | [AudioSessionDucker.cs](file:///f:/Project%20Code/versatile_audio_super_resolution-main/desktop_app/AudioSR.Studio/Services/AudioSessionDucker.cs) + [WindowsDefaultDeviceSwitcher.cs](file:///f:/Project%20Code/versatile_audio_super_resolution-main/desktop_app/AudioSR.Studio/Services/WindowsDefaultDeviceSwitcher.cs) | Zero-Bleed không dội tiếng gốc | Tái sử dụng 2 chế độ + giới hạn ducking theo đúng Target PID |
| **Truyền & Suy luận AI** | [LiveStemStreamClient.cs](file:///f:/Project%20Code/versatile_audio_super_resolution-main/desktop_app/AudioSR.Studio/Services/LiveStemStreamClient.cs) (hop 256 ms + WebSocket) → [live_stem_worker.py](file:///f:/Project%20Code/versatile_audio_super_resolution-main/versatile_audio_super_resolution-main/live_stem_worker.py) (HTDemucs/MDX non-causal) | Suy luận **in-process** qua Rust + ONNX Runtime DirectML/CUDA/CPU INT8 (`hop = 512`, `T_inf = 4–8 ms`) | Loại bỏ hoàn toàn WebSocket & Python khỏi đường âm thanh live |
| **Mixing & Phase** | [stem_mixer.rs](file:///f:/Project%20Code/versatile_audio_super_resolution-main/native_core/crates/audiosr-dsp-core/src/stem_mixer.rs) (Zero-Alloc, 12 ms Cosine Ramp, Residual `< -110 dBFS`) | Zero-Alloc + Phase-Coherent Summing (cRM + Mixture Consistency) | Tái sử dụng trực tiếp trong Rust, nối thẳng với Output RingBuffer |
| **Clock Drift & Load** | `ConcurrentQueue` (có heap alloc), chưa có chống drift & throttling | Lock-Free SPSC RingBuffer + Hermite Resampler + Adaptive Bypass `> 16 kHz` | Xây dựng mới trong crate `audiosr-live-stems` |

### 1.2. Năm Rủi Ro Kỹ Thuật Cần Xử Lý Trong Thiết Kế

1. **Chưa có sẵn Pretrained Checkpoint chính thức cho Band-SCNet Causal:**
   - Tách thành **2 track song song**: (a) Dựng hoàn chỉnh Rust ONNX Causal Streaming Engine + benchmark `< 90 ms` trước bằng model causal chuẩn tensor contract; (b) Chạy pipeline **Knowledge Distillation** (từ `HTDemucs v4` / `SCNet-Large` có sẵn trên máy) + `MUSDB18-HQ` để huấn luyện checkpoint đạt `SDR > 7.5 dB` (kèm phương án dự phòng `HS-TasNet`).
2. **Bẫy Windows WASAPI `IAudioSessionControl::SetMute = true`:**
   - Gọi `SetMute(true)` sẽ làm luồng Process Loopback thu về toàn số `0.0f` (im lặng).
   - **Giải pháp:** Giữ kiến trúc 2 tầng đã kiểm chứng của VexalDSP: Mode A (**Virtual Sink `-∞ dB`** qua VB-CABLE nếu có) + Mode B (**Sub-Audible Session Ducking `-92..-115 dB`** theo đúng Target PID + makeup gain Float32 + `IAudioSessionEvents` re-lock `< 1 ms`).
3. **Toán học Cửa sổ STFT & Ngân sách Độ trễ 92 ms:**
   - Khóa cấu hình chuẩn ở `fs = 44,100 Hz`:
     - `Capture (WASAPI Event-Driven)`: **`10.0 ms`**
     - `STFT/iSTFT OLA` (`n_fft = 2048`, `hop = 512` = `11.6 ms`, asymmetric window hoặc 1-frame lookahead): **`46.4 – 58.0 ms`**
     - `ONNX Inference` (`1 hop = 512 samples`, deadline cứng `< 11.6 ms`): **`4.0 – 8.0 ms`**
     - `Mixer + Output (WASAPI Event-Driven / ASIO)`: **`10.0 – 12.0 ms`**
     - **Tổng thực tế:** **`75 – 88 ms`** (dư margin an toàn `12–25 ms` dưới ngưỡng `100 ms`).
4. **ONNX DirectML không tương thích `torch.stft` & `rfft` nội bộ:**
   - Tách toàn bộ STFT/iSTFT ra tầng DSP **Rust (`realfft`)**; thay các khối `rfft`/`irfft` bên trong mạng bằng ma trận DFT tĩnh (`MatMul`); xuất đồ thị thuần `Float32`/`Float16` thực (`opset 17+`).
5. **Thống nhất Tech Stack trên Rust + Avalonia 12:**
   - Đặt toàn bộ Real-Time Engine + ONNX Runtime (`ort`) + RingBuffer + Drift + Mixer vào crate Rust mới `audiosr-live-stems` (xuất qua `audiosr_ffi.dll`), giữ C#/.NET 10 cho UI Avalonia, liệt kê thiết bị/PID và điều phối luồng WASAPI/ASIO.

---

## 2. Kiến Trúc Đích 3 Luồng Zero-Allocation

```mermaid
flowchart LR
    subgraph Source["Nguồn phát (Spotify / Chrome / System)"]
        APP["Target Process Tree (PID)"]
    end

    subgraph T1["Thread 1: Capture (MMCSS Pro Audio, Zero-Alloc)"]
        CAP["WASAPI Per-Process Loopback\nINCLUDE / EXCLUDE • Event-Driven 10ms"]
        ISO["Zero-Bleed Isolation\nVirtual Sink (-∞ dB) / PID Sub-Audible Lock"]
        RBIN["Lock-Free SPSC RingBuffer (In)\nPre-allocated Float32 Pool"]
    end

    subgraph T2["Thread 2: Rust Native AI Engine (audiosr-live-stems)"]
        STFT["Causal STFT (realfft)\nn_fft=2048, hop=512 (11.6ms)"]
        ORT["ONNX Runtime (ort)\nDirectML FP16 / CUDA / CPU INT8\nIO-Binding Zero-Copy + Ping-Pong State"]
        GOV["Adaptive Load Governor\nT_inf > 10.5ms -> Bypass >16kHz"]
        ISTFT["Mixture Consistency + iSTFT (OLA)\n4 Stems + Exact Residual"]
        RBOUT["Lock-Free SPSC RingBuffer (Out)\n4x Stereo + Residual"]
    end

    subgraph T3["Thread 3: Render & Mixer (Zero-Alloc, Time-Critical)"]
        DRIFT["Clock Drift PI Controller\n4-pt Hermite Resampler (0.9998x..1.0002x)"]
        MIX["Rust StemMixerEngine\nGain/Mute/Solo + 12ms Cosine Ramp"]
        OUT["WASAPI Event-Driven / ASIO\n(10-12 ms Buffer)"]
    end

    subgraph UI["Avalonia 12 UI (30-60 FPS)"]
        VM["TestAnalyzerViewModel\nApp Picker • Faders • Presets • Latency HUD"]
    end

    APP --> CAP
    APP -.-> ISO
    CAP --> RBIN
    RBIN --> STFT
    STFT --> ORT
    ORT --> GOV
    GOV --> ISTFT
    ISTFT --> RBOUT
    RBOUT --> DRIFT
    DRIFT --> MIX
    MIX --> OUT
    MIX -. Lock-Free Atomics .-> VM
    ORT -. T_inf / Drift / Mode .-> VM
```

---

## 3. Lộ Trình Thực Thi Chi Tiết 5 Giai Đoạn

### Giai đoạn 0 — Khung Crate, Tensor Contract & Bộ Đo Độ Trễ (`GATE A` • 2–3 ngày)

- **File tạo/sửa:**
  - `native_core/crates/audiosr-live-stems/Cargo.toml` & `src/lib.rs`
  - [native_core/Cargo.toml](file:///f:/Project%20Code/versatile_audio_super_resolution-main/native_core/Cargo.toml) (thêm workspace member)
  - `scripts/realtime_stem_model/measure_impulse_latency.py`
- **Công việc cụ thể:**
  1. Tạo crate `audiosr-live-stems` với dependencies: `audiosr-dsp-core`, `ort` (`directml`, `cuda`, `load-dynamic`), `rtrb`, `realfft`, `num-complex`.
  2. Chốt **Causal ONNX Tensor Contract (`spec_v1`)**:
     - Input: `input_spec [1, 4, 1025, 1]` (L/R Real & Imag) + `state_in_0..K`.
     - Output: `output_masks [1, 4, 4, 1025, 1]` (4 stems × L/R Real & Imag cRM) + `state_out_0..K`.
  3. Viết tool đo tự động **Impulse Loopback Latency** qua VB-CABLE: phát xung 1 sample tại `t0`, bắt đỉnh ở đầu ra tại `t1`, báo cáo `E2E ms`, `P50/P95/P99`, và `Null-Test dBFS`.
- **Nghiệm thu GĐ 0:** `cargo build --release` tạo `audiosr_ffi.dll` sạch; DirectML smoke test chạy thành công trên cả RTX 4060 và Intel UHD.

---

### Giai đoạn 1 — Per-Process Loopback & Zero-Alloc Passthrough < 25 ms (`GATE A` • Tuần 1)

- **File tạo/sửa:**
  - `desktop_app/AudioSR.Studio/Services/PerProcessLoopbackCapture.cs` (mở rộng từ [ProcessExcludeLoopbackCapture.cs](file:///f:/Project%20Code/versatile_audio_super_resolution-main/desktop_app/AudioSR.Studio/Services/ProcessExcludeLoopbackCapture.cs))
  - `desktop_app/AudioSR.Studio/Services/AudioSourceSessionEnumerator.cs`
  - [AudioSessionDucker.cs](file:///f:/Project%20Code/versatile_audio_super_resolution-main/desktop_app/AudioSR.Studio/Services/AudioSessionDucker.cs)
  - `native_core/crates/audiosr-live-stems/src/ring_buffer.rs`
  - `native_core/crates/audiosr-live-stems/src/stft_stream.rs`
  - `native_core/crates/audiosr-live-stems/src/engine.rs`
- **Công việc cụ thể:**
  1. **Capture Event-Driven & Per-Process:**
     - Hỗ trợ cả `PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE (0)` và `EXCLUDE (1)`.
     - Chuyển từ `Thread.Sleep(4)` sang `AUDCLNT_STREAMFLAGS_EVENTCALLBACK` + `SetEventHandle` + `WaitForSingleObject`; rút WASAPI buffer về `20 ms`.
     - Đăng ký MMCSS `"Pro Audio"` (`AvSetMmThreadCharacteristicsW`) cho cả Capture Thread và Render Thread.
     - Ghi thẳng PCM từ unmanaged COM buffer vào Rust RingBuffer qua con trỏ (Zero-Alloc, không tạo `float[]` mới).
  2. **Liệt kê & Cô lập theo đúng PID:**
     - `AudioSourceSessionEnumerator` quét `IAudioSessionManager2` trả về danh sách app đang phát (`PID`, `RootTreePid`, `ProcessName`, `SessionName`, `Peak`).
     - Thêm `StartDuckingTargetPid(uint rootPid)` trong `AudioSessionDucker` để chỉ hạ âm lượng đúng ứng dụng đích khi chạy Mode B.
  3. **Causal STFT/iSTFT Streaming trong Rust (`stft_stream.rs`):**
     - `n_fft = 2048`, `hop_size = 512`, cửa sổ sqrt-Hann (hoặc asymmetric analysis/synthesis window) đáp ứng COLA (Constant Overlap-Add).
     - Pre-allocate toàn bộ scratch buffers (FFT plan, real/complex buffers, OLA accumulator).
- **Nghiệm thu GĐ 1:**
  - Raw Passthrough latency **`≤ 25 ms`**; STFT→iSTFT Identity latency **`≤ 70 ms`**.
  - COLA Null-Test sai số **`< -100 dBFS`**.
  - Soak test 4 giờ liên tục: `0 xruns`, RAM phẳng, `0` cấp phát heap trên audio threads.

---

### Giai đoạn 2 — Causal Band-SCNet & In-Process ONNX Streaming (`GATE B` • Tuần 2–3)

- **File tạo/sửa:**
  - `scripts/realtime_stem_model/band_scnet_causal.py`
  - `scripts/realtime_stem_model/export_causal_onnx.py`
  - `scripts/realtime_stem_model/train_distill_causal.py`
  - `scripts/realtime_stem_model/eval_sdr_musdb.py`
  - `native_core/crates/audiosr-live-stems/src/inference.rs`
  - [native_core/crates/audiosr-ffi/src/lib.rs](file:///f:/Project%20Code/versatile_audio_super_resolution-main/native_core/crates/audiosr-ffi/src/lib.rs)
  - [NativeDspInterop.cs](file:///f:/Project%20Code/versatile_audio_super_resolution-main/desktop_app/AudioSR.Studio/Interop/NativeDspInterop.cs)
  - `desktop_app/AudioSR.Studio/Services/NativeLiveStemEngine.cs`
- **Công việc cụ thể:**
  1. **Kiến trúc `BandSCNetCausalStateful` (PyTorch):**
     - ~2.5–3.0M tham số, Sub-band Compression chia phổ không đều (giữ chi tiết cao `0–4 kHz`, nén mạnh `> 8 kHz`).
     - Toàn bộ tích chập thời gian là **Causal Conv** nhận explicit ring cache; chuỗi thời gian dùng **Unidirectional GRU** với hidden state đầu vào/ra rõ ràng.
     - Không dùng `torch.stft` / `torch.fft.rfft` trong graph (thay bằng ma trận DFT tĩnh `MatMul`).
     - Đầu ra: **Complex Ratio Mask (cRM)** cho 4 stems + tầng **Mixture Consistency**:
       $$\hat{S}_k^{\text{mc}}(f,t) = \hat{S}_k(f,t) + \frac{1}{4}\left(X(f,t) - \sum_{j=1}^{4}\hat{S}_j(f,t)\right)$$
  2. **Export & Quantize ONNX (`export_causal_onnx.py`):**
     - Xuất 3 bản: `band_scnet_fp32.onnx`, `band_scnet_fp16.onnx` (DirectML/CUDA), `band_scnet_int8.onnx` (CPU/OpenVINO).
     - Kiểm chứng numerical parity giữa PyTorch streaming và ONNX stateful trên 500 frames (`max_abs_diff < 1e-3`).
  3. **Training / Knowledge Distillation (`train_distill_causal.py`):**
     - Kết hợp `MUSDB18-HQ` (ground-truth) + pseudo-stems từ Teacher `HTDemucs v4`.
     - Hàm mất mát: `Complex L1 + Multi-Resolution STFT Loss + Si-SDR Loss`.
     - Chạy đánh giá định kỳ bằng `eval_sdr_musdb.py` trên 50 tracks test của MUSDB18-HQ.
  4. **Rust ONNX Streaming Runtime (`inference.rs`):**
     - Tự động chọn Execution Provider: `DirectML (FP16)` → `CUDA (FP16)` → `OpenVINO/CPU (INT8)`.
     - Cấp phát cố định **Ping-Pong State Pool (A/B)** & **IO Binding** lúc khởi tạo (Zero-Alloc & Zero-Copy trong vòng lặp inference).
     - Warm-up 5 frames im lặng trước khi unmute output để compile shader DirectML.
  5. **Hợp đồng FFI C-ABI (`audiosr-ffi` ↔ `NativeDspInterop.cs`):**
     - `live_engine_create(model_path, ep_mode, sample_rate, hop_size) -> Handle`
     - `live_engine_destroy(handle)`
     - `live_engine_push_input(handle, pcm_ptr, frames) -> pushed_frames`
     - `live_engine_pull_output(handle, out_ptr, frames) -> pulled_frames`
     - `live_engine_set_stem_params(handle, idx, mute, solo, kill, gain_db, pan)`
     - `live_engine_get_telemetry(handle, out_telemetry_ptr)` (trả `infer_ms`, `e2e_ms`, `buffer_fill_ms`, `drift_ppm`, `throttle_level`, `ep_active`, `meters`).
- **Nghiệm thu GĐ 2:**
  - `T_inf` (P95) **`< 8.0 ms`** (DirectML FP16 trên GPU tầm trung/RTX 4060) và **`< 10.0 ms`** (CPU INT8, tải CPU `< 35%`).
  - Tổng độ trễ đầu cuối đo bằng Impulse test **`< 100 ms`** (`85–92 ms`).
  - Null-test khi 4 fader ở `0 dB`: sai lệch **`< -90 dBFS`**.
  - Median SDR trên MUSDB18-HQ: **`> 7.5 dB`**.

---

### Giai đoạn 3 — Chống Trôi Đồng Hồ (Clock Drift) & Bộ Điều Tiết Tải (`GATE B` • Tuần 4)

- **File tạo/sửa:**
  - `native_core/crates/audiosr-live-stems/src/drift.rs`
  - `native_core/crates/audiosr-live-stems/src/governor.rs`
- **Công việc cụ thể:**
  1. **Clock Drift Compensation (`drift.rs`):**
     - Đo mức lấp đầy trung bình (EMA 2 giây) của `Output RingBuffer` so với điểm cân bằng `target_fill = 12 ms`.
     - Bộ điều khiển **PI Controller** (deadband `±1.5 ms`) xuất hệ số `resample_ratio ∈ [0.9995, 1.0005]` (thông thường `0.9998–1.0002`, biến đổi cao độ `< 0.35 cent`, vô hình với tai người).
     - Bộ nội suy **4-point Cubic Hermite Resampler** (Zero-Alloc) thực thi trực tiếp trên Render Thread.
     - Cơ chế **Glitch Recovery**: nếu lệch đột ngột `> ±30 ms` (sleep/wake/đổi thiết bị), crossfade mượt `10 ms` về đúng `target_fill`.
  2. **Adaptive Thermal & Load Throttling (`governor.rs`):**
     - Cửa sổ trượt 16 frames theo dõi `T_inf` với cơ chế Hysteresis (chống giật chuyển chế độ):
       - **Level 0 (High Purity — `T_inf < 8.0 ms`):** Toàn dải `0–22.05 kHz`.
       - **Level 1 (Eco High-Band Bypass — `T_inf > 10.5 ms` trong 5 frames liên tiếp):** Bỏ tách dải `> 16 kHz` (giữ nguyên phổ gốc pha chuẩn cộng lại), cắt tải ~25%.
       - **Level 2 (Emergency Safe Bypass — `T_inf > 13.0 ms` hoặc sắp underrun):** Crossfade `12 ms` sang passthrough gốc, tự hồi phục về Level 1/0 khi `T_inf < 7.5 ms` ổn định trong 2 giây.
- **Nghiệm thu GĐ 3:**
  - Giả lập lệch xung nhịp `±50 ppm` trong 60 phút: sai lệch độ trễ cuối phiên **`≤ ±2 ms`**.
  - Stress test tải CPU 90% / chạy tác vụ GPU song song: tự hạ tải mượt, **`0 audio dropouts`**, giữ độ trễ **`< 100 ms`**.

---

### Giai đoạn 4 — Giao Diện Avalonia, Preset Một Chạm & Đóng Gói `< 80 MB` (`GATE C` • Tuần 5)

- **File tạo/sửa:**
  - [TestAnalyzerViewModel.cs](file:///f:/Project%20Code/versatile_audio_super_resolution-main/desktop_app/AudioSR.Studio/ViewModels/TestAnalyzerViewModel.cs) & View XAML tương ứng
  - [AudioSR.Studio.csproj](file:///f:/Project%20Code/versatile_audio_super_resolution-main/desktop_app/AudioSR.Studio/AudioSR.Studio.csproj)
  - `scripts/package_installer.iss` (Inno Setup)
- **Công việc cụ thể:**
  1. **Hoàn thiện UI Live Stems (giới hạn làm tươi VU/Telemetry ở 30–60 FPS để nhường GPU cho AI):**
     - **App Source Picker:** Chọn `System All (Exclude VexalDSP)` hoặc từng ứng dụng đang phát (`Spotify`, `Chrome`, `Edge`, ...).
     - **Engine Selector:** Mặc định **`Native Causal ONNX (<100 ms)`** (vẫn giữ tùy chọn cũ để so sánh A/B nếu cần).
     - **4 Fader Studio + Nút Preset Một Chạm:**
       - *Tắt Vocal / Karaoke* (`Vocals = Mute`)
       - *Chỉ giữ Trống & Bass* (`Drums + Bass = Solo`)
       - *Tách Vocal sạch (Acapella)* (`Vocals = Solo`)
       - *Bản gốc 0 dB* (Reset toàn bộ)
     - **Telemetry HUD:** Hiển thị `E2E ms`, `T_inf ms`, `EP (DirectML/CUDA/CPU)`, `Clock Drift ppm`, `Purity / Eco Mode`, `Isolation Tag`.
  2. **Tối ưu & Đóng gói `< 80 MB`:**
     - Build Release Rust `audiosr_ffi.dll` (`opt-level=3`, `lto="thin"`, `strip="symbols"`).
     - Publish `.NET 10` (Trimmed/ReadyToRun) + `onnxruntime.dll` + `DirectML.dll` + `band_scnet_fp16.onnx` (`~10–15 MB`).
     - Đóng gói bằng Inno Setup 6, kiểm tra dung lượng bộ cài **`< 80 MB`** và thời gian khởi động **`< 0.5 s`**.

---

## 4. Ma Trận Nghiệm Thu Cuối Cùng

| Tiêu chí | Phương pháp đo | Ngưỡng PASS |
| :--- | :--- | :--- |
| **Độ trễ đầu cuối (E2E)** | Impulse Loopback Test qua VB-CABLE | **`< 100 ms`** (mục tiêu `85–92 ms`) |
| **Thời gian suy luận (`T_inf`)** | Telemetry Rust P95 | **`< 8 ms`** (GPU DirectML FP16) / **`< 10 ms`** (CPU INT8) |
| **Chất lượng tách (SDR)** | `eval_sdr_musdb.py` (50 tracks MUSDB18-HQ) | Median **`> 7.5 dB`** |
| **Bảo toàn pha (Null-Sum)** | Trừ Output (all `0 dB`) với Input bù trễ | **`< -90 dBFS`** |
| **Chống trôi đồng hồ** | Soak test 4 giờ (Loopback → Bluetooth / USB DAC) | Độ lệch buffer **`≤ ±2 ms`**, **`0 xruns`** |
| **Tài nguyên phần cứng tầm trung** | Test trên Intel UHD + CPU affinity 4–6 nhân | RAM **`< 250 MB`**, CPU **`< 35%`** (chế độ CPU INT8) |
| **Kích thước đóng gói** | File cài đặt Inno Setup Release (gồm cả model) | **`< 80 MB`** |

---

## 5. Ba Quyết Định Cần Chốt Trước Khi Bắt Đầu GĐ 0

1. **Tích hợp hay tách app riêng:** Tích hợp thẳng vào **VexalDSP** hiện tại (khuyến nghị) hay tạo project desktop mới độc lập?
2. **Chiến lược Model Causal:** Dựng xong toàn bộ Rust Native ONNX Engine + benchmark `< 90 ms` trước rồi chạy Knowledge Distillation từ `HTDemucs v4` để lấy checkpoint đạt `SDR > 7.5 dB`, hay bạn đã có checkpoint causal riêng?
3. **Cơ chế Zero-Bleed:** Xác nhận sử dụng 2 chế độ tự động (**Virtual Sink `-∞ dB`** + **Sub-Audible Session Ducking theo đúng PID**) thay cho `SetMute(true)` (do hạn chế của Windows WASAPI).

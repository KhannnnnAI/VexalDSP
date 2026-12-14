# Plan 01 — Kế Hoạch Chuẩn Bị Tài Nguyên & Môi Trường (Realtime Stem < 100 ms)

> **Vai trò:** Đây là **Plan 1/3** trong bộ kế hoạch triển khai hệ thống tách stem thời gian thực `< 100 ms` dựa trên [ki_n_tr_c_h_th_ng_t_ch_stem_realtime_100ms.md](file:///f:/Project%20Code/versatile_audio_super_resolution-main/plan/ki_n_tr_c_h_th_ng_t_ch_stem_realtime_100ms.md).
> - Sau khi hoàn tất các bước trong file này, chạy kiểm định tại **[Plan 02 — Kiểm tra đã đủ chưa](file:///f:/Project%20Code/versatile_audio_super_resolution-main/plan/02_plan_kiem_tra_san_sang_realtime_stem_100ms.md)**.
> - Khi đạt trạng thái `GO`, triển khai code theo **[Plan 03 — Thực thi toàn bộ](file:///f:/Project%20Code/versatile_audio_super_resolution-main/plan/03_plan_thuc_thi_toan_bo_realtime_stem_100ms.md)**.

---

## 1. Bảng Tổng Hợp Hiện Trạng Máy Hiện Tại

Kết quả rà soát thực tế trên máy phát triển hiện tại:

| Nhóm | Hạng mục | Hiện trạng thực tế | Phân loại |
| :--- | :--- | :--- | :---: |
| **OS** | Windows 11 26H2 (Build `26300`) | Hỗ trợ đầy đủ WASAPI Per-Process Loopback (`>= 20348`) | ✅ Đã có |
| **CPU / RAM** | Intel Core `i9-14900HX` • `31.6 GB RAM` | Đủ dev/build/test & giả lập máy tầm trung qua CPU affinity | ✅ Đã có |
| **GPU** | `RTX 4060 Laptop (8 GB)` + `Intel UHD Graphics` | Test được cả GPU rời (CUDA/DirectML) và iGPU (DirectML) | ✅ Đã có |
| **Ổ cứng** | `C:` trống `389.1 GB` • `F:` trống `40.9 GB` | **Bắt buộc đặt Dataset (~30 GB) ở ổ `C:`**, không để trên `F:` | ⚠️ Lưu ý |
| **Desktop SDK** | `.NET SDK 10.0.403`, Avalonia `12.1.2`, NAudio `2.2.1` | Đã cấu hình sẵn trong `desktop_app/AudioSR.Studio` | ✅ Đã có |
| **Native SDK** | `rustc 1.100.1`, `cargo 1.100.1` | Đã cấu hình sẵn trong `native_core` | ✅ Đã có |
| **Teacher Models** | `HTDemucs v4`, `MDX-HQ3` (UVR Models) | Có sẵn tại `C:\Users\AI\AppData\Local\Programs\Ultimate Vocal Remover\models` | ✅ Đã có |
| **Native ORT DirectML** | `onnxruntime.dll` + `DirectML.dll` (C API cho Rust) | Chưa có bản DLL DirectML trong repo | ⬜ Cần chuẩn bị |
| **Rust Crates** | `ort`, `rtrb`, `windows` (WASAPI/MMCSS) | Chưa thêm vào `native_core` | ⬜ Cần chuẩn bị |
| **Python Eval/Export** | `museval` / `fast-bss-eval`, `onnxconverter-common`, `onnxsim` | Chưa cài trong `venv` | ⬜ Cần chuẩn bị |
| **Dataset chuẩn** | `MUSDB18-HQ` (~30 GB) + tập nhạc EDM/Pop mẫu | Chưa tải về máy | ⬜ Cần chuẩn bị |
| **Audio QA Bench** | `VB-CABLE` + bộ file `Impulse/Chirp` & 10 đoạn nhạc chuẩn | Chưa cài/chưa tạo | ⬜ Cần chuẩn bị |
| **Đóng gói** | `Inno Setup` (tạo bộ cài `< 80 MB`) | Chuẩn bị cho Giai đoạn 4 | ⬜ Cần chuẩn bị |

---

## 2. Kế Hoạch Chuẩn Bị Chi Tiết Theo 5 Nhóm Việc

### Nhóm 1 — Chuẩn bị Hạ tầng Native AI (Rust + ONNX Runtime DirectML)
*Cần hoàn thành trước **Giai đoạn 0** (Bắt buộc).*

1. **Tạo thư mục lưu binary native** trong repo:
   - `f:\Project Code\versatile_audio_super_resolution-main\native_core\vendor\onnxruntime\win-x64\`
2. **Tải gói `Microsoft.ML.OnnxRuntime.DirectML`** (khuyến nghị bản `1.20.x` hoặc phiên bản khớp 100% với crate Rust `ort = "2.0.0-rc.*"`):
   - Tải gói `.nupkg` từ NuGet (`Microsoft.ML.OnnxRuntime.DirectML`), giải nén (đổi đuôi thành `.zip`) và lấy:
     - `runtimes/win-x64/native/onnxruntime.dll`
     - `runtimes/win-x64/native/onnxruntime.lib`
     - `runtimes/win-x64/native/DirectML.dll` (hoặc lấy bản mới nhất từ gói NuGet `Microsoft.AI.DirectML`)
   - Copy vào `native_core/vendor/onnxruntime/win-x64/`.
3. **Chuẩn bị danh sách crate Rust cho `audiosr-live-stems`** (sẽ thêm vào `Cargo.toml` ở GĐ 0):
   - `ort = { version = "2.0.0-rc.*", features = ["directml", "cuda", "load-dynamic"] }`
   - `rtrb = "0.3"` (lock-free SPSC ring buffer zero-allocation)
   - `realfft = "3.4"` & `rustfft = "6.2"` (đã có trong `audiosr-dsp-core`)
   - `windows` (nếu gọi WASAPI Event-Driven / `AvSetMmThreadCharacteristicsW` MMCSS trực tiếp từ Rust)

---

### Nhóm 2 — Chuẩn bị Môi trường Python (Export ONNX, Lượng tử hóa & Đo SDR)
*Cần hoàn thành trước **Giai đoạn 2**.*

1. **Bổ sung gói còn thiếu vào `venv` hiện tại** (giữ nguyên `torch 2.0.1+cu118` và `onnxruntime-gpu 1.16.3` để không làm hỏng AudioSR/UVR đang chạy):
   ```powershell
   & "f:\Project Code\versatile_audio_super_resolution-main\venv\Scripts\pip.exe" install fast-bss-eval onnxconverter-common onnxsim
   ```
   > Lưu ý: **Không cài `onnxruntime-directml` vào cùng `venv` này** vì nó ghi đè/xung đột với `onnxruntime-gpu`. Nếu muốn benchmark DirectML từ Python, tạo một venv riêng nhỏ `venv_dml`.
2. **Tạo môi trường Training riêng (Khuyến nghị nếu tự train/distill Band-SCNet):**
   - Cài Python `3.11` (nếu chưa có) và tạo `C:\Envs\stem_train_venv` với:
     - `torch >= 2.4` + `torchaudio` (CUDA 12.1) — hỗ trợ AMP FP16/BF16, SDPA và `torch.compile` nhanh hơn ~30–40% so với Torch 2.0.1.
     - `museval`, `fast-bss-eval`, `onnx`, `onnxsim`, `onnxconverter-common`, `soundfile`, `scipy`, `einops`, `tqdm`, `tensorboard`.

---

### Nhóm 3 — Chuẩn bị Dữ liệu Huấn luyện, Mã nguồn Kiến trúc & Compute
*Cần chuẩn bị song song trong **Tuần 1** để kịp **Giai đoạn 2**.*

1. **Chuẩn bị ổ lưu trữ dataset trên ổ `C:`** (tránh làm đầy ổ `F:`):
   ```powershell
   New-Item -ItemType Directory -Force -Path "C:\Datasets\musdb18hq", "C:\Datasets\distill_stems", "C:\Datasets\checkpoints_causal"
   ```
2. **Tải Dataset chuẩn MUSDB18-HQ (~22–30 GB):**
   - Nguồn chính thức (miễn phí cho nghiên cứu): Zenodo `MUSDB18-HQ` (44.1 kHz WAV lossless, 100 bài train + 50 bài test, mỗi bài 5 file: `mixture.wav`, `vocals.wav`, `drums.wav`, `bass.wav`, `other.wav`).
   - Giải nén vào `C:\Datasets\musdb18hq\` sao cho cấu trúc là:
     - `C:\Datasets\musdb18hq\train\<track_name>\*.wav`
     - `C:\Datasets\musdb18hq\test\<track_name>\*.wav`
3. **Chuẩn bị Tập mở rộng cho Knowledge Distillation (EDM / Pop / Club):**
   - Gom 50–200 bài nhạc sạch (WAV/FLAC) vào `C:\Datasets\distill_raw\`.
   - Sử dụng chính Teacher `HTDemucs v4` (đã có sẵn trong UVR Models) chạy batch tạo pseudo-stems lưu vào `C:\Datasets\distill_stems\`.
4. **Chuẩn bị mã nguồn tham khảo kiến trúc Causal:**
   - Clone tham khảo (chỉ đọc, không sửa repo chính) vào `C:\Datasets\ref_repos\`:
     - `starrytong/SCNet` (cấu trúc Sparse Compression gốc)
     - `olivepicker/band_scnet_pytorch` (cấu trúc Band-SCNet tham chiếu)
     - `lucidrains/HS-TasNet` (phương án dự phòng độ trễ thuật toán `23–64 ms`)
5. **Dự trù Compute huấn luyện:**
   - **Local (`RTX 4060 8 GB`):** Đủ cho viết model, unit test causal equivalence, overfit 2–5 bài, export ONNX FP16/INT8 và fine-tune nhẹ.
   - **Cloud GPU (Khuyến nghị khi train full đạt `SDR > 7.5 dB`):** Chuẩn bị tài khoản RunPod / Vast.ai (1x RTX 4090 ~20–35 giờ, chi phí thấp ~\$10–\$20) để rút ngắn thời gian train từ 4–5 ngày xuống ~1 ngày.

---

### Nhóm 4 — Chuẩn bị Audio QA Test Bench (Đo Latency, Bleed & Clock Drift)
*Cần hoàn thành trước **Giai đoạn 1** (Bắt buộc).*

1. **Cài đặt VB-CABLE Virtual Audio Device (Miễn phí):**
   - Tải từ VB-Audio (`VBCABLE_Driver_Pack45.zip`), chạy `VBCABLE_Setup_x64.exe` bằng quyền Administrator rồi khởi động lại máy.
   - Mục đích kép:
     1. Kiểm thử Mode A (`-∞ dB` Zero-Bleed Virtual Sink) trong VexalDSP.
     2. Tạo đường nối loopback sạch để script đo chính xác **End-to-End Impulse Latency** tới đơn vị `0.1 ms`.
2. **Tạo thư mục Golden Audio Benchmark** trong repo:
   - `f:\Project Code\versatile_audio_super_resolution-main\temp_audio\golden_live_bench\`
   - Cần chuẩn bị đủ 2 loại file:
     - **File đo kỹ thuật (tự sinh bằng script Python ở bước chuẩn bị):**
       - `impulse_44100.wav` & `impulse_48000.wav` (xung Dirac chu kỳ 1 giây để đo chính xác độ trễ đầu cuối).
       - `sine_sweep_20_20k.wav` (kiểm tra pha & đáp tuyến tần số khi cộng tổng 4 stems ở `0 dB`).
     - **8–10 đoạn nhạc mẫu 30 giây (WAV 44.1/48 kHz):**
       - 2–3 đoạn **EDM / Bass Music** (kick + sub-bass 40–60 Hz + vocal chop).
       - 2–3 đoạn **Pop / Ballad** (vocal lộ rõ để soi hiện tượng bleed khi bật Karaoke).
       - 2 đoạn **Rock / Metal** (trống & guitar dày để soi transient).
       - 2 đoạn **Acoustic / Jazz** (kiểm tra metallic artifacts ở dải cao).
3. **Chuẩn bị thiết bị đầu ra test Clock Drift:**
   - Đã có: Loa/tai nghe `Realtek HD Audio` + tai nghe `Bluetooth` (test độ trôi xung nhịp & jitter).
   - Khuyến nghị thêm (nếu có): 1 USB DAC / Audio Interface hỗ trợ **ASIO** (test độ trễ output `3–5 ms` và linear volume ducking).

---

### Nhóm 5 — Chuẩn bị Công cụ Đóng gói & Phân phối
*Cần chuẩn bị trước **Giai đoạn 4**.*

1. **Inno Setup 6** (miễn phí) để đóng gói bộ cài Windows `< 80 MB`.
2. **Công cụ đo tài nguyên:** Windows Performance Recorder / PerfView (hoặc `dotnet-counters` + Task Manager) để xác nhận **0 GC Gen2 / < 250 MB RAM / < 35% CPU** khi chạy soak test 4 giờ.

---

## 3. Thứ Tự Ưu Tiên Thực Hiện Chuẩn Bị

| Mức ưu tiên | Công việc | Thời gian ước tính | Phục vụ giai đoạn |
| :---: | :--- | :---: | :--- |
| **P0 (Làm ngay)** | Cài **VB-CABLE** + tải **`Microsoft.ML.OnnxRuntime.DirectML`** DLL vào `native_core/vendor/onnxruntime/win-x64/` | 15 phút | GĐ 0 & GĐ 1 |
| **P0 (Làm ngay)** | Sinh file `impulse_*.wav`, `sine_sweep_*.wav` và gom 8–10 đoạn nhạc vào `temp_audio/golden_live_bench/` | 15 phút | GĐ 0 & GĐ 1 |
| **P1 (Trong tuần 1)** | Cài `fast-bss-eval`, `onnxconverter-common`, `onnxsim` vào Python + tải **MUSDB18-HQ** vào `C:\Datasets\musdb18hq` | 30–60 phút (chờ tải) | GĐ 2 |
| **P2 (Trước GĐ 2)** | Tạo `C:\Envs\stem_train_venv` (PyTorch 2.4+) + clone repo tham khảo `SCNet` / `Band-SCNet` / `HS-TasNet` | 20 phút | GĐ 2 |
| **P3 (Trước GĐ 4)** | Cài **Inno Setup 6** + chuẩn bị thiết bị test ASIO/Bluetooth | 15 phút | GĐ 3 & GĐ 4 |

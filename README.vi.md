# VexalDSP

🌐 [English](README.md) | **Tiếng Việt**

[![Platform](https://img.shields.io/badge/Nền%20tảng-Windows%2011%20x64-0078D6?style=flat-square&logo=windows)](https://github.com/KhannnnnAI/VexalDSP)
[![.NET](https://img.shields.io/badge/.NET-10%20%7C%20Avalonia%2012-8B5CF6?style=flat-square&logo=dotnet)](https://avaloniaui.net/)
[![Rust](https://img.shields.io/badge/Rust-AVX2%2BFMA%20%7C%20DirectML-F97316?style=flat-square&logo=rust)](https://www.rust-lang.org/)
[![Python](https://img.shields.io/badge/Python-3.9%20%7C%20FastAPI%20%7C%20CUDA%20%2B%20OpenVINO-22D3EE?style=flat-square&logo=python)](https://www.python.org/)
[![License](https://img.shields.io/badge/Giấy%20phép-MIT-10B981?style=flat-square)](LICENSE)

**Bộ công cụ Tri-Native AI Audio Super-Resolution (48 kHz), Mastering, Kiểm âm Club/Stage QC, Tách Live Stems Thời Gian Thực & Cửa sổ nổi MiniMeters chuyên nghiệp cho Windows.**

> Được xây dựng từ phiên bản sửa đổi và tái cấu trúc sâu của **[AudioSR (`haoheliu/versatile_audio_super_resolution`)](https://github.com/haoheliu/versatile_audio_super_resolution)**, phát triển thành trạm làm việc âm thanh hợp nhất (Workstation) cho Mastering, đo đạc và DSP thời gian thực trên Windows.
>
> 📖 **Tài liệu hướng dẫn sử dụng chi tiết (từng Tab, phím tắt & quy trình chuẩn)**: xem tại **[`docs/USER_GUIDE.md`](docs/USER_GUIDE.md)**

---

## Kiến Trúc Tổng Quan (Tri-Native Architecture)

VexalDSP tách biệt rõ giao diện người dùng, lõi DSP độ trễ siêu thấp và tầng suy luận AI trên ba lớp native giao tiếp trực tiếp không sao chép thừa:

```mermaid
flowchart LR
    UI["desktop_app/\nC# .NET 10 + Avalonia 12\nStudio Console & Cửa sổ nổi MiniMeters Dock\nWASAPI / ASIO / Dual-Out / Per-Process Loopback"]
    RUST["native_core/\nRust AVX2+FMA + DirectML\naudiosr_ffi.dll & audiosr_native.pyd\n65K FFT • EBU R128 • Mastering • Club Sim • Live Stems"]
    PY["ai_sidecar/\nPython 3.9 FastAPI + WebSockets\nAudioSR 48 kHz • Hybrid Fusion • UVR HTDemucs / MDX\nDual-GPU (NVIDIA CUDA + Intel iGPU OpenVINO)"]

    UI <-->|"C-ABI P/Invoke (Zero-GC)"| RUST
    UI <-->|"HTTP nội bộ + WebSockets (Zero-Copy Path)"| PY
    PY <-->|"PyO3 Native Extension"| RUST
```

---

## Các Phân Hệ Cốt Lõi (Core Modules)

| Không gian / Tính năng | Chức năng chính |
| :--- | :--- |
| **MASTERING** | Nâng cấp phổ AudioSR 48 kHz + chuỗi EDM/Club Mastering hoàn chỉnh, so sánh A/B/C đồng bộ mẫu, nghe thử chuỗi Rust DSP trực tiếp (`< 5 ms`). |
| **HYBRID** | Ghép phổ lai (Dual-Deck Visual-Audio Fusion): giữ trọn độ chắc dải thấp/trung của bản gốc HQ và hòa trộn chính xác SFX/dải cao tái tạo (`16–24 kHz`). |
| **PHASE 2** | Bàn Mastering FIR độc lập với hệ thống Genre Profile, 4× True Peak Limiter, Sub-Mono Mid/Side, và Auto-Trim đuôi tĩnh an toàn cho DJ Extended Mix. |
| **TEST (Lab 6-in-1 + LIVE STEMS)** | Hệ thống đo OLED 60 FPS (**65K FFT Multiband Spectrum**, **Linear 0–24 kHz Spectrogram** kèm thanh đo tần số/nốt nhạc kiểu MiniMeters + click ghim, **Multiband Waveform**, **ITU-R BS.1770-4 LUFS**, **Phase Wheel 10 vòng chuẩn Audition**, **Oscilloscope**) cho cả file cục bộ và **Windows Live System Audio**. Tích hợp **Tách Live Stems Realtime** (`Vocals / Drums / Bass / Other` với lõi Rust DirectML `< 60–148 ms` + cô lập Per-Process Loopback theo từng app). |
| **MINI BAR (MiniMeters Dock Mode)** | Cửa sổ nổi `Always-on-Top` chuyển đổi 1 chạm (`Ctrl+Shift+M`) với 6 vị trí ghim góc/cạnh màn hình, tự hít mép, thanh chia `GridSplitter` kéo chỉnh độ rộng từng đồng hồ, chế độ widget 1 mục ở góc (`Phase Wheel`, `Spectrum`, `Waveform`...), thanh điều khiển tàng hình khi hover và bảng tùy chỉnh **`⚙`** riêng cho từng module. |
| **STAGE TEST** | Giả lập âm học chuẩn hóa **Studio / Stage / Club** (tích chập IR thời gian thực, PA limiter, chế độ soi Mono/Sub/Harshness, Blind Test X/Y, Loudness Match ±0.1 LUFS, Drop Loop 16s và Club QC). |
| **SAMPLES** | Tách Stem chất lượng phòng thu (**HTDemucs v4** & **MDX-Net HQ3 ONNX**) phát Progressive sau ~2 giây, Mixer nhiều làn Rust 0 ms không lụp bụp, cắt vòng lặp A-B theo BPM (`2B / 4B / 8B`), cắt One-Shot, xuất WAV/FLAC và đẩy 1 chạm sang tab **MASTERING**. |
| **CONSOLE** | Giám sát trực tiếp Python Sidecar, thông số Dual-GPU (RTX CUDA + Intel iGPU OpenVINO), xả VRAM tức thì và xem luồng log thời gian thực. |

---

## Cấu Trúc Thư Mục Dự Án

```text
VexalDSP/
├── desktop_app/                          # Ứng dụng Desktop C# / .NET 10 / Avalonia 12
│   ├── AudioSR.Studio.sln
│   └── AudioSR.Studio/
│       ├── Controls/                     # Các bộ đồng hồ OLED 60 FPS & MiniMeters scopes
│       ├── Interop/                      # Rust FFI P/Invoke & Windows JobObject
│       ├── Models/                       # DTOs, AudioAnalysisFrame, MiniBarSettings
│       ├── Services/                     # WASAPI/ASIO, Loopback, Sidecar, Live Stems
│       ├── Styles/                       # Hệ thống token & giao diện DAW tối giản
│       ├── ViewModels/                   # MVVM ViewModels (bao gồm MiniBarViewModel)
│       └── Views/                        # Các Tab Studio & MiniMetersDockWindow
│
├── native_core/                          # Lõi Rust SIMD DSP & Suy luận DirectML hợp nhất
│   ├── Cargo.toml
│   ├── crates/
│   │   ├── audiosr-dsp-core/             # FFT, EBU R128, Mastering, Club Sim, StemMixerEngine
│   │   ├── audiosr-live-stems/           # Động cơ tách Live Stems ONNX/DirectML độ trễ thấp
│   │   ├── audiosr-ffi/                  # Thư viện C-ABI (audiosr_ffi.dll) cho C#
│   │   └── audiosr-py/                   # Extension PyO3 (audiosr_native.pyd) cho Python
│   └── vendor/onnxruntime/win-x64/       # Thông tin phiên bản ONNX Runtime / DirectML
│
├── ai_sidecar/                           # Python AI/DSP Sidecar (tái cấu trúc từ AudioSR)
│   ├── server.py                         # Điểm vào FastAPI + WebSocket Dual-GPU Sidecar
│   ├── app.py                            # Quản lý vòng đời model & xả VRAM
│   ├── inference.py                      # Pipeline suy luận AudioSR 48 kHz
│   ├── hybrid_fusion.py                  # Động cơ ghép phổ Hybrid Fusion
│   ├── edm_postprocess.py                # Hậu kỳ Mastering theo thể loại
│   ├── genre_profiles.py                 # Bộ preset DSP theo thể loại nhạc
│   ├── club_qc_analyzer.py               # Bộ phân tích chuẩn âm học Club / Stage QC
│   ├── audio_inspector.py                # Phân tích ngưỡng cắt phổ & đo BPM
│   ├── stem_models.py                    # Trình chạy GPU UVR HTDemucs & MDX-Net ONNX
│   ├── stem_separator.py                 # Tách stem Progressive & cắt sample
│   ├── live_stem_worker.py               # Worker Live Stems GPU (Legacy Python)
│   ├── audiosr/                          # Lõi AudioSR Latent Diffusion + Intel OpenVINO iGPU
│   ├── requirements.txt
│   ├── LICENSE                           # Giấy phép MIT gốc của AudioSR
│   └── UPSTREAM_README.md                # Tài liệu README gốc của dự án AudioSR
│
├── assets/                               # Tài nguyên âm học khi chạy
│   └── ir/                               # Bộ Impulse Responses (Studio / Stage / Club) + presets.json
│
├── docs/                                 # Toàn bộ tài liệu hướng dẫn, kiến trúc & thiết kế
│   ├── USER_GUIDE.md                     # Hướng dẫn sử dụng chi tiết (Tiếng Việt)
│   ├── architecture/                     # Tài liệu kỹ thuật, mô hình AudioSR EDM & tối ưu độ trễ
│   ├── design/                           # Design system & mockup giao diện
│   └── plans/                            # Lộ trình triển khai từng giai đoạn
│
├── scripts/                              # Công cụ Build, Đóng gói & Huấn luyện model
│   ├── build_all.ps1                     # Build 1 chạm toàn bộ Tri-Native (Rust -> Python -> C#)
│   ├── generate_club_stage_irs.py        # Script tạo bộ Impulse Response
│   ├── package_installer.iss             # Script đóng gói bộ cài Windows (Inno Setup 6)
│   └── realtime_stem_model/              # Bộ huấn luyện chưng cất Band-SCNet & xuất ONNX
│
├── Launch_VexalDSP.bat                   # Tự động build (nếu cần) & khởi chạy VexalDSP
├── Launch_StemTrainer_UI.bat             # Khởi chạy giao diện huấn luyện Causal Stem Trainer
├── LICENSE                               # Giấy phép MIT gốc của dự án
├── README.md                             # Tài liệu giới thiệu (Tiếng Anh)
└── README.vi.md                          # Tài liệu giới thiệu (Tiếng Việt)
```

---

## Yêu Cầu Hệ Thống & Cài Đặt Nhanh (Windows 11)

1. **Bộ công cụ cần có**:
   - [.NET 10 SDK](https://dotnet.microsoft.com/)
   - [Rust / Cargo](https://rustup.rs/) (toolchain MSVC)
   - Python 3.9 (64-bit) + GPU NVIDIA hỗ trợ CUDA 11.8 (khuyến nghị RTX 3060 / 4060 trở lên, VRAM ≥ 8 GB)

2. **Tải mã nguồn & cài đặt môi trường ảo Python**:
   ```powershell
   git clone https://github.com/KhannnnnAI/VexalDSP.git
   cd VexalDSP
   python -m venv venv
   .\venv\Scripts\pip.exe install -r ai_sidecar\requirements.txt
   ```

3. **Tùy chọn — Model tách Stem UVR & Live Stems Native**:
   - Tự động nhận diện model của [Ultimate Vocal Remover 5](https://github.com/Anjok07/ultimatevocalremovergui) tại `%LOCALAPPDATA%\Programs\Ultimate Vocal Remover\models` (hoặc đặt biến môi trường `UVR_MODELS_ROOT`):
     - `Demucs_Models/v3_v4_repo/955717e8-8726e21a.th` (HTDemucs v4 4-stem)
     - `MDX_Net_Models/UVR-MDX-NET-Inst_HQ_3.onnx` (MDX-Net Inst HQ3)
   - Để dùng lõi Rust DirectML Native Live Stems, đặt `onnxruntime.dll` / `DirectML.dll` (đúng phiên bản ghi trong `native_core/vendor/onnxruntime/win-x64/VERSION.txt`) vào `native_core/vendor/onnxruntime/win-x64/` và file trọng số `.onnx` vào `assets/models/live_stems/`.
   - Để cô lập tiếng gốc tuyệt đối `-∞ dB` khi chạy Live Stems, có thể cài thêm [VB-CABLE](https://vb-audio.com/Cable/) (tự nhận diện); nếu không cài, cơ chế Zero-Driver Deep Sub-Audible Lock (`<= -110 dB`) sẽ tự kích hoạt mặc định.

4. **Build & Khởi chạy**:
   ```powershell
   .\scripts\build_all.ps1
   .\Launch_VexalDSP.bat
   ```

---

## Nguồn Gốc Dự Án, Phần Chỉnh Sửa & Ghi Nhận (Credits)

### AudioSR (`ai_sidecar/`, gốc từ `versatile_audio_super_resolution-main`)
Phân hệ `ai_sidecar/` trong dự án này kế thừa từ mã nguồn chính thức của **AudioSR: Versatile Audio Super-Resolution at Scale**, và đã được **chỉnh sửa, mở rộng và tái cấu trúc toàn diện** cho VexalDSP:

- **Kho mã nguồn gốc**: [https://github.com/haoheliu/versatile_audio_super_resolution](https://github.com/haoheliu/versatile_audio_super_resolution)
- **Nhóm tác giả gốc**: Haohe Liu, Ke Chen, Qiao Tian, Wenwu Wang, Mark D. Plumbley
- **Bài báo & Trang dự án**: [arXiv:2309.07314](https://arxiv.org/abs/2309.07314) · [audioldm.github.io/audiosr](https://audioldm.github.io/audiosr)
- **Giấy phép gốc**: MIT License (được lưu giữ nguyên bản tại [`ai_sidecar/LICENSE`](ai_sidecar/LICENSE))

**Tóm tắt các điểm sửa đổi & tái cấu trúc trong VexalDSP**:
- Đổi tên và tổ chức lại `versatile_audio_super_resolution-main/` thành [`ai_sidecar/`](ai_sidecar/), lược bỏ các script demo Replicate/CLI thừa nhưng vẫn lưu giữ đầy đủ `LICENSE` và tài liệu gốc (`UPSTREAM_README.md`).
- Tái kiến trúc tầng suy luận thành **FastAPI + WebSocket Dual-GPU Sidecar** chạy cục bộ (`server.py`), bổ sung cơ chế điều phối song song NVIDIA CUDA + Intel iGPU OpenVINO và giải phóng VRAM chủ động.
- Mở rộng thêm **Hybrid Spectral Fusion**, chuỗi Mastering theo thể loại EDM/Club, kiểm chuẩn âm học **Club/Stage QC**, tách Stem Progressive / cắt Sample Pack, và kết nối trực tiếp lõi Rust PyO3 (`audiosr_native.pyd`).
- Xây dựng mới hoàn toàn giao diện **C# Avalonia 12 Studio**, chế độ cửa sổ nổi **MiniMeters Dock Mode (`MINI BAR`)** và lõi **Rust AVX2+FMA / DirectML** (`desktop_app/` và `native_core/`).

### Trích dẫn học thuật (Citation)
Nếu bạn sử dụng động cơ AudioSR từ kho mã nguồn này, vui lòng trích dẫn bài báo gốc:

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

### Các dự án mã nguồn mở khác được sử dụng / tương thích
- Tương thích hệ sinh thái model của [Ultimate Vocal Remover 5 (UVR)](https://github.com/Anjok07/ultimatevocalremovergui) (HTDemucs v4 & MDX-Net HQ3).
- Giao diện Desktop và tầng âm thanh Windows xây dựng trên [Avalonia UI](https://avaloniaui.net/) và [NAudio](https://github.com/naudio/NAudio).

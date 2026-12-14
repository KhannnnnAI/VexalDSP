# Plan 02 — Kế Hoạch Kiểm Tra & Xác Nhận Đã Đủ Điều Kiện Chưa (Pre-Flight Readiness Gate)

> **Vai trò:** Đây là **Plan 2/3** — bộ kiểm định **Go / No-Go** để xác nhận toàn bộ điều kiện từ **[Plan 01 — Chuẩn bị](file:///f:/Project%20Code/versatile_audio_super_resolution-main/plan/01_plan_chuan_bi_realtime_stem_100ms.md)** đã thực sự đầy đủ và chạy ổn định trước khi bắt tay vào triển khai **[Plan 03 — Thực thi toàn bộ](file:///f:/Project%20Code/versatile_audio_super_resolution-main/plan/03_plan_thuc_thi_toan_bo_realtime_stem_100ms.md)**.

---

## 1. Quy Tắc Cổng Kiểm Định (Gate Rules)

Để không bị chặn tiến độ một cách không cần thiết, toàn bộ các hạng mục kiểm tra được chia thành **3 cổng độc lập**:

- **GATE A (Bắt buộc PASS 100% trước khi code Giai đoạn 0 & 1):** OS, Phần cứng, `.NET 10`, `Rust/Cargo`, `Native ONNX Runtime DirectML DLL`, `VB-CABLE`, `Golden Impulse/Audio Bench`.
- **GATE B (Bắt buộc PASS 100% trước khi code Giai đoạn 2 — AI Model):** Python Export/Eval packages, Smoke test `torch.onnx.export` Stateful, `MUSDB18-HQ` đầy đủ 150 bài, Teacher Models UVR load được, DirectML GPU/iGPU chạy inference thông suốt.
- **GATE C (Bắt buộc PASS 100% trước Giai đoạn 4 — Đóng gói):** `Inno Setup`, bộ đo RAM/GC/CPU (`dotnet-counters` / PerfView), thiết bị test Clock Drift (Realtek + Bluetooth / ASIO).

---

## 2. Danh Sách 6 Hạng Mục Kiểm Định Chi Tiết

### Kiểm tra 1 — OS, Phần cứng & Không gian lưu trữ (`GATE A`)

| Mã | Nội dung kiểm tra | Tiêu chí PASS | Mức độ |
| :--- | :--- | :--- | :---: |
| `CHK-1.1` | Windows OS Build | `Build >= 20348` (hỗ trợ `AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS`) | BLOCKER |
| `CHK-1.2` | GPU hỗ trợ DirectML | Có ít nhất 1 GPU hỗ trợ DirectX 12 (`RTX 4060` và/hoặc `Intel UHD`) | BLOCKER |
| `CHK-1.3` | Ổ đĩa chứa Code & Build (`F:`) | Trống tối thiểu **`>= 15 GB`** (cho Rust `target/` & `.NET bin/`) | BLOCKER |
| `CHK-1.4` | Ổ đĩa chứa Dataset (`C:`) | Trống tối thiểu **`>= 60 GB`** (30 GB MUSDB18-HQ + 30 GB distill/checkpoints) | BLOCKER (GĐ 2) |

---

### Kiểm tra 2 — Toolchains Build Native & Desktop (`GATE A`)

| Mã | Nội dung kiểm tra | Lệnh xác minh | Tiêu chí PASS |
| :--- | :--- | :--- | :--- |
| `CHK-2.1` | .NET SDK 10 | `dotnet --version` | `>= 10.0.x` |
| `CHK-2.2` | Rust & Cargo | `rustc --version; cargo --version` | `>= 1.80.0` |
| `CHK-2.3` | Build hiện tại của `native_core` | `cargo check --manifest-path native_core/Cargo.toml` | Exit code `0`, không lỗi biên dịch |
| `CHK-2.4` | Build hiện tại của `VexalDSP` | `dotnet build desktop_app/AudioSR.Studio/AudioSR.Studio.csproj` | Exit code `0`, `0 Errors` |

---

### Kiểm tra 3 — Native ONNX Runtime DirectML & Smoke Test (`GATE A`)

| Mã | Nội dung kiểm tra | Tiêu chí PASS | Mức độ |
| :--- | :--- | :--- | :---: |
| `CHK-3.1` | Tồn tại `onnxruntime.dll` | Có file tại `native_core/vendor/onnxruntime/win-x64/onnxruntime.dll` | BLOCKER |
| `CHK-3.2` | Tồn tại `DirectML.dll` | Có file tại `native_core/vendor/onnxruntime/win-x64/DirectML.dll` (hoặc bản System32 tương thích) | BLOCKER |
| `CHK-3.3` | Khớp phiên bản ABI với `ort` | Phiên bản DLL >= phiên bản tối thiểu của crate `ort` được chọn | BLOCKER |
| `CHK-3.4` | DirectML Smoke Test (GPU & iGPU) | Nạp 1 graph ONNX dummy (`Conv + GRU + State`) chạy được trên cả Adapter 0 (RTX 4060) và Adapter 1 (Intel UHD) với `T_inf < 5 ms` | BLOCKER (cuối GĐ 0) |

---

### Kiểm tra 4 — Audio QA Test Bench (`GATE A`)

| Mã | Nội dung kiểm tra | Tiêu chí PASS | Mức độ |
| :--- | :--- | :--- | :---: |
| `CHK-4.1` | Driver VB-CABLE hoạt động | WASAPI liệt kê đủ cả `CABLE Input` (Render) và `CABLE Output` (Capture) | BLOCKER |
| `CHK-4.2` | File đo độ trễ chuẩn | Tồn tại `temp_audio/golden_live_bench/impulse_44100.wav` và `impulse_48000.wav` | BLOCKER |
| `CHK-4.3` | Bộ nhạc kiểm định Golden Bench | Có tối thiểu 5–10 đoạn WAV 30s đủ thể loại (EDM, Pop Vocal, Rock, Acoustic) trong `temp_audio/golden_live_bench/` | RECOMMENDED |
| `CHK-4.4` | Thiết bị test Clock Drift | Có tối thiểu 2 endpoint khác clock nguồn (vd. Realtek + Bluetooth hoặc USB DAC) | RECOMMENDED |

---

### Kiểm tra 5 — Môi trường Python Export, Eval & Quantization (`GATE B`)

| Mã | Nội dung kiểm tra | Tiêu chí PASS | Mức độ |
| :--- | :--- | :--- | :---: |
| `CHK-5.1` | PyTorch CUDA hoạt động | `torch.cuda.is_available() == True`, cấp phát tensor trên `RTX 4060` thành công | BLOCKER (GĐ 2) |
| `CHK-5.2` | Export ONNX & Simplify | Import thành công `onnx`, `onnxsim`, `onnxconverter_common` | BLOCKER (GĐ 2) |
| `CHK-5.3` | Thư viện đo SDR | Import thành công `fast_bss_eval` hoặc `museval` | BLOCKER (GĐ 2) |
| `CHK-5.4` | Smoke test Export Stateful ONNX | Export thành công 1 module PyTorch nhận `(spec, state_in)` → trả `(mask, state_out)` với `opset=17`, kiểm chứng sai số PyTorch vs ONNX `< 1e-4` | BLOCKER (GĐ 2) |

---

### Kiểm tra 6 — Dữ liệu Huấn luyện & Teacher Models (`GATE B`) + Đóng gói (`GATE C`)

| Mã | Nội dung kiểm tra | Tiêu chí PASS | Cổng |
| :--- | :--- | :--- | :---: |
| `CHK-6.1` | Teacher Models sẵn sàng | Phát hiện file `HTDemucs v4` (`.th`) trong thư mục UVR Models | `GATE B` |
| `CHK-6.2` | MUSDB18-HQ đầy đủ | `C:\Datasets\musdb18hq\train` có `100` thư mục, `test` có `50` thư mục; kiểm tra ngẫu nhiên mỗi bài đủ 5 file WAV (`mixture`, `vocals`, `drums`, `bass`, `other`) | `GATE B` |
| `CHK-6.3` | Mã nguồn kiến trúc tham chiếu | Có code tham chiếu `SCNet` / `Band-SCNet` / `HS-TasNet` tại `C:\Datasets\ref_repos\` | `GATE B` |
| `CHK-6.4` | Inno Setup (`ISCC.exe`) | Tìm thấy `ISCC.exe` để build gói cài `< 80 MB` | `GATE C` |

---

## 3. Script PowerShell Kiểm Tra Tự Động (Chạy 1 Lệnh Ra Báo Cáo PASS/FAIL)

Khi đã chuẩn bị xong theo Plan 01, chạy đoạn kiểm tra sau trong PowerShell để ra bảng kết quả tức thì:

```powershell
$root = "f:\Project Code\versatile_audio_super_resolution-main"
$venvPy = "$root\venv\Scripts\python.exe"
$results = @()

function Add-Check($Gate, $Id, $Name, $Pass, $Detail) {
    $script:results += [PSCustomObject]@{
        Gate   = $Gate
        Id     = $Id
        Item   = $Name
        Status = if ($Pass) { "PASS" } else { "FAIL" }
        Detail = $Detail
    }
}

# GATE A: OS, Disk, SDKs, ORT DLL, Audio Bench
$build = [int](Get-ItemProperty "HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion").CurrentBuild
Add-Check "GATE-A" "CHK-1.1" "Windows Build >= 20348" ($build -ge 20348) "Build $build"

$freeF = [math]::Round((Get-PSDrive F).Free / 1GB, 1)
$freeC = [math]::Round((Get-PSDrive C).Free / 1GB, 1)
Add-Check "GATE-A" "CHK-1.3" "Disk F >= 15 GB" ($freeF -ge 15) "$freeF GB free"
Add-Check "GATE-B" "CHK-1.4" "Disk C >= 60 GB" ($freeC -ge 60) "$freeC GB free"

$dotnetVer = (dotnet --version 2>$null)
Add-Check "GATE-A" "CHK-2.1" ".NET SDK >= 10" ($dotnetVer -like "10.*") "$dotnetVer"

$rustcVer = (rustc --version 2>$null)
Add-Check "GATE-A" "CHK-2.2" "Rust Toolchain" ([bool]$rustcVer) "$rustcVer"

$ortDll = "$root\native_core\vendor\onnxruntime\win-x64\onnxruntime.dll"
$dmlDll = "$root\native_core\vendor\onnxruntime\win-x64\DirectML.dll"
Add-Check "GATE-A" "CHK-3.1" "Native onnxruntime.dll" (Test-Path $ortDll) $ortDll
Add-Check "GATE-A" "CHK-3.2" "Native DirectML.dll" ((Test-Path $dmlDll) -or (Test-Path "$env:WINDIR\System32\DirectML.dll")) "Vendor/System32"

$hasVbCable = [bool](Get-CimInstance Win32_SoundDevice | Where-Object { $_.Name -match "VB-Audio|CABLE" })
Add-Check "GATE-A" "CHK-4.1" "VB-CABLE Installed" $hasVbCable "Check Sound Devices"

$imp44 = "$root\temp_audio\golden_live_bench\impulse_44100.wav"
Add-Check "GATE-A" "CHK-4.2" "Impulse Test WAV" (Test-Path $imp44) $imp44

# GATE B: Python & Dataset & Teacher Models
if (Test-Path $venvPy) {
    $pyCheck = & $venvPy -c "
import importlib, torch
mods = ['onnx', 'onnxsim', 'onnxconverter_common']
ok_mods = [m for m in mods if importlib.util.find_spec(m)]
sdr_ok = any(importlib.util.find_spec(m) for m in ['fast_bss_eval', 'museval'])
print(f'{torch.cuda.is_available()}|{len(ok_mods)==len(mods)}|{sdr_ok}|missing={[m for m in mods if m not in ok_mods]}')
"
    $parts = $pyCheck -split '\|'
    Add-Check "GATE-B" "CHK-5.1" "PyTorch CUDA" ($parts[0] -eq "True") $parts[0]
    Add-Check "GATE-B" "CHK-5.2" "ONNX Export Tools" ($parts[1] -eq "True") $parts[3]
    Add-Check "GATE-B" "CHK-5.3" "SDR Eval (fast_bss_eval/museval)" ($parts[2] -eq "True") "Installed=$($parts[2])"
}

$uvrDir = "C:\Users\AI\AppData\Local\Programs\Ultimate Vocal Remover\models"
Add-Check "GATE-B" "CHK-6.1" "UVR Teacher Models" (Test-Path $uvrDir) $uvrDir

$musTrain = (Get-ChildItem "C:\Datasets\musdb18hq\train" -Directory -ErrorAction SilentlyContinue).Count
$musTest  = (Get-ChildItem "C:\Datasets\musdb18hq\test"  -Directory -ErrorAction SilentlyContinue).Count
Add-Check "GATE-B" "CHK-6.2" "MUSDB18-HQ (100/50)" ($musTrain -ge 100 -and $musTest -ge 50) "train=$musTrain, test=$musTest"

# GATE C: Packaging
$inno = Test-Path "C:\Program Files (x86)\Inno Setup 6\ISCC.exe"
Add-Check "GATE-C" "CHK-6.4" "Inno Setup 6" $inno "Installer compiler"

$results | Format-Table -AutoSize
```

---

## 4. Bảng Chốt Trạng Thái Trước Khi Qua Plan 03

| Cổng | Trạng thái hiện tại (trước chuẩn bị) | Điều kiện mở khóa Plan 03 |
| :--- | :---: | :--- |
| **`GATE A`** (Bắt đầu GĐ 0 & 1) | 🟡 **CHƯA ĐỦ** (thiếu `onnxruntime.dll` DirectML, `VB-CABLE`, `impulse_44100.wav`) | Hoàn thành 3 mục P0 trong Plan 01 → tất cả dòng `GATE-A` đều `PASS` |
| **`GATE B`** (Bắt đầu GĐ 2 — AI) | 🟡 **CHƯA ĐỦ** (thiếu `fast-bss-eval`, `onnxconverter-common`, `onnxsim`, `MUSDB18-HQ`) | Hoàn thành mục P1 & P2 trong Plan 01 → tất cả dòng `GATE-B` đều `PASS` |
| **`GATE C`** (Bắt đầu GĐ 4 — Đóng gói) | 🟡 **CHƯA ĐỦ** (chưa cài `Inno Setup 6`) | Hoàn thành mục P3 trước tuần 5 |

> **Mẹo triển khai nhanh:** Bạn **chỉ cần vượt qua `GATE A` (~30 phút)** là có thể bắt đầu code ngay Giai đoạn 0 & Giai đoạn 1 trong **[Plan 03](file:///f:/Project%20Code/versatile_audio_super_resolution-main/plan/03_plan_thuc_thi_toan_bo_realtime_stem_100ms.md)**, trong lúc đó tải `MUSDB18-HQ` ở nền cho `GATE B`.

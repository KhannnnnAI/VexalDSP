# Hướng Dẫn Sử Dụng Chi Tiết — VexalDSP Studio

Tài liệu này hướng dẫn đầy đủ từ cài đặt, vận hành **7 không gian làm việc (Workspace Tabs)**, cấu hình âm thanh kiểu DJ (**WASAPI / ASIO / Dual-Out**), tách **Live Stems thời gian thực**, cho đến chế độ cửa sổ nổi **MiniMeters Dock Mode (`MINI BAR`)** và các quy trình mastering chuẩn Club/Stage.

---

## Mục Lục
1. [Cài đặt & Khởi chạy nhanh](#1-cài-đặt--khởi-chạy-nhanh)
2. [Tổng quan giao diện chính & Thanh điều khiển DAW](#2-tổng-quan-giao-diện-chính--thanh-điều-khiển-daw)
3. [Định tuyến âm thanh kiểu DJ (AUDIO OUT)](#3-định-tuyến-âm-thanh-kiểu-dj-audio-out)
4. [Hướng dẫn từng Tab làm việc (7 Modules)](#4-hướng-dẫn-từng-tab-làm-việc-7-modules)
   - [4.1. Tab MASTERING (AudioSR 48 kHz + Mastering)](#41-tab-mastering-audiosr-48-khz--mastering)
   - [4.2. Tab HYBRID (Dual-Deck Visual-Audio Fusion)](#42-tab-hybrid-dual-deck-visual-audio-fusion)
   - [4.3. Tab PHASE 2 (Standalone FIR Mastering)](#43-tab-phase-2-standalone-fir-mastering)
   - [4.4. Tab TEST (Phòng Lab đo 6-in-1 + Live System Audio + Live Stems)](#44-tab-test-phòng-lab-đo-6-in-1--live-system-audio--live-stems)
   - [4.5. Tab STAGE TEST (Kiểm âm Studio • Stage • Club)](#45-tab-stage-test-kiểm-âm-studio--stage--club)
   - [4.6. Tab SAMPLES (Tách Stem Studio & Cắt Sample Pack)](#46-tab-samples-tách-stem-studio--cắt-sample-pack)
   - [4.7. Tab CONSOLE (Giám sát Dual-GPU, VRAM & Sidecar)](#47-tab-console-giám-sát-dual-gpu-vram--sidecar)
5. [Chế độ Cửa sổ nổi MiniMeters (`MINI BAR`)](#5-chế-độ-cửa-sổ-nổi-minimeters-mini-bar)
6. [Bảng phím tắt & Thao tác chuột nhanh](#6-bảng-phím-tắt--thao-tác-chuột-nhanh)
7. [3 Quy trình làm việc chuẩn (Workflow mẫu)](#7-3-quy-trình-làm-việc-chuẩn-workflow-mẫu)
8. [Xử lý sự cố thường gặp (Troubleshooting)](#8-xử-lý-sự-cố-thường-gặp-troubleshooting)

---

## 1. Cài đặt & Khởi chạy nhanh

### Yêu cầu hệ thống
- **Hệ điều hành**: Windows 11 64-bit (Build ≥ 20348 để hỗ trợ đầy đủ Per-Process / Process-Exclude WASAPI Loopback).
- **Công cụ build** (nếu tự biên dịch từ mã nguồn): `.NET 10 SDK`, `Rust / Cargo (MSVC)`, `Python 3.9 (64-bit)`.
- **Phần cứng khuyến nghị**: GPU NVIDIA hỗ trợ CUDA (RTX 3060 / 4060 trở lên, VRAM ≥ 8 GB); máy có thêm Intel iGPU sẽ tự động kích hoạt chế độ **Dual-GPU OpenVINO** tăng tốc AudioSR.

### Các bước thiết lập lần đầu
1. Tạo môi trường ảo Python và cài thư viện cho AI Sidecar:
   ```powershell
   python -m venv venv
   .\venv\Scripts\pip.exe install -r ai_sidecar\requirements.txt
   ```
2. Build toàn bộ 3 lớp (Rust FFI + Rust Python Extension + C# Avalonia Release):
   ```powershell
   .\scripts\build_all.ps1
   ```
3. Khởi chạy phần mềm bằng một cú nhấp chuột:
   ```powershell
   .\Launch_VexalDSP.bat
   ```
   > **Lưu ý**: Khi khởi động, phần mềm sẽ tự động bật **Python AI/DSP Sidecar** ở nền. Quan sát góc dưới-trái thanh trạng thái: khi hiện chấm xanh `ONLINE :<port>` là toàn bộ AI & DSP đã sẵn sàng.

---

## 2. Tổng quan giao diện chính & Thanh điều khiển DAW

Giao diện chính của VexalDSP được thiết kế theo chuẩn console phòng thu với **4 khu vực cố định**:

### A. Thanh tiêu đề Tầng 1 (Topbar Header)
- **Bên trái**: Logo `VEXALDSP` và 7 nút chuyển tab: `MASTERING`, `HYBRID`, `PHASE 2`, `TEST`, `STAGE TEST`, `SAMPLES`, `CONSOLE`.
- **Khoảng trống giữa**: Kéo giữ chuột để di chuyển cửa sổ; double-click để phóng to / thu nhỏ.
- **Bên phải**:
  - **Cụm Telemetry GPU/VRAM**: Hiển thị tên GPU đang chạy và mức VRAM sử dụng (`Allocated / Total MB`).
  - **Nút hình cây chổi (`Clear VRAM`)**: Giải phóng VRAM GPU an toàn về RAM hệ thống ngay lập tức khi cần nhường GPU cho DAW/ứng dụng khác.
  - **Nút thư mục (`Open Output`)**: Mở nhanh thư mục chứa các file WAV đã xuất.
  - **Nút `MINI BAR`**: Chuyển sang **Cửa sổ nổi MiniMeters** ghim ở góc/cạnh màn hình (phím tắt `Ctrl+Shift+M`).
  - **Cụm nút cửa sổ**: Thu nhỏ (`-`), Phóng to (`□`), Đóng Studio (`×` — tự động tắt Sidecar và giải phóng sạch VRAM).

### B. Thanh Transport & Kiểm âm Tầng 2
- **Play/Pause & Stop**: Điều khiển phát nhạc chung cho toàn Studio. Khi đang ở chế độ `LIVE SYSTEM AUDIO`, nút Play/Pause đóng vai trò **Freeze/Unfreeze** đồng hồ đo, nút Stop sẽ **Reset LUFS/Clip & đồng hồ đếm thời gian**.
- **Màn hình OLED Timecode & BPM**: Hiển thị thời gian chính xác tới mili-giây (`00:00.000`) và nhịp `BPM` đo được.
- **Ma trận so sánh đồng bộ mẫu (`A: ORIG` | `B: 48K` | `C: MASTER`)**:
  - Cho phép chuyển tức thì không trễ giữa **A (Bản gốc)**, **B (Bản sau AudioSR 48 kHz)** và **C (Bản Master hoàn chỉnh)** tại cùng một vị trí phát.
- **Cụm bộ lọc kiểm âm phẫu thuật (Monitor Filters)**:
  - `FULL`: Nghe toàn dải bình thường.
  - `>10K`: Chỉ nghe dải trên 10 kHz để soi độ sáng, hi-hat và độ chói (harshness).
  - `>16K`: Chỉ nghe dải siêu cao 16–24 kHz để kiểm tra độ sạch của AI phục hồi.
  - `16K→4K`: Dịch tần số dải 16–22 kHz xuống vùng 4–10 kHz giúp tai người nghe rõ artifact siêu cao trên mọi loa/tai nghe.
  - **`LIVE DSP`**: Bật nghe thử chuỗi mastering Rust thời gian thực (`< 5 ms` độ trễ: High LPF + De-Harsh + Sub-Mono 110 Hz + Soft-Clip) trước khi render.

### C. Thanh Master Out Dock (Phía dưới) & Thanh Trạng thái
- **Master Meter Bridge**: Hiển thị đồng thời thanh LED Peak/RMS L-R (`-60..0 dBFS`), chữ số LUFS chính xác 2 chữ số thập phân, đèn báo `CLIP` (**click trực tiếp lên chữ CLIP để xóa chốt đỏ**), và **Broadcast Phase Meter** (`-1.0 .. 0.0 .. +1.0`).
- **Master Fader**: Thanh kéo âm lượng kiểm âm chính (`0–100%`).
- **Kéo thả toàn cục (Global Drag & Drop)**: Kéo file âm thanh (`.wav`, `.flac`, `.mp3`, `.m4a`...) thả vào **bất kỳ đâu trên cửa sổ** để nạp nhanh theo tab đang mở (`MASTERING`, `TEST`, `STAGE TEST`, hoặc `SAMPLES`).
- **Nút `iGPU` ở góc dưới-phải**: Click để làm tươi lại context Intel UHD iGPU (OpenVINO) nếu bạn vừa cắm/rút màn hình ngoài.

---

## 3. Định tuyến âm thanh kiểu DJ (`AUDIO OUT`)

Bấm nút **`AUDIO OUT`** ở góc phải Tầng 2 để mở bảng cấu hình âm thanh chuẩn phần mềm DJ (Rekordbox / Traktor):

1. **Audio Driver / Engine Mode**:
   - `WASAPI SHARED`: Mặc định Windows, tương thích mọi thiết bị, chia sẻ âm thanh với ứng dụng khác.
   - `WASAPI EXCLUSIVE`: Chế độ độc quyền Bit-Perfect bỏ qua Windows Mixer để đạt chất lượng sạch nhất.
   - `ASIO PRO`: Kết nối trực tiếp driver ASIO (Pioneer DDJ/CDJ, Focusrite, MOTU, FL Studio ASIO, ASIO4ALL) và chọn cặp kênh đầu ra (`Out 1-2`, `Out 3-4`...).
2. **Master Output (Main Speakers / PA)**:
   - Chọn loa/tai nghe/DAC chính, chỉnh `BUFFER / LATENCY`, bật công tắc `MONO` để kiểm tra tương thích mono, hoặc bấm `TEST L/R` để phát âm thử Trái (440 Hz) → Phải (587 Hz).
3. **Booth / Headphones (`DUAL-OUT`)**:
   - Bật `ENABLE 2ND` để phát song song ra thiết bị thứ hai (ví dụ tai nghe kiểm âm hoặc loa Booth), có thanh `LEVEL` riêng, nút `MONO CUE` và **`CLEAN CUE (BYPASS CLUB SIM)`** (cho phép tai nghe nghe tiếng phòng thu phẳng trong khi loa chính đang phát giả lập Club/Stage!).
4. Bấm **`APPLY`** để áp dụng ngay lập tức cho cả File A/B/C, Live Stems và Tab Samples.

---

## 4. Hướng dẫn từng Tab làm việc (7 Modules)

### 4.1. Tab `MASTERING` (AudioSR 48 kHz + Mastering)
Dùng để nâng cấp file nhạc mất tần số cao (MP3/128–320 kbps, bản thu bị cắt ở 14–16 kHz) lên chuẩn 48 kHz đầy đủ dải air và master hoàn chỉnh.

1. **Nạp file**: Bấm ô `INPUT SOURCE` hoặc kéo thả file nhạc vào cửa sổ. Hệ thống sẽ tự phân tích điểm cắt tần số thực (`True Ceiling`), độ lớn và `BPM`.
2. **Chuỗi tín hiệu ngang (Signal Chain 6 Node)**:
   - `TEMPO SYNC`: Bật/tắt khóa nhịp BPM.
   - `VEXALDSP 48K AI`: Bật `2×GPU` để chạy song song NVIDIA RTX + Intel iGPU.
   - `FIR X-OVER`: Tần số cắt ghép giữa dải thấp/trung gốc (giữ nguyên 100% độ chắc) và dải cao AI tái tạo. Bật `AUTO` để tự đồng bộ theo điểm cắt đầu vào.
   - `GENRE LPF CEILING`: Trần cắt tần số cao theo thể loại.
   - `MASTER OUT`: Bật nút nguồn để chạy Phase 2 Mastering; bật `TRIM` để tự cắt khoảng lặng số chết (`≤ -65 dBFS` kéo dài `> 3.5s`, vẫn bảo toàn hoàn toàn DJ Extended Mix Outro).
3. **Đồ thị Interactive RTA**:
   - Chuyển chế độ xem `SPLIT` (RTA + Waveform), `RTA`, hoặc `WAVE`.
   - **Kéo trực tiếp chấm đỏ (LPF)** hoặc **chấm vàng (Crossover)** ngay trên đồ thị phổ để tinh chỉnh trực quan.
4. **Chọn Genre Profile & Xoay núm Rotary**:
   - Kéo chuột lên/xuống trên các núm xoay để chỉnh thông số; **double-click vào núm** để đưa về giá trị mặc định.
5. **Render & So sánh**:
   - Bấm nút **Render**. Sau khi xong, hệ thống tự nạp vào **Slot A / B / C** để bạn so sánh tức thì bằng thanh Transport ở trên.

---

### 4.2. Tab `HYBRID` (Dual-Deck Visual-Audio Fusion)
Chuyên dụng khi bạn có **1 bản nhạc gốc chất lượng cao (`DECK A`)** và **1 file video/media chứa thêm hiệu ứng SFX/crowd/visual (`DECK B`)** muốn trộn hòa quyện vào nhau mà không làm đục bản nhạc gốc.

1. Nạp **DECK A (HQ Base Audio)** và **DECK B (Visual SFX Media)**.
2. Bấm **`SCAN ALIGN & SFX MAP`** để hệ thống tự căn chỉnh đồng bộ thời gian và lập bản đồ các đoạn chứa SFX.
3. Tinh chỉnh 5 núm xoay:
   - `SFX SENS`: Độ nhạy phát hiện hiệu ứng từ Deck B.
   - `SFX GAIN`: Tăng/giảm âm lượng phần SFX trích xuất (`-6` đến `+6 dB`).
   - `UNMASK`: Độ sâu tự động nhường không gian tần số (unmasking) khi SFX xuất hiện.
   - `STUDIO LPF` & `TARGET LUFS`: Trần tần số cao và âm lượng mục tiêu.
4. Chọn `GENRE PROFILE`, `SUB BASS POLICY`, bật `AUTO UPSCALE LOSSY HQ` / `TEMPO SYNC LOCK` / `EXPORT STUDIO MASTER` theo nhu cầu, sau đó bấm **`RENDER 6-STAGE HYBRID VISUAL FUSION`**.
5. Khi xong, nghe kiểm tra ngay từng lớp bằng `A: SFX STEM`, `B: HYBRID 48K`, `C: MASTER` hoặc mở file âm thanh/video xuất ra bằng `EXPLORER` / `MP4 VIDEO`.

---

### 4.3. Tab `PHASE 2` (Standalone FIR Mastering)
Dùng khi bạn **đã có sẵn** file gốc (`DECK A`) và file đã upscale 48 kHz (`DECK B`) và muốn tinh chỉnh nhanh chuỗi Mastering Phase 2 mà không cần chạy lại mô hình AI AudioSR.

1. Nạp `LOAD ORIG` (Deck A — giữ phần Low/Mid dưới điểm Crossover) và `LOAD 48K` (Deck B — lấy phần High/Air trên điểm Crossover).
2. Chọn `ACTIVE GENRE MASTERING PROFILE`, `CHUẨN MASTERING (QC STANDARD)`, và `ĐỊNH DẠNG FILE XUẤT (WAV)`.
3. Chỉnh 3 núm `STUDIO LPF` (xoay hết `24.0 kHz` để bypass LPF, giữ trọn phổ 48 kHz), `FIR X-OVER`, `TARGET LUFS`.
4. Bật/tắt `TRANSIENT + 4× TRUE PEAK LIMITER` và `AUTO-TRIM ĐUÔI TĨNH`, bấm **`RENDER PHASE 2 STUDIO MASTER`**.
5. Kiểm tra bảng **Standalone Mastering QC Report** bên phải và bấm `PLAY C: MASTER` để nghe ngay.

---

### 4.4. Tab `TEST` (Phòng Lab đo 6-in-1 + Live System Audio + Live Stems)
Đây là trung tâm đo đạc chuyên sâu 60 FPS kết hợp bộ tách Stem trực tiếp trên âm thanh hệ thống.

#### A. Chọn nguồn đo & Bố cục
- **`FILE (A/B/C)`**: Đo file nhạc nạp trực tiếp trong VexalDSP (bấm `LOAD FILE` hoặc kéo thả).
- **`LIVE SYSTEM AUDIO`**: Bắt trực tiếp âm thanh đang phát từ Windows (YouTube, Spotify, FL Studio, Ableton Live, Adobe Audition, trình duyệt...).
- **Bố cục**: Chuyển qua lại giữa **`STRIP 6-IN-1`**, **`GRID 2×3`** và nút **`MINI BAR`** (bật cửa sổ nổi MiniMeters).
- **`FREEZE`**: Đóng băng toàn bộ 6 đồng hồ để chụp ảnh/đọc thông số kỹ hơn. **`RESET LUFS`**: Xóa chỉ số Integrated LUFS & Clip.

#### B. 6 bộ đồng hồ đo thời gian thực
1. **Multiband Scrolling Waveform**: Chọn màu `MiniMeters` / `7 Color` / `Mono` và tách kênh `L/R`.
2. **ITU-R BS.1770-4 LUFS & Peak**: Chọn 4 chế độ `ST (3.0s)`, `MOM (400ms • MM)`, `INT (Gated)`, `RMS (300ms)`.
3. **Surgical Spectrogram (0–24 kHz)**:
   - Chọn bảng màu `Inferno` / `Viridis`, bật/tắt `GRID`.
   - **Thanh đo tần số kiểu MiniMeters**: Di chuột lên Spectrogram để hiện vạch ngang xanh băng sắc nét + dải dọc mờ + khung đọc **`16709.77hz | C10 - 3 Cents`**.
   - **Click trái** lên Spectrogram để **ghim / bỏ ghim** thanh đo cố định tại tần số đó (rất tiện soi ngưỡng cắt 16 kHz / 20 kHz).
4. **Phase Analysis Wheel (Vectorscope)**: Vòng radar 10 lớp chuẩn Adobe Audition (`Mono / Inverse / Left / Right`) + quả cầu xanh 3D đo độ cân bằng và tương quan pha. Hỗ trợ bật `DOTS` và chỉnh độ dài vệt `Trail`.
5. **Oscilloscope**: Đồng bộ zero-crossing, hỗ trợ `Zoom 1× / 2× / 4×`. **Click trực tiếp vào khung sóng** để đổi nhanh giữa `MONO` và `STEREO L+R` (Cyan/Rose).
6. **High-Res Multiband Spectrum (FFT 65536)**: Di chuột đọc chính xác `dBFS | Hz | Note ± Cents`, chọn kênh `Stereo / Mid/Side / L / R`, double-click để reset peak hold.

#### C. Tách Stem Realtime (`LIVE STEMS`) — Khi đang ở chế độ `LIVE SYSTEM AUDIO`
1. Chọn động cơ (Engine Mode):
   - `4-STEM HYBRID HQ (~148ms)`: Chất lượng cao nhất 4 stem (MDX-HQ3 + Band-SCNet FP16 DirectML).
   - `2-STEM HQ FAST (~135ms)`: Tách Vocal / Instrumental siêu sạch và nhanh.
   - `ULTRA-LOW (<60ms DirectML / <65ms CPU)`: Độ trễ siêu thấp cho DJ/tập nhạc cụ.
   - `LEGACY PYTHON GPU (~400ms)`: Dùng HTDemucs qua Python Sidecar.
2. **Cô lập theo từng ứng dụng (`SOURCE APP`)**: Bấm `SCAN APPS` rồi chọn riêng ứng dụng phát nhạc (ví dụ `Spotify.exe`, `chrome.exe`) để chỉ tách âm thanh của ứng dụng đó (Per-Process Loopback).
3. Bấm **`LIVE STEMS: OFF`** → chuyển sang **`LIVE STEMS: ON`**.
4. Điều khiển 4 kênh **`VOCALS`**, **`DRUMS`**, **`BASS`**, **`OTHER`** bằng nút bấm, nút **`S` (Solo)**, 3 preset nhanh (`KARAOKE`, `DRUMS + BASS`, `CLEAN VOCAL`), hoặc **phím tắt DJ**:
   - Phím `1` / `2` / `3` / `4`: Bật / Tắt từng stem.
   - `Shift + 1..4`: Solo từng stem.
   - Phím `0`: Bật lại toàn bộ (`ALL ON`).
5. Bật **`ONLY STEMS`** để chỉ phát tiếng đã tách (khóa tiếng gốc), chỉnh âm lượng bằng thanh Trim (`-12` đến `+12 dB`).

---

### 4.5. Tab `STAGE TEST` (Kiểm âm Studio • Stage • Club)
Giả lập chính xác không gian âm học của phòng thu, sân khấu lễ hội và club để phát hiện lỗi Sub-bass, ù phòng, hoặc độ chói trên hệ thống PA lớn trước khi ra đĩa/đi diễn.

1. Nạp bản gốc vào **`LOAD A (ORIG)`** và bản đã xử lý vào **`LOAD C (MASTER)`** (hoặc dùng ngay bản vừa render).
2. Bấm **`SCAN CLUB/STAGE QC`** để đo toàn bộ thông số và tự tính độ lệch âm lượng giữa các bản.
3. **Bật `LOUDNESS MATCH`** (khuyến nghị luôn bật): Tự động hạ bù gain bản to hơn về cùng mức cảm nhận (±0.1 LUFS) để đánh giá công bằng, không bị đánh lừa bởi "to hơn nghe hay hơn".
4. **Bật `DROP LOOP`** (hoặc `SET LOOP HERE`): Lặp liên tục 16 giây đoạn Drop mạnh nhất để chuyển qua lại giữa các môi trường loa mượt mà.
5. Chọn thiết bị bạn đang nghe: **`HEADPHONES`** (bật crossfeed head-shadow cho âm trường tự nhiên, đỡ mệt tai) hoặc **`SPEAKERS`** (tắt crossfeed). Giữ bật **`SAFE HEADROOM`** (`-4.5 dB`) để tránh vỡ tiếng khi mô phỏng cộng hưởng phòng.
6. Chuyển qua lại giữa **`RAW BYPASS`**, **`STUDIO`**, **`STAGE`**, **`CLUB`** và dùng các nút chẩn đoán (`FULL SPECTRUM`, Solo Sub, Mono...) hoặc xuất báo cáo `QC.JSON`.

---

### 4.6. Tab `SAMPLES` (Tách Stem Studio & Cắt Sample Pack)
Dành cho producer/DJ cần tách stem chất lượng phòng thu và cắt nhanh loop / one-shot.

1. Bấm `LOAD TRACK` (hoặc `USE STUDIO TRACK` để lấy bài đang mở).
2. Chọn model tách (HTDemucs v4 / MDX-HQ3), khuyến nghị giữ tích **`Progressive (Nghe ngay sau ~2s)`** và **`Phase-Exact Residual (Null-Sum 100%)`** rồi bấm **`EXTRACT STEMS`**.
3. Trong khung **Multi-Lane Stem Deck** (bên trái):
   - Bấm `ON` / `SOLO` tức thì (0 ms không lụp bụp), chỉnh Gain từng làn, bấm **`WAV`** để xuất riêng từng stem, hoặc bấm **`→ SR`** để đẩy thẳng stem đó sang tab `MASTERING` upscale lên 48 kHz!
   - Bấm **`SLICE`** trên làn bất kỳ (ví dụ Drums hoặc Vocals) để chọn làm nguồn cắt sample ở khung bên phải.
4. **Cắt Loop theo BPM**: Bật `LOOP A-B`, đặt `SET A` / `SET B` hoặc bấm `2B` / `4B` / `8B` để tự khóa đúng 2/4/8 ô nhịp theo BPM, sau đó bấm `EXPORT A-B` hoặc `EXPORT MIX`.

---

### 4.7. Tab `CONSOLE` (Giám sát Dual-GPU, VRAM & Sidecar)
Xem trạng thái kết nối của `Python AI/DSP Sidecar`, tình trạng RTX CUDA & Intel iGPU OpenVINO, biểu đồ VRAM và luồng log trực tiếp (`STDOUT/STDERR`).
- **`FLUSH VRAM + RAM`**: Xả toàn bộ model khỏi GPU và RAM khi cần làm trống bộ nhớ.
- **`RESTART SIDECAR`**: Khởi động lại động cơ Python AI nếu gặp lỗi treo GPU.
- **`COPY LOGS`**: Sao chép toàn bộ log để kiểm tra hoặc báo lỗi.

---

## 5. Chế độ Cửa sổ nổi MiniMeters (`MINI BAR`)

Chế độ **Mini Bar** thu gọn VexalDSP thành một thanh đo OLED nền đen thuần **luôn nổi trên mọi ứng dụng (`Always-on-Top`)** — lý tưởng để ghim ở góc hoặc mép màn hình khi đang làm nhạc trên FL Studio, Ableton Live, Adobe Audition hoặc nghe nhạc trên Spotify/YouTube.

### Cách bật & thoát nhanh
- **Bật Mini Bar**: Bấm nút **`MINI BAR`** trên thanh tiêu đề chính (có mặt ở mọi tab), hoặc nút **`MINI BAR`** trong Tab `TEST`, hoặc nhấn phím tắt **`Ctrl + Shift + M`**.
  - *Mặc định*: Cửa sổ chính sẽ tự động ẩn gọn để nhường toàn bộ màn hình cho ứng dụng của bạn, và nếu chưa mở file nhạc nào thì Mini Bar tự bật ngay **`LIVE SYSTEM AUDIO`** để đo âm thanh Windows đang phát!
- **Quay về Full Studio**: Di chuột lên Mini Bar rồi bấm nút tím **`STUDIO`**, hoặc nhấn **`Ctrl + Shift + M`**, nhấn **`Esc`**, hoặc **double-click vào tay nắm kéo (`⋮`)**.

### Thanh điều khiển tàng hình (Stealth Hover Bar)
- Khi **không di chuột**: Mini Bar hiển thị **100% thuần đồng hồ đo** không viền, không nút bấm che mắt.
- Khi **di chuột vào**: Thanh công cụ nhỏ bán trong suốt tự hiện ở góc trên-phải gồm:
  1. **Tay nắm kéo (`⋮`)**: Kéo để di chuyển Mini Bar đi bất kỳ đâu (cũng có thể giữ **`Alt + Kéo chuột trái`** tại bất kỳ chỗ nào trên Mini Bar). Khi kéo gần mép/góc màn hình (≤ 18 px), thanh sẽ **tự động hít dính (Magnetic Snap)** chuẩn xác không đè lên Windows Taskbar.
  2. **`LIVE` / `FILE`**: Chuyển tức thì giữa đo âm thanh Windows và đo file nhạc trong Studio (có thêm nút `Play/Pause` khi ở chế độ File).
  3. **Nút tùy chỉnh từng mục (`⚙ 6-IN-1` / tên mục đang focus)**: Mở bảng điều khiển chi tiết mọi thông số của từng đồng hồ đo.
  4. **Nút đổi vị trí góc (`BOTTOM` / `BOT-R` / `BOT-L` / `TOP` / `TOP-R` / `TOP-L`)**: Xoay vòng nhanh qua 6 vị trí ghim màn hình.
  5. **Nút bông tuyết (`Freeze`)**: Đóng băng khung hình đồng hồ đo.
  6. **Nút ghim (`Pin`)**: Bật/tắt chế độ luôn nổi trên cửa sổ khác (`Always-on-Top`).
  7. **Nút `STUDIO`**: Mở rộng về lại giao diện VexalDSP đầy đủ.

### Tùy chỉnh từng mục & Chế độ chỉ xem 1 mục ở góc
Bấm nút **`⚙`** trên thanh hover (hoặc **chuột phải** lên Mini Bar):
- **Chế độ xem nhanh (`6-IN-1 BAR` ↔ Widget 1 mục)**:
  - Chọn `6-IN-1 BAR` để xem cả thanh ngang 6 đồng hồ.
  - Chọn riêng **`PHASE WHEEL`**, **`WAVE`**, **`LUFS`**, **`SPEC`**, **`OSC`**, hoặc **`SPECTRUM`** để biến cửa sổ thành một **widget góc màn hình chuyên dụng** (mặc định `340×250` ở góc dưới-phải, nhớ kích thước riêng biệt!).
- **Kéo chỉnh độ rộng từng đồng hồ**: Đưa chuột vào ranh giới giữa hai đồng hồ trong chế độ `6-IN-1` sẽ thấy vạch sáng xanh lam (`GridSplitter`) — kéo trái/phải để phóng to/thu nhỏ từng mục tùy ý, phần mềm tự lưu lại.
- **Kéo giãn kích thước cửa sổ**: Kéo tại bất kỳ **4 cạnh** hoặc **4 góc** nào của Mini Bar (chiều cao linh hoạt từ `52 px` siêu mảnh tới `620 px`).
- **Thông số riêng của từng mục trong bảng `⚙`**:
  1. **1. WAVE**: Bật/tắt | Màu (`MiniMeters` / `7 Color` / `Mono`) | `L/R` tách kênh.
  2. **2. LUFS**: Bật/tắt | Chế độ (`ST 3.0s` / `MOM 400ms` / `INT` / `RMS`) | `GỌN` (chỉ 2 thanh + số LUFS) vs đầy đủ `TP` & thước dB.
  3. **3. SPEC**: Bật/tắt | Bảng màu (`Inferno` / `Viridis`) | `GRID` | `LOG`. *(Di chuột để đo bằng thanh `Hz | Note ± Cents`, click trái để ghim thanh đo!)*
  4. **4. PHASE**: Bật/tắt | Đổi `Phase Wheel (Audition 10 vòng)` ↔ `Lissajous Dots (MiniMeters)` | `DOTS` | Độ dài vệt `Trail`.
  5. **5. OSC**: Bật/tắt | `L+R` Stereo/Mono | `Zoom 1×/2×/4×` | Bật/tắt `NHÃN` (`MONO / STEREO L+R`).
  6. **6. RTA (Spectrum)**: Bật/tắt | Theme (`Ice` / `Magma` / `Multiband` / `Mono` / `Heat`) | Kiểu vẽ (`Curve + Fill` / `Bars` / `Line Only`) | Kênh (`Stereo` / `Mid/Side` / `L / R`) | `LOG` | `GRID` | `PEAK` | `GỌN`.
- **Menu chuột phải (Context Menu)**: Chỉnh thêm độ trong suốt (`Opacity 100% / 90% / 80% / 70%`), tùy chọn *Trải toàn chiều rộng khi ghim Top/Bottom*, *Tự ẩn cửa sổ chính*, *Đặt lại tỉ lệ cột*, *Đặt lại bố cục mặc định*, hoặc *Thoát hẳn VexalDSP*.

---

## 6. Bảng phím tắt & Thao tác chuột nhanh

| Phím tắt / Thao tác | Phạm vi | Tác dụng |
| :--- | :--- | :--- |
| **`Ctrl + Shift + M`** | Toàn ứng dụng | Chuyển đổi qua lại giữa **Full Studio ↔ Mini Bar** |
| **`Esc`** | Trong Mini Bar | Quay lại **Full Studio** ngay lập tức |
| **`Space`** | Trong Mini Bar | Play / Pause (hoặc Freeze khi ở chế độ Live) |
| **`1` `2` `3` `4`** | Tab `TEST` (Live Stems đang bật) | Bật / Tắt nhanh Vocals, Drums, Bass, Other |
| **`Shift + 1..4`** | Tab `TEST` (Live Stems đang bật) | Solo nhanh từng Stem |
| **`0`** | Tab `TEST` (Live Stems đang bật) | Bật lại toàn bộ 4 Stem (`ALL ON`) |
| **`Alt + Kéo chuột trái`** | Trong Mini Bar | Kéo di chuyển cửa sổ Mini Bar từ bất kỳ vị trí nào |
| **Double-click tay nắm `⋮`** | Trong Mini Bar | Mở rộng về lại **Full Studio** |
| **Click trái trên Oscilloscope** | Tab `TEST` & Mini Bar | Đổi nhanh `MONO ↔ STEREO L+R` |
| **Click trái trên Spectrogram** | Tab `TEST` & Mini Bar | **Ghim / Bỏ ghim** thanh đo tần số `Hz \| Note ± Cents` |
| **Double-click trên Spectrum** | Tab `TEST` & Mini Bar | Xóa đường giữ đỉnh (`Reset Peak Hold`) |
| **Click chữ `CLIP`** | Thanh Master Out Dock | Xóa chốt báo quá tải (`Reset Clip`) |
| **Double-click núm Rotary** | `MASTERING` / `HYBRID` / `PHASE 2` | Đưa thông số núm về giá trị mặc định |

---

## 7. 3 Quy trình làm việc chuẩn (Workflow mẫu)

### Workflow 1 — Phục hồi nhạc MP3/16 kHz lên chuẩn Club 48 kHz
1. Kéo thả file nhạc vào Tab **`MASTERING`**. Xem thông số điểm cắt gốc (`True Ceiling`) trên thanh LCD.
2. Giữ `FIR X-OVER = AUTO`, chọn `Genre Profile` phù hợp (EDM / Bass House / Techno / Pop...), bấm **Render**.
3. Sau khi render xong, chuyển qua lại **`A: ORIG`** ↔ **`B: 48K`** ↔ **`C: MASTER`** kết hợp bật nút **`>16K`** và **`16K→4K`** để kiểm chứng dải cao AI tái tạo có tự nhiên, không bị rè.
4. Chuyển sang Tab **`STAGE TEST`**, bật **`LOUDNESS MATCH`** + **`DROP LOOP`**, chuyển qua loa **`CLUB`** và **`STAGE`** để kiểm tra độ chắc Sub-bass và độ chói trước khi dùng đi diễn.

### Workflow 2 — Dùng `MINI BAR` đo realtime bên trên FL Studio / Ableton / Audition
1. Mở VexalDSP và bấm **`MINI BAR`** (hoặc `Ctrl + Shift + M`).
2. Mini Bar tự thu gọn thành thanh ngang đáy màn hình và bắt ngay **`LIVE SYSTEM AUDIO`**.
3. Nếu chỉ muốn để 1 đồng hồ **Phase Wheel** hoặc **Multiband Spectrum** ở góc dưới-phải để đỡ tốn diện tích DAW: bấm **`⚙`** → chọn **`PHASE WHEEL`** (hoặc kéo chỉnh thanh chia cột trong chế độ `6-IN-1`).
4. Khi cần soi điểm cắt tần số của một bản mix tham chiếu, di chuột lên **Spectrogram** và **click trái** để ghim vạch đo tại đúng mốc `16000.00hz` hoặc `20000.00hz`.

### Workflow 3 — Tách Vocal / Karaoke / Tập trống trực tiếp từ YouTube hoặc Spotify
1. Vào Tab **`TEST`** → chọn **`LIVE SYSTEM AUDIO`**.
2. Ở hàng `SOURCE APP`, bấm `SCAN APPS` và chọn `Spotify` hoặc trình duyệt (`chrome.exe` / `msedge.exe`).
3. Chọn chế độ `4-STEM HYBRID HQ (~148ms)` (hoặc `ULTRA-LOW <60ms` nếu cần đánh trống/chơi nhạc cụ theo sát nhịp), giữ bật `ONLY STEMS`.
4. Bấm **`LIVE STEMS: ON`**, rồi chọn nhanh preset **`KARAOKE (NO VOCAL)`**, **`DRUMS + BASS`**, hoặc **`CLEAN VOCAL`** (hoặc dùng phím `1–4`).

---

## 8. Xử lý sự cố thường gặp (Troubleshooting)

- **Thanh trạng thái báo `SIDECAR ERROR` hoặc `OFFLINE`**:
  - Kiểm tra đã cài đủ thư viện vào `venv` bằng `.\venv\Scripts\pip.exe install -r ai_sidecar\requirements.txt`.
  - Vào Tab **`CONSOLE`** xem log lỗi đỏ và bấm **`RESTART SIDECAR`**.
- **Báo đầy VRAM / chậm khi mở song song nhiều ứng dụng GPU**:
  - Bấm nút **`Clear VRAM`** (hình cây chổi) trên Titlebar hoặc **`FLUSH VRAM + RAM`** trong Tab `CONSOLE`.
- **Chế độ `WASAPI EXCLUSIVE` không có tiếng hoặc báo lỗi thiết bị bận**:
  - Đóng ứng dụng khác đang chiếm quyền độc quyền thiết bị âm thanh, hoặc chuyển về `WASAPI SHARED` trong nút `AUDIO OUT` rồi bấm `APPLY`.
- **Live Stems vẫn nghe lẫn tiếng gốc nhỏ**:
  - Đảm bảo đã bật nút **`ONLY STEMS`**.
  - Để cô lập tuyệt đối `-∞ dB`, hãy cài thêm **VB-CABLE** (VexalDSP tự nhận diện khi mở app) và chọn đúng `SOURCE APP` theo ứng dụng phát nhạc.
- **Muốn đặt lại hoàn toàn vị trí/cấu hình của `MINI BAR`**:
  - Chuột phải lên Mini Bar → **`Đặt lại bố cục mặc định`**, hoặc xóa file cấu hình tại:
    `%LocalAppData%\VexalDSP\minibar_settings.json`

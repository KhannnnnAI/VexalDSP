# Kế Hoạch Tối Ưu Độ Trễ Hệ Thống Tách Stem Realtime Cho VexalDSP

## 1. Phân tích Điểm nghẽn Hiện tại

Dựa trên thông số vận hành thực tế (`2-STEM FAST (MDX-HQ3 ~280ms)` | `GPU 123ms • ~382ms`), tổng độ trễ **~382 ms** đang bị chi phối bởi 3 điểm nghẽn chính:

1. **Suy luận GPU chưa tối ưu (`GPU 123ms`):** Mô hình `MDX-HQ3` mặc định nhận tensor tĩnh có chiều thời gian `dim_t = 256` (tương đương ~5,94 giây âm thanh). Khi chỉ nạp ~280 ms âm thanh thật và điền số 0 (zero-padding) vào phần còn lại, GPU đang lãng phí hơn **90% năng lực tính toán** cho vùng im lặng, đồng thời tốn thêm thời gian sao chép dữ liệu qua lại giữa RAM và VRAM ở định dạng `FP32`.
2. **Định tuyến âm thanh qua Windows Shared Mixer:** Nguồn thu `System Audio (Exclude VexalDSP)` và đầu ra `★ System Default (Speakers...)` đi qua bộ trộn dùng chung của Windows Audio Engine, tự động cộng thêm **40–65 ms** độ trễ đệm.
3. **Cơ chế cửa sổ đệm lớn (`~280 ms`):** Kiến trúc non-causal của `MDX-HQ3` yêu cầu gom khối âm thanh lớn trước khi suy luận, khiến hệ thống khó có thể hạ xuống dưới 100 ms nếu giữ nguyên cấu trúc cũ.

---

## 2. Kiến trúc Hai Chế độ (Dual-Latency Engine) & Ngân sách Độ trễ

Để vừa giữ được khả năng lọc sạch chuẩn phòng thu, vừa đạt độ trễ thấp nhất có thể trên phần cứng tầm trung, VexalDSP được tái cấu trúc với **2 chế độ hoạt động song song** ngay trong bộ chọn model:

| Tầng xử lý trong VexalDSP | Hiện tại (`~382 ms`) | Chế độ 1: `MDX-HQ3` Tối ưu (`~145 ms`) | Chế độ 2: `Causal` Đáy Vật Lý (`~50 ms`) |
| :--- | :--- | :--- | :--- |
| **1. Audio Capture (`SOURCE APP`)** | ~25 – 35 ms (System Loopback) | **10 – 15 ms** (Per-Process PID) | **5 – 10 ms** (Per-Process PID) |
| **2. Cửa sổ đệm / Look-ahead** | ~280 ms | **116 ms** (Hop `5,120` samples) | **16 – 24 ms** (Gói nối tiếp) |
| **3. Suy luận AI (`GPU ms`)** | **123 ms** (nghẽn chính) | **4 – 8 ms** (`FP16` + cắt `dim_t`) | **2 – 4 ms** (Stateful VRAM) |
| **4. OLA & Audio Output** | ~40 – 55 ms (`System Default`) | **10 – 15 ms** (WASAPI Exclusive) | **10 – 15 ms** (WASAPI Exclusive / ASIO) |
| **Tổng độ trễ đầu cuối (End-to-End)** | **~382 ms** | **~140 – 155 ms** | **~35 – 55 ms** |

---

## 3. Lộ trình Triển khai Kỹ thuật (4 Giai đoạn)

### Giai đoạn 1: Ép `GPU 123ms` xuống dưới `8 ms` cho `MDX-HQ3`

Mục tiêu là cắt bỏ phần tính toán dư thừa trên GPU mà vẫn giữ nguyên trọng số và độ sạch vocal/nhạc cụ của `MDX-HQ3`:

* **Cắt chiều thời gian tĩnh của ONNX (`dim_t`):**
  * Xuất lại đồ thị `.onnx` của `MDX-HQ3` với `dim_t = 32` (ngữ cảnh ~743 ms) hoặc `dim_t = 16` (ngữ cảnh ~371 ms) thay vì `256`.
  * Thao tác này giảm trực tiếp khối lượng phép tính nhân ma trận từ **8x đến 16x** mà không làm giảm chất lượng tách.
* **Bật TensorRT / DirectML `FP16` kèm Engine Cache:**
  * Chuyển độ chính xác tính toán từ `FP32` sang `FP16` (Half-Precision) thông qua `TensorrtExecutionProvider` (dùng `CUDAExecutionProvider` hoặc `DmlExecutionProvider` làm phương án dự phòng cho máy không dùng GPU NVIDIA).
  * Bật `trt_engine_cache_enable = 1` để lưu sẵn tệp `.engine` vào ổ cứng sau lần chạy đầu tiên, tránh khựng giao diện khi người dùng bấm `LIVE STEMS: ON`.
* **Triển khai ONNX Runtime IO Binding:**
  * Cấp phát cố định tensor đầu vào (Input Spectrogram) và đầu ra (Estimated Mask) ngay trên VRAM bằng `OrtIoBinding`. Loại bỏ hoàn toàn việc sao chép mảng qua lại giữa RAM hệ thống và VRAM ở mỗi chu kỳ khung hình.
* **Đưa STFT / iSTFT lên GPU:**
  * Đóng gói phép biến đổi Fourier ngắn hạn (STFT) và nghịch đảo (iSTFT) trực tiếp vào đầu và cuối đồ thị ONNX để CPU chỉ phải vận chuyển mảng PCM 1 chiều.

---

### Giai đoạn 2: Tối ưu Định tuyến `ZERO-BLEED SINK` & Đầu ra Âm thanh

Loại bỏ độ trễ cộng thêm từ Windows Shared Audio Engine và triệt tiêu hoàn toàn hiện tượng rò tiếng gốc:

* **Chuyển đầu ra sang WASAPI Exclusive / ASIO:**
  * Khi người dùng chọn thiết bị đầu ra (`Headphones (Realtek(R)...)` hoặc DAC rời) và bấm `APPLY`, mở luồng phát ở chế độ **WASAPI Exclusive** với kích thước bộ đệm `10 ms` (`441` samples tại `44.1 kHz`).
  * Nếu hệ thống phát hiện trình điều khiển **ASIO**, ưu tiên định tuyến thẳng qua ASIO để hạ độ trễ xuất xuống mức **5–10 ms**.
* **Bắt âm thanh trực tiếp theo tiến trình (Per-Process Loopback):**
  * Trong mục `SOURCE APP` (`SCAN APPS`), khi người dùng chọn trực tiếp `chrome.exe`, `msedge.exe` hoặc `Spotify.exe`, sử dụng `ActivateAudioInterfaceAsync` với `AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS` (`PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE`).
  * Tắt tiếng đầu ra mặc định của tiến trình mục tiêu (`IAudioSessionControl::SetMute = true`) để tạo đường truyền `ZERO-BLEED SINK` không dội tiếng gốc và không lọt tiếng thông báo Windows.
* **Khóa tần số lấy mẫu (Sample Rate Lock):**
  * Duy trì toàn bộ pipeline ở chuẩn cố định **44.1 kHz / 32-bit Float** từ khâu Capture $\rightarrow$ Ring Buffer $\rightarrow$ AI $\rightarrow$ Output. Chỉ thực hiện resample một lần duy nhất ở tầng cuối cùng nếu phần cứng phát ở chế độ Exclusive chỉ hỗ trợ `48 kHz`.

---

### Giai đoạn 3: Tối ưu Cửa sổ Trượt & Khâu nối Pha (Sliding Window & OLA)

Đảm bảo `MDX-HQ3` vận hành mượt mà ở mức **~145 ms** mà không phát sinh tiếng nổ lách tách (click/pop) hay lệch nhịp khi phát nhạc liên tục nhiều giờ:

* **Cấu hình bước nhảy (Hop Size) và vùng ngữ cảnh:**
  * Bộ đệm trượt giữ lại `371 ms` âm thanh quá khứ gần nhất (`16,384` samples) làm ngữ cảnh cho mô hình (`dim_t = 16`), nhưng chỉ lấy phần đầu ra của **`116 ms` mới nhất (`5,120` samples)** để đẩy ra loa.
  * Áp dụng cửa sổ làm mượt **Hann** tại vùng chồng lấn `16 ms` (`704` samples) giữa hai lần xuất liên tiếp (Overlap-Add) để nối liền pha sóng âm.
* **Bù trôi đồng hồ (Clock Drift Compensation):**
  * Thiết bị thu ảo (Loopback) và chip âm thanh vật lý (Realtek/DAC) sử dụng hai bộ dao động thạch anh độc lập, gây ra sai lệch tốc độ mẫu khoảng 10–50 ppm làm phình độ trễ sau 15–20 phút hoạt động.
  * Theo dõi mức lấp đầy trung bình của `Output Ring Buffer`: nếu số mẫu tồn đọng lệch khỏi ngưỡng cân bằng quá $\pm 2\text{ ms}$, tự động vi chỉnh tỷ lệ phát lại (`0.9998x` – `1.0002x`) bằng nội suy tuyến tính Hermite để giữ độ trễ cố định vĩnh viễn.

---

### Giai đoạn 4: Tích hợp Chế độ `ULTRA-LOW (~50ms)` với Stateful Causal Model

Bổ sung tùy chọn độ trễ cực thấp phục vụ hát karaoke live, luyện tập nhạc cụ hoặc xem video cần đồng bộ khẩu hình tuyệt đối:

* **Lựa chọn kiến trúc mô hình nhân quả:**
  * **Band-SCNet Causal:** Tách đầy đủ 4 stems (`Vocals`, `Drums`, `Bass`, `Other`) với độ trễ thuật toán ~92 ms và điểm tách SDR ~7.79 dB.
  * **HS-TasNet (Hybrid Spectrogram-TasNet):** Sử dụng cửa sổ phân tích ngắn (`n_fft = 1024`), đẩy tổng độ trễ đầu cuối xuống đáy vật lý **35–55 ms**.
* **Đóng gói đồ thị có trạng thái (Stateful ONNX Graph):**
  * Chuyển các lớp hồi quy (GRU / Causal Convolution) thành các tensor trạng thái ẩn tường minh (`state_in` $\rightarrow$ `state_out`) nằm cố định trên VRAM.
  * Ở mỗi gói âm thanh `16 ms` (`704` samples), GPU xử lý ngay lập tức gói mới dựa trên trạng thái ẩn của gói trước đó mà không cần chờ gom buffer lớn.
* **Cập nhật danh sách Preset Model trên giao diện VexalDSP:**
  * `2-STEM HQ (~145ms • MDX-HQ3)`: Tách Vocals / Inst siêu sạch cho nghe nhạc và tách beat.
  * `4-STEM PRO (~160ms • SCNet)`: Tách 4 kênh độc lập cho các preset `DRUMS + BASS`, `KARAOKE (NO VOCAL)`, `CLEAN VOCAL`.
  * `ULTRA-LOW (~50ms • HS-TasNet)`: Phản hồi tức thì cho hát live và tập nhịp.

---

## 4. Cơ chế Tự bảo vệ Ổn định trên Phần cứng Tầm trung

Để ngăn chặn hiện tượng vỡ tiếng (audio glitch) hoặc treo ứng dụng khi người dùng mở thêm tác vụ nặng chiếm dụng GPU/CPU:

1. **Cô lập luồng ưu tiên (Thread Isolation & Zero-Allocation):**
   * Luồng Audio Callback (`WASAPI/ASIO`) chạy ở mức ưu tiên `MMCSS Pro Audio`, sử dụng vùng nhớ cấp phát tĩnh (Pre-allocated Memory Pool) và tuyệt đối không chứa lệnh khóa (`lock`) chờ GPU.
   * Nếu luồng AI chưa kịp trả kết quả tại thời điểm thanh ghi phát yêu cầu dữ liệu, luồng Audio sẽ thực hiện suy giảm mượt (fade-out) phần đuôi khung trước thay vì gây tiếng nổ đột ngột.
2. **Tự động điều tiết tải (Adaptive Latency Fallback):**
   * Giám sát thời gian suy luận trung bình trượt ($T_{gpu}$) trong 10 khung gần nhất. Nếu $T_{gpu}$ vượt quá **75% thời gian hop** trong 3 chu kỳ liên tiếp, VexalDSP tự động nới bước nhảy hop lên mức an toàn hoặc hạ độ phân giải dải siêu cao (>16 kHz) để bảo toàn luồng phát liền mạch.
3. **Giới hạn dung lượng VRAM (Workspace Cap):**
   * Cố định mức cấp phát bộ nhớ làm việc tối đa của TensorRT/DirectML ở mức **512 MB**, đảm bảo vận hành ổn định ngay cả trên các laptop dùng GPU 4 GB VRAM hoặc đồ họa tích hợp.
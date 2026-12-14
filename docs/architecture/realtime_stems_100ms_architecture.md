# Kiến Trúc Hệ Thống Tách Stem Thời Gian Thực (< 100 ms) Cho Phần Cứng Tầm Trung

## 1. Mục tiêu & Ràng buộc Kỹ thuật Cốt lõi

Tài liệu này mô tả bản thiết kế kiến trúc kỹ thuật cho ứng dụng desktop tách âm thanh đa nguồn (Vocals, Drums, Bass, Other) theo thời gian thực từ các ứng dụng phát nhạc (Spotify, trình duyệt web, trình phát media) tương tự **Moises Live**, nhưng được tối ưu hóa nghiêm ngặt theo 3 tiêu chí:

* **Độ trễ đầu cuối (End-to-End Latency) < 100 ms:** Đảm bảo cảm giác phản hồi tức thì khi điều chỉnh thanh trượt (fader) hoặc tập luyện cùng nhạc cụ.
* **Chất lượng lọc sạch (High SDR, Low Bleed):** Triệt tiêu tối đa hiện tượng lẫn giọng hát sang nhạc nền hoặc méo tiếng ở dải trầm dù cửa sổ phân tích cực ngắn.
* **Ổn định trên phần cứng tầm trung:** Vận hành mượt mà trong thời gian dài (không tràn RAM, không nghẽn cổ chai CPU/GPU) trên cấu hình phổ thông: CPU 4–6 nhân (Core i5 / Ryzen 5), RAM 8–16 GB, GPU tầm trung (GTX 1650 / RTX 3050) hoặc đồ họa tích hợp hỗ trợ DirectML (Intel Iris Xe / AMD Radeon).

---

## 2. Phân bổ Ngân sách Độ trễ (Latency Budget < 100 ms)

Để giữ tổng độ trễ từ lúc sóng âm rời khỏi trình duyệt đến khi phát ra loa nằm gọn dưới ngưỡng **100 ms**, kiến trúc loại bỏ hoàn toàn cơ chế gom khối lớn (Chunked Look-ahead) và chuyển sang **Streaming Nhân quả (Causal Streaming)** với khung cửa sổ siêu ngắn:

| Tầng xử lý (Pipeline Stage) | Thời gian tiêu tốn | Cơ chế kỹ thuật áp dụng |
| :--- | :--- | :--- |
| **1. Thu luồng âm thanh (Capture)** | `10.0 ms` | WASAPI Per-Process Loopback (chuẩn 44.1 kHz, gói tin 441 samples). |
| **2. Cửa sổ thuật toán (Algorithmic Window)** | `64.0 ms` | Khung phân tích STFT ngắn (hop size 256–512 samples) + bộ nhớ trạng thái ẩn (Hidden State). |
| **3. Suy luận AI (ONNX Inference)** | `4.0 – 8.0 ms` | Chạy mô hình nén dải tần lượng tử hóa FP16 / INT8 qua DirectML hoặc CUDA. |
| **4. Trộn kênh & Đệm xuất (Mix & Out)** | `10.0 ms` | Bộ trộn 4 kênh không cấp phát bộ nhớ (Zero-allocation) + WASAPI Event-Driven / ASIO. |
| **TỔNG ĐỘ TRỄ ĐẦU CUỐI** | **`88.0 – 92.0 ms`** | **Đạt chuẩn < 100 ms (không gây lệch nhịp cảm nhận thị giác/thính giác).** |

---

## 3. Lựa chọn & Tối ưu Mô hình AI cho Phần cứng Tầm trung

### 3.1. Mô hình lõi: Band-SCNet (Causal Sparse Compression Network)
Thay vì sử dụng các mô hình nặng nề như HTDemucs (~650 MB, yêu cầu ngữ cảnh tương lai 1–2 giây), hệ thống sử dụng kiến trúc **Band-SCNet (biến thể Causal Streaming)**:

* **Kích thước siêu gọn:** Chỉ ~2.59 triệu tham số (~10–15 MB sau khi lượng tử hóa), chiếm chưa tới **250 MB VRAM/RAM** khi vận hành.
* **Cơ chế nén dải tần thông minh (Sub-band Compression):** Chia phổ tần thành các dải không đồng đều — giữ độ phân giải cực cao ở dải trầm (Bass/Kick) và dải trung (Vocals), đồng thời nén mạnh dải cao để giảm 60% khối lượng phép tính nhân ma trận mà không làm đục tiếng.
* **Duy trì trạng thái ẩn (Stateful Streaming):** Thay vì tính toán lại từ đầu mỗi khung hình, mô hình lưu giữ vector trạng thái của các lớp tích chập nhân quả (Causal Conv) và GRU từ khung trước sang khung sau, giúp lọc sạch giọng hát mà chỉ cần độ trễ cửa sổ ~64–92 ms.

### 3.2. Chiến lược tối ưu hóa suy luận (Inference Optimization)
Để chạy ổn định trên máy cấu hình vừa mà không đẩy GPU/CPU lên mức 100%:
* **Định dạng xuất:** ONNX Runtime (`opset 17+`) kết hợp tối ưu đồ thị tính toán (Graph Optimization Level: `ORT_ENABLE_ALL`).
* **Lượng tử hóa thích ứng phần cứng:**
  * Máy có GPU rời (NVIDIA/AMD/Intel Arc): Chạy **FP16 (Half-Precision)** qua **DirectML** hoặc **CUDA** (tốc độ xử lý mỗi khung chỉ mất ~3–5 ms).
  * Máy chỉ có CPU tầm trung (không có GPU rời): Chạy mô hình đã lượng tử hóa **INT8 Dynamic Quantization** trên các nhân vật lý thông qua thư viện **OpenVINO / ONNX CPU Execution Provider**, giữ mức tải CPU dưới 35%.

---

## 4. Kiến trúc Luồng Tín hiệu & Quản lý Bộ nhớ

```text
[Ứng dụng nguồn: Spotify / Chrome]
       │
       ├──► Tắt tiếng ra loa gốc (IAudioSessionControl::SetMute = true)
       │
       ▼ (WASAPI Application Loopback - 44.1kHz / Float32)
┌─────────────────────────────────────────────────────────────┐
│  AUDIO CAPTURE THREAD (Ưu tiên cao - Time Critical)          │
│  • Đẩy mẫu âm thanh vào Lock-Free Ring Buffer (Input)       │
└──────────────────────────────┬──────────────────────────────┘
                               │ (Mỗi 512 samples ~ 11.6 ms)
                               ▼
┌─────────────────────────────────────────────────────────────┐
│  AI INFERENCE THREAD (Luồng tính toán độc lập)              │
│  • Đọc khung dữ liệu + Trạng thái ẩn (Hidden State Buffer)  │
│  • Suy luận ONNX (Band-SCNet Causal) -> 4 Stems             │
│  • Ghi vào Lock-Free Ring Buffer (Output 4 kênh)            │
└──────────────────────────────┬──────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────┐
│  REAL-TIME MIXER & OUTPUT THREAD (Zero-Allocation)          │
│  • Nhân hệ số Gain / Mute / Solo cho từng Stem              │
│  • Kiểm soát Clock Drift (Dynamic Micro-Resampling)         │
│  • Xuất trực tiếp ra DAC/Loa (WASAPI Event / ASIO)          │
└─────────────────────────────────────────────────────────────┘
```

### Ba nguyên tắc thiết kế đảm bảo độ ổn định tuyệt đối:

1. **Cô lập tiến trình (Per-Process Loopback Isolation):**
   Sử dụng API `ActivateAudioInterfaceAsync` với tham số `AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS` của Windows. Hệ thống chỉ hút âm thanh từ đúng Process ID (PID) của trình duyệt hoặc ứng dụng nghe nhạc được chọn, đồng thời ngắt đường truyền trực tiếp của tiến trình đó ra loa mặc định. Điều này triệt tiêu hoàn toàn tiếng nhạc gốc bị dội (echo) mà không cần cài thêm driver âm thanh ảo (Virtual Audio Cable) phức tạp.
2. **Kiến trúc Zero-Allocation trong vòng lặp âm thanh:**
   Toàn bộ các mảng đệm (`float[]`), tensor đầu vào/đầu ra của ONNX và bộ nhớ trạng thái ẩn được cấp phát cố định một lần duy nhất (Pre-allocated Memory Pool) khi khởi động bài hát. Trong suốt quá trình chạy, tuyệt đối không tạo đối tượng mới để tránh bộ thu gom rác (Garbage Collector - GC) gây khựng âm thanh (audio glitch).
3. **Tự động điều tiết tải (Adaptive Thermal & Load Throttling):**
   Hệ thống giám sát liên tục thời gian suy luận thực tế ($T_{inf}$) của từng khung:
   * Nếu $T_{inf} < 8\text{ ms}$: Chạy ở chế độ **High Purity** (độ phân giải phổ đầy đủ).
   * Nếu máy nóng hoặc người dùng mở tác vụ nặng khiến $T_{inf}$ tiệm cận ngưỡng nguy hiểm ($> 12\text{ ms}$): Tự động chuyển sang nhánh tính toán nhẹ (bỏ qua phân tách dải siêu cao >16 kHz, chỉ giữ nguyên tín hiệu gốc ở dải này) để bảo toàn độ trễ dưới 100 ms không bao giờ bị vỡ tiếng.

---

## 5. Xử lý Các Bài Toán Âm Học Quan Trọng

### 5.1. Bảo toàn pha khi cộng tổng (Phase-Coherent Summing)
Khi người dùng để cả 4 thanh trượt (Vocals, Drums, Bass, Other) ở mức mặc định `0 dB`, âm thanh phát ra phải trung thực như bản gốc:
* Mô hình xuất ra **mặt nạ phức (Complex Ratio Mask - cRM)** thay vì chỉ dự đoán biên độ (Magnitude Mask). Mặt nạ phức giữ nguyên thông tin pha của sóng âm gốc, loại bỏ hoàn toàn tiếng vang kim loại (metallic artifacts) thường gặp ở các mô hình tách nhạc thời gian thực đời cũ.
* Áp dụng ràng buộc bảo toàn năng lượng (Mixture Consistency Layer) ở lớp cuối cùng của mạng nơ-ron: tổng 4 tín hiệu tách ra luôn bằng chính xác tín hiệu đầu vào.

### 5.2. Chống trôi đồng hồ (Clock Drift Compensation)
Nguồn thu từ Windows Loopback và thiết bị phát âm thanh (DAC/Soundcard rời hoặc Bluetooth) sử dụng hai bộ dao động thạch anh độc lập, gây ra sai lệch tốc độ mẫu khoảng 10–50 ppm. Nếu không xử lý, sau 15 phút độ trễ sẽ bị tích lũy vượt quá 100 ms:
* **Giải pháp:** Theo dõi mức lấp đầy trung bình của `Output Ring Buffer`. Khi mức đệm lệch khỏi điểm cân bằng quá $\pm 2\text{ ms}$, bộ nội suy tuyến tính tốc độ cao (Hermite Resampler) sẽ tự động co/giãn tần số lấy mẫu ở mức vi mô (`0.9998x` hoặc `1.0002x`) — hoàn toàn vô hình với tai người nhưng giữ độ trễ cố định vĩnh viễn ở mức ~90 ms.

---

## 6. Tech Stack Khuyên Dùng (Đóng gói gọn nhẹ)

* **Core Engine & Audio DSP:** **C++20** hoặc **C# (.NET 8 Native AOT)** — cho phép biên dịch thẳng ra mã máy, khởi động dưới 0.5 giây và tiêu tốn dưới 60 MB RAM nền.
* **Audio Backend:** **WASAPI** (Windows 10/11 SDK) kết hợp tùy chọn **ASIO** cho người dùng có soundcard thu âm chuyên dụng.
* **AI Inference Runtime:** **ONNX Runtime (C/C++ API)** tích hợp sẵn **DirectML** (chạy mọi dòng card đồ họa trên Windows mà không bắt người dùng cài CUDA Toolkit nặng hàng GB).
* **Giao diện người dùng (UI):** **Avalonia UI** hoặc **WinUI 3** (tắt hiệu ứng đồ họa nặng, giới hạn tốc độ làm tươi thanh đo mức âm lượng VU Meter ở 30–60 FPS để nhường tài nguyên GPU cho AI).

---

## 7. Lộ trình Triển khai & Kiểm thử (Milestones)

* **Giai đoạn 1 — Audio Loopback & Zero-Latency Passthrough (Tuần 1):**
  Xây dựng module bắt âm thanh theo PID ứng dụng, tự động tắt tiếng gốc và phát xuyên qua bộ đệm vòng với độ trễ đo được dưới 25 ms. Kiểm thử độ ổn định khi chạy liên tục 4 giờ.
* **Giai đoạn 2 — Tích hợp Band-SCNet ONNX Streaming (Tuần 2–3):**
  Chuyển đổi mô hình Band-SCNet sang định dạng ONNX Stateful (nhận đầu vào là khung hiện tại + trạng thái ẩn). Tinh chỉnh kích thước bước nhảy (hop size) để đạt điểm tách **SDR > 7.5 dB** với thời gian suy luận dưới 8 ms trên GPU tầm trung.
* **Giai đoạn 3 — Bộ điều tiết tải & Chống lệch nhịp (Tuần 4):**
  Tích hợp thuật toán chống trôi đồng hồ (Clock Drift) và cơ chế tự hạ tải khi CPU/GPU quá tải. Đo kiểm thực tế trên cấu hình chuẩn (Core i5 + GTX 1650 / Iris Xe).
* **Giai đoạn 4 — Hoàn thiện Giao diện & Preset nhanh (Tuần 5):**
  Đóng gói bộ cài đặt gọn nhẹ (< 80 MB bao gồm cả model AI), bổ sung các nút bấm một chạm (*Tắt Vocal / Karaoke*, *Chỉ giữ Trống & Bass*, *Tách Vocal sạch*).
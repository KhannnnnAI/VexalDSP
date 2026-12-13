# Kế Hoạch Khắc Phục & Nâng Cấp Chất Lượng Audio Master
**Dự án:** `Anyma ofc Feat Lisa Bad Angel 1926 Remix Unpublis.wav`  
**Thể loại mục tiêu:** Melodic Techno (Club / DJ Standard)

---

## Phần I: Chẩn Đoán Các Điểm Chưa Chất Lượng Hiện Tại

### 1. Lỗi trên Phổ Tần (Spek Analysis)
* **Vạch nối dọc chia cắt theo chu kỳ (Chunk Stitching Seams):** Xuất hiện hàng loạt đường tối thẳng đứng lặp lại đều đặn mỗi 5–10 giây (rõ tại các mốc `0:10`, `0:20`, `0:30`, `0:40`, `0:50`, `1:00`...). Đây là hệ quả của việc `versatile_audio_super_resolution` cắt audio thành từng đoạn cố định mà thiếu bước trộn gối đầu (Overlap-Add crossfade), gây đứt gãy pha và dễ tạo tiếng "tách" nhỏ hoặc hụt nhịp ngay điểm nối.
* **Nhiễu sọc nhân tạo ở dải siêu cao (16 kHz – 22 kHz):** Quanh mốc **16 kHz** có đường ranh giới ngang mờ (dấu vết cutoff của nguồn nhạc nén trước khi upscale). Phần năng lượng từ **16 kHz lên 22 kHz** có cấu trúc sọc dọc đồng nhất do AI tự sinh thêm (hallucination) thay vì độ suy giảm hài âm tự nhiên, dễ gây cảm giác gắt/xì (harshness) trên loa tweeter công suất lớn.
* **Vân lưới ở vùng trung âm (1 kHz – 4 kHz):** Từ `0:30` đến `4:10`, vùng `1–4 kHz` hiện rõ các sọc ngang dạng lưới/răng lược (comb/banding artifacts) — dấu hiệu vocoder tái tạo lại từ nguồn bitrate thấp, khiến âm thanh thiếu độ mịn và mang màu "nhựa" đặc trưng của AI.
* **Chuẩn xuất file thấp (`44.1 kHz / 16-bit`):** File đầu ra bị chốt ở `44100 Hz, 16-bit`, làm nâng sàn nhiễu lượng tử và hạn chế headroom khi xử lý hậu kỳ hoặc phát trên hệ thống âm thanh lớn.
* **Khoảng lặng thừa quá dài ở cuối bài:** Từ **`4:20` đến `4:44`** (24 giây cuối) không có tín hiệu âm thanh, làm sai lệch thời lượng hiển thị trên phần mềm DJ và kéo giảm chỉ số Integrated LUFS trung bình.

### 2. Lỗi Động Học & Biên Độ (Amplitude Statistics)
* **True Peak vượt ngưỡng an toàn (`-0.33 dBTP`):** `Peak Amplitude` đạt `-0.54 dB`, nhưng `True Peak Amplitude` vọt lên **`-0.37 dBTP`** (kênh trái) và **`-0.33 dBTP`** (kênh phải). Khi phát qua DAC bàn DJ hoặc chuyển mã sang AAC/MP3/Opus, mức này chắc chắn gây **inter-sample clipping** (méo đỉnh sóng giữa các mẫu).
* **Nén quá gắt, mất độ nảy transient (`-6.87 LUFS`):** Integrated Loudness bị đẩy lên **`-6.87 LUFS`** với `Total RMS` ở mức **`-9.15 dB` / `-9.13 dB`** và `Maximum RMS` chạm **`-3.67 dB`**. Hệ số Crest Factor toàn bài chỉ còn **~8.6 dB** và ở đoạn drop chỉ còn **~3.13 dB**. Việc ép limiter quá sâu làm gọt mất đầu transient của kick, khiến nền bass bị bẹt và dễ gây mệt tai.
* **Tồn tại DC Offset (`-0.03 %`):** Cả hai kênh bị lệch điện áp một chiều **`-0.03 %`**, làm lệch tâm dao động màng loa sub và ăn bớt headroom vô ích.
* **Lệch cân bằng động học hai kênh L/R:** Kênh phải có `True Peak` cao hơn kênh trái `0.04 dB`, `Average RMS` cao hơn `0.05 dB` và `Dynamic Range Used` chênh gần **`1 dB`** (`52.85 dB` so với `51.90 dB`), cho thấy dải trầm hoặc phần stereo chưa được kiểm soát chặt.

---

## Phần II: Lộ Trình 6 Bước Khắc Phục & Nâng Cấp Chất Âm

Nguyên tắc cốt lõi: **Không dùng AI để "bịa" toàn bộ dải cao rồi ép âm lượng cực đại.** AI Super-Resolution chỉ đóng vai trò vá lại khung hài âm bị thiếu; độ đấm (punch), độ sáng tự nhiên và chiều sâu phải được tạo ra bằng **cấu trúc hài âm analog (Harmonic Exciter)** và **khoảng thở động học (Dynamic Headroom)** ở khâu Mastering.

### Giai đoạn 1: Kiểm tra file nguồn và chốt điểm cắt tần số (Input Audit)
* **Hành động:** Mở file âm thanh gốc (trước khi qua AI) bằng Spek để xác định đúng ngưỡng tần số bị cắt của bản nguồn (thường là 16 kHz với nguồn nén thấp hoặc 19–20 kHz với nguồn chất lượng khá). Thiết lập tham số cutoff đầu vào của `versatile_audio_super_resolution` khớp đúng mốc này thay vì để mặc định.
* **Kiểm chứng:** Dải tần từ 20 Hz đến mốc cutoff của file gốc giữ nguyên độ chi tiết tự nhiên, không bị biến dạng thành vân lưới.

### Giai đoạn 2: Vá lỗi ghép đoạn và nâng chuẩn xuất file trong AudioSR (Python DSP Pipeline)
* **Hành động:** Chỉnh lại quy trình chia đoạn âm thanh trong script xử lý của `versatile_audio_super_resolution`:
  * Bật cơ chế trộn gối đầu (**Overlap-Add** với độ chồng lấn **25% đến 50%** độ dài mỗi đoạn) kết hợp cửa sổ làm mượt **Hann** hoặc **Raised-Cosine** để triệt tiêu điểm đứt pha giữa các chunk.
  * Cấu hình đầu ra xuất thẳng định dạng WAV **48 kHz / 24-bit** thay vì hạ về 44.1 kHz / 16-bit.
* **Kiểm chứng:** Mở file đầu ra trên Spek 0.8.5 thấy các vạch tối thẳng đứng lặp lại mỗi 5–10 giây biến mất hoàn toàn và thanh thông số báo `48000 Hz, 24 bits`.

### Giai đoạn 3: Triệt tiêu DC Offset, gọt nhiễu sọc và gom tâm sub-bass (Pre-Master Cleanup)
* **Hành động:** Đưa file 48 kHz / 24-bit vào DAW (Adobe Audition) và đặt một **Linear-Phase EQ** ở đầu chuỗi xử lý:
  * Bật bộ lọc **High-Pass tại 22 Hz** (độ dốc 24 dB/oct) để xóa lệch điện áp một chiều.
  * Đặt **Low-Pass dốc nhẹ 12 dB/oct quanh 19.5 kHz** để dọn sạch các sọc dọc nhân tạo ở rìa phổ 20–22 kHz.
  * Chuyển sang chế độ **Mid/Side** và cắt toàn bộ kênh Side dưới **130 Hz** để gom sub-bass về chính giữa.
* **Kiểm chứng:** Quét lại Amplitude Statistics thấy `DC Offset` về `0.00%`, vùng trên 20 kHz sạch nhiễu và năng lượng dải trầm cân bằng đều hai kênh L/R.

### Giai đoạn 4: Làm mịn vân lưới trung âm và tạo độ sáng thật bằng Exciter (Tonal Shaping)
* **Hành động:**
  * Dùng **Dynamic EQ** giảm nhẹ từ **1.5 đến 2.5 dB** tại các dải cộng hưởng gắt trong vùng **1.5 kHz – 4 kHz** để loại bỏ màu âm "nhựa" do vocoder tạo ra.
  * Chèn một **Multiband Harmonic Exciter** (mô phỏng bão hòa Tape hoặc Tube ấm) kích nhẹ hài âm bậc chẵn từ **3 kHz – 12 kHz** với tỷ lệ trộn (Mix) khoảng **10% – 15%** để tạo độ tơi, sáng tự nhiên cho vocal và bộ gõ.
* **Kiểm chứng:** Nghe kiểm tra trên tai nghe kiểm âm và loa monitor ở mức âm lượng lớn không còn hiện tượng xì gắt (harshness), phần cao nghe liền mạch với thân bài.

### Giai đoạn 5: Khôi phục độ nảy Transient và khóa chuẩn Loudness (Dynamic Mastering)
* **Hành động:**
  * Trước bước Limiter, dùng **Transient Shaper** tăng nhẹ Attack khoảng **+1.5 dB** cho vùng low-mid hoặc dùng **Bus Compressor** (Attack chậm 30 ms, Release tự động, Ratio 2:1, mức nén tối đa 1.5 dB) để lấy lại lực nảy cho tiếng kick.
  * Ở bước **True Peak Limiter** cuối chuỗi, bật **4x Oversampling**, khóa trần đầu ra ở **-1.0 dBTP** và giảm Input Gain để đưa Integrated Loudness về quanh **-8.5 LUFS**.
* **Kiểm chứng:** Amplitude Statistics hiển thị `True Peak` tối đa `-1.00 dBTP`, `0` mẫu clip, và khoảng chênh giữa Maximum Peak với Maximum RMS ở đoạn drop đạt tối thiểu `6.0 dB`.

### Giai đoạn 6: Cắt gọn đuôi im lặng và kiểm thử giả lập hệ thống loa lớn (Export & Club QC)
* **Hành động:**
  * Cắt bỏ 24 giây im lặng thừa ở cuối bài (từ `4:20` đến `4:44`), chỉ chừa lại khoảng **1.5 giây** để đuôi reverb tắt hẳn tự nhiên.
  * Xuất bản Master chính ở chuẩn **48 kHz / 24-bit WAV** (nếu cần xuất thêm bản 44.1 kHz / 16-bit cho thiết bị đời cũ thì bắt buộc bật **Dither**).
* **Kiểm chứng:** Thời lượng file gọn ở mốc khoảng `4:21`, tiếng bass đánh chắc không ù rền và bản phối giữ nguyên độ rõ nét khi đẩy âm lượng lớn.

---

## Phần III: Bảng Đối Chiếu Thông Số Trước & Sau Nâng Cấp

| Thông số kỹ thuật | Giá trị hiện tại (Lỗi) | Ngưỡng mục tiêu (Chuẩn Club) | Công cụ / Giải pháp xử lý chính |
| :--- | :--- | :--- | :--- |
| **Định dạng file** | 44.1 kHz / 16-bit | **48 kHz / 24-bit (WAV)** | Cấu hình xuất trực tiếp từ Python AudioSR |
| **Vạch nối phổ tần** | Sọc dọc mỗi 5–10s | **Liền mạch hoàn toàn** | Overlap-Add (25%–50%) + Cửa sổ Hann |
| **Integrated Loudness** | `-6.87 LUFS` (Quá gắt) | **`-8.0` đến `-9.0 LUFS`** | Giảm Input Gain vào Limiter ~1.5–2.0 dB |
| **True Peak tối đa** | `-0.33 dBTP` (Nguy cơ clip) | **`<= -1.0 dBTP`** | True Peak Limiter (bật 4x Oversampling) |
| **Crest Factor (Drop)** | `~3.13 dB` (Bẹt tiếng) | **`>= 6.0 dB`** | Transient Shaper (+1.5 dB Attack) + Giảm nén |
| **DC Offset** | `-0.03 %` | **`0.00 %`** | Linear-Phase High-Pass Filter tại 22 Hz |
| **Cân bằng Stereo trầm** | Lệch ~1 dB Dynamic Range | **Cân bằng tuyệt đối** | Mid/Side EQ cắt kênh Side dưới 130 Hz |
| **Thời lượng thực tế** | Dư 24s im lặng cuối | **Cắt gọn tail còn 1.5s** | Trim waveform từ mốc `4:21.5` |
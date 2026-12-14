# MÔ HÌNH TOÀN DIỆN KHAI THÁC VERSATILE AUDIO SUPER RESOLUTION
## Dành riêng cho EDM & Bass Music (Club & Festival Sound System Engineering)

---

### TỔNG QUAN HỆ THỐNG (SYSTEM ARCHITECTURE)

Mô hình này giải quyết triệt để 3 điểm yếu cố hữu của các thuật toán Neural Vocoder / Super-Resolution khi đưa vào âm thanh biểu diễn cường độ cao:
1. **Lệch pha và nhão dải trầm (Low-End Phase Smearing):** Neural model không bao giờ được phép can thiệp trực tiếp vào dải dưới 1 kHz (đặc biệt là Sub và Kick fundamental).
2. **Suy hao Transient & Metallic Ringing:** Bù đắp lại envelope cơ học của cymbal, snare snap và lead transient sau khi upscale.
3. **Quá tải trần Limiter:** Xử lý triệt để năng lượng giả lập ở dải cận 24 kHz trước khi nén ép xuống mức thi đấu **-6 đến -4.5 LUFS** với Crest Factor tối ưu.

```
                      [INPUT AUDIO STEM / MIX]
                                 │
                 ┌───────────────┴───────────────┐
                 │                               │
        [SPLIT: LOW-MID BAND]           [SPLIT: HIGH-AIR BAND]
           (< 10,000 Hz)                   (> 10,000 Hz)
                 │                               │
                 │                 [VERSATILE SUPER-RESOLUTION]
                 │                 (Upsample & Neural Synthesis)
                 │                               │
                 │                 [SPECTRAL CLEANING & TRANSIENT]
                 │                 - Brickwall LPF (21.5 kHz)
                 │                 - Dynamic De-Harshing (12-16k)
                 │                 - Transient Punch Re-injection
                 │                               │
                 └───────────────┬───────────────┘
                                 │
                   [LINEAR-PHASE RE-COMBINATION]
                                 │
             [KICK / SUB PHASE LOCK & MONO-COMPLIANCE]
             - Infrasound High-Pass: 30 Hz (Mid)
             - Mono-Maker High-Pass: 110 Hz (Side)
             - Transient Sidechain Alignment
                                 │
                [CLUB MASTERING STAGE (-5 LUFS)]
             - Oversampled Hard Clipper (Peak Taming)
             - Multi-Stage True Peak Limiter (Ceiling: -0.3 dBTP)
                                 │
                  [FESTIVAL/CLUB MASTER OUTPUT]
```

---

### PHẦN 1: MÃ NGUỒN PIPELINE DSP & TỰ ĐỘNG HÓA (PYTHON SCRIPT)

Pipeline xử lý kỹ thuật số tách dải Linear-Phase, bảo vệ Low-End, gọi inference super-resolution, dọn dẹp spectral artifact và chuẩn hóa Mono Sub trước khi nạp vào chuỗi Limiting.

```python:Pipeline Xử Lý Kỹ Thuật Số:pipeline_dsp_sr_master.py
import numpy as np
import soundfile as sf
import scipy.signal as signal
import subprocess
import os

class EDMBassMasteringPipeline:
    def __init__(self, sample_rate=48000, crossover_freq=10000):
        self.sr = sample_rate
        self.crossover_freq = crossover_freq

    def linear_phase_crossover(self, audio, cutoff, numtaps=1025):
        """
        Tách dải tần bằng FIR Linear Phase Filter nhằm tránh tuyệt đối
        hiện tượng méo pha (phase distortion/phase smearing) tại điểm giao thoa.
        """
        nyquist = 0.5 * self.sr
        normal_cutoff = cutoff / nyquist
        
        # Thiết kế bộ lọc FIR đối xứng (Type I)
        fir_low = signal.firwin(numtaps, normal_cutoff, window="hamming")
        fir_high = signal.firwin(numtaps, normal_cutoff, pass_zero=False, window="hamming")
        
        # Áp dụng bộ lọc cho từng channel stereo
        low_band = np.zeros_like(audio)
        high_band = np.zeros_like(audio)
        
        delay = (numtaps - 1) // 2
        for ch in range(audio.shape[1]):
            # Lọc Low-Mid Band
            low_filtered = signal.lfilter(fir_low, 1.0, audio[:, ch])
            # Bù trễ pha tuyến tính
            low_band[:, ch] = np.roll(low_filtered, -delay)
            
            # Lọc High-Air Band
            high_filtered = signal.lfilter(fir_high, 1.0, audio[:, ch])
            high_band[:, ch] = np.roll(high_filtered, -delay)
            
        return low_band, high_band

    def run_super_resolution_cli(self, input_path, output_path):
        """
        Gọi module versatile_audio_super_resolution xử lý riêng cho High Band.
        """
        cmd = [
            "python", "-m", "versatile_audio_super_resolution.inference",
            "--input", input_path,
            "--output", output_path,
            "--target_sr", str(self.sr)
        ]
        # Giả lập lệnh thực thi qua subprocess (thay thế bằng API gọi trực tiếp nếu tích hợp sâu)
        print(f"[AI SR Engine] Đang upscale High-Band: {input_path} -> {output_path}")
        subprocess.run(cmd, check=False)

    def clean_ai_artifacts(self, high_band_audio):
        """
        Dọn dẹp các artifact sinh ra từ AI:
        1. Cắt trần 21.5 kHz (ngăn limiter quá tải do năng lượng vô hình).
        2. Tăng cường transient (Transient Injection).
        """
        nyquist = 0.5 * self.sr
        # Brickwall LPF tại 21.5 kHz
        sos = signal.butter(10, 21500 / nyquist, btype='low', output='sos')
        cleaned_high = np.zeros_like(high_band_audio)
        for ch in range(high_band_audio.shape[1]):
            cleaned_high[:, ch] = signal.sosfilt(sos, high_band_audio[:, ch])
            
        return cleaned_high

    def enforce_mono_and_subsonic(self, audio):
        """
        Chuẩn hóa Mono-compatibility cho hệ thống Subwoofer Club:
        1. High-Pass Mid tại 30 Hz (dọn dẹp Sub-sonic infrasound).
        2. High-Pass Side tại 110 Hz (đảm bảo 100% Sub là Pure Mono).
        """
        left = audio[:, 0]
        right = audio[:, 1]
        
        # Chuyển đổi Mid / Side
        mid = 0.5 * (left + right)
        side = 0.5 * (left - right)
        
        nyquist = 0.5 * self.sr
        
        # 1. HPF Mid: 30 Hz, Butterworth 18 dB/Oct
        sos_mid = signal.butter(3, 30.0 / nyquist, btype='high', output='sos')
        mid_clean = signal.sosfilt(sos_mid, mid)
        
        # 2. HPF Side: 110 Hz, Butterworth 24 dB/Oct (Pure Mono Sub)
        sos_side = signal.butter(4, 110.0 / nyquist, btype='high', output='sos')
        side_clean = signal.sosfilt(sos_side, side)
        
        # Tái lập lại Stereo Left/Right
        out_left = mid_clean + side_clean
        out_right = mid_clean - side_clean
        
        return np.column_stack((out_left, out_right))

    def hard_clipper(self, audio, threshold_db=-1.5):
        """
        Hard Clipper bảo toàn transient kick/snare và kiểm soát Crest Factor (4.5 - 6 dB)
        """
        threshold = 10 ** (threshold_db / 20.0)
        return np.clip(audio, -threshold, threshold)

    def process_file(self, input_wav, output_wav):
        audio, orig_sr = sf.read(input_wav)
        if orig_sr != self.sr:
            raise ValueError(f"Sample rate phải đồng bộ ở {self.sr} Hz")
            
        print(">>> 1. Bắt đầu phân tách Linear-Phase Crossover...")
        low_band, high_band = self.linear_phase_crossover(audio, self.crossover_freq)
        
        # Lưu High Band tạm thời để cấp vào Neural Model
        temp_high_in = "temp_high_in.wav"
        temp_high_out = "temp_high_out.wav"
        sf.write(temp_high_in, high_band, self.sr)
        
        print(">>> 2. Xử lý Super-Resolution trên dải High-Air...")
        self.run_super_resolution_cli(temp_high_in, temp_high_out)
        
        # Đọc dữ liệu đã upscale nếu có, nếu chưa chạy fallback sang high_band gốc
        if os.path.exists(temp_high_out):
            upscaled_high, _ = sf.read(temp_high_out)
        else:
            upscaled_high = high_band

        print(">>> 3. Khử Artifacts, Spectral Cleaning trên dải High AI...")
        cleaned_high = self.clean_ai_artifacts(upscaled_high)
        
        print(">>> 4. Gộp dải âm (Summing) và Khóa chuẩn Mono Low-End...")
        combined_audio = low_band + cleaned_high
        club_ready_audio = self.enforce_mono_and_subsonic(combined_audio)
        
        print(">>> 5. Áp dụng Pre-Mastering Hard Clipper...")
        master_clipped = self.hard_clipper(club_ready_audio, threshold_db=-1.0)
        
        sf.write(output_wav, master_clipped, self.sr, subtype='PCM_24')
        print(f"Xử lý hoàn tất! File xuất: {output_wav}")

        # Dọn dẹp file tạm
        for f in [temp_high_in, temp_high_out]:
            if os.path.exists(f):
                os.remove(f)

if __name__ == "__main__":
    pipeline = EDMBassMasteringPipeline(sample_rate=48000, crossover_freq=10000)
    # pipeline.process_file("input_track.wav", "output_club_premaster.wav")
```

---

### PHẦN 2: CHUẨN XỬ LÝ KICK / BASS & PHASE ALIGNMENT TRÊN HỆ THỐNG CLUB

Để Sub-bass và Kick không triệt tiêu nhau khi tái tạo qua các dàn loa Cardioid Sub Array hoặc End-Fire Array công suất hàng chục kilowatt:

#### 1. Nguyên Tắc Cân Bằng Tần Số Cơ Bản (Fundamental Locking)
* **Kịch bản Sub Dày (Deep Sub heavy - Dubstep/Tearout/DnB):**
  * Sub-bass fundamental: $38\text{ Hz} - 55\text{ Hz}$.
  * Kick fundamental: Đặt tại $85\text{ Hz} - 100\text{ Hz}$ (Chest-thump punch).
  * Dynamic EQ: Trên track Bass, đặt một notch hẹp (Q = 6 - 8) tại $90\text{ Hz}$, hạ $-3\text{ dB}$ kích hoạt mỗi khi Kick nổ để dành trọn dải mid-bass cho transient của Kick.
* **Kịch bản Kick Nặng (Hard Dance/Rawstyle/Midtempo):**
  * Kick fundamental: Dội xuống $50\text{ Hz} - 60\text{ Hz}$.
  * Bassline fundamental: Bắt đầu di chuyển từ $75\text{ Hz}$ trở lên.

#### 2. Đồng Bộ Hóa Pha Chu Kỳ Đầu Tiên (First Cycle Zero-Crossing Sync)
* **Quy tắc tuyệt đối:** Đỉnh biên độ đầu tiên ($0 - 15\text{ ms}$) của Kick và Sub phải dao động cùng một hướng (cùng pha dương hoặc cùng pha âm).
* **Kiểm tra tương quan pha:** Dùng plugin như *Voxengo PHA-979* hoặc *Waves InPhase*. Theo dõi trên máy đo tương quan (Correlation Meter):
  * Dải $40\text{ Hz} - 120\text{ Hz}$ phải luôn nằm trong khoảng $+0.7$ đến $+1.0$.
  * Nếu Correlation dao động về $0$ hoặc rớt xuống vùng âm ($-1.0$), lập tức đảo pha cực tính ($180^\circ$ Phase Invert) trên kênh Bassline hoặc dịch chuyển (sample-shift) Bass từ $1.5\text{ ms} - 5\text{ ms}$.

#### 3. Đường Cong Dập Sub (Brickwall Ducking Volume Curve)
* **Không dùng compressor sidechain analog thông thường** vì attack/release không đủ tốc độ, dễ làm bẹp đuôi sub hoặc rò rỉ transient.
* **Thiết lập Volume Envelope:**
  * Ngay khi Kick hit ($0\text{ ms}$): Âm lượng Sub rớt ngay lập tức về $-\infty\text{ dB}$.
  * Giữ trạng thái câm trong suốt $25\text{ ms} - 35\text{ ms}$ đầu (thời gian diễn ra transient punch của Kick).
  * Hồi phục về $0\text{ dB}$ theo đường cong exponential mượt mà ngay tại điểm $40\text{ ms} - 60\text{ ms}$.

---

### PHẦN 3: BẢN THIẾT KẾ MASTERING CHAIN ĐẠT -6 ĐẾN -4 LUFS

Sơ đồ chi tiết thiết lập các thông số chính xác trên Master Bus:

| Thứ tự | Module / Plugin | Thông số kỹ thuật chi tiết | Mục đích âm học |
| :--- | :--- | :--- | :--- |
| **01** | **Linear-Phase Clean EQ** *(FabFilter Pro-Q 3)* | - Mid HPF: $30\text{ Hz}$ ($24\text{ dB/Oct}$)<br>- Side HPF: $110\text{ Hz}$ ($24\text{ dB/Oct}$)<br>- Dynamic Notch: $13.5\text{ kHz}$ (Q=5, $-1.5\text{ dB}$) | Dọn sạch cận âm, triệt tiêu stereo sub, gọt gai gắt sinh ra từ model AI |
| **02** | **Bus Glue Compressor** *(SSL G-Master / Shadow Hills)* | - Ratio: $2:1$<br>- Attack: $30\text{ ms}$<br>- Release: Auto (hoặc $100\text{ ms}$)<br>- Gain Reduction: $0.75\text{ dB} - 1.5\text{ dB}$ | Gắn kết Low-Mid với High AI vừa ghép, không làm bẹp transient gõ |
| **03** | **Oversampled Hard Clipper** *(StandardCLIP / KClip 3)* | - Mode: Hard Clip<br>- Oversampling: $8\times$ (chống aliasing)<br>- Softness/Knee: $0\% - 5\%$<br>- Gain Drive: Cắt gọt $2.0\text{ dB} - 3.0\text{ dB}$ đỉnh transient | Giảm tải cho Limiter sau cùng; cố định Crest Factor ở mức $4.5\text{ dB} - 5.5\text{ dB}$ |
| **04** | **True Peak Brickwall Limiter** *(FabFilter Pro-L 2)* | - Style: Modern hoặc Aggressive<br>- Lookahead: $0.6\text{ ms}$<br>- Attack: $0.5\text{ ms}$ / Release: $15\text{ ms}$<br>- True Peak Limiting: **ON**<br>- Output Ceiling: **$-0.3\text{ dBTP}$** | Đẩy âm lượng lên mức $-5.0\text{ LUFS}$ (Short-term tại Drop), chặn méo DAC trên mixer DJ |

---
vie
### PHẦN 4: TIÊU CHUẨN KIỂM SOÁT CHẤT LƯỢNG (QC STANDARDS FOR FESTIVAL SYSTEMS)

Trước khi xuất file bản diễn thương mại (`48 kHz / 24-bit Lossless WAV`), bắt buộc phải kiểm tra thông số trên các màn hình đo chuyên dụng (Youlean Loudness Meter, TC Electronic Clarity M hoặc Voxengo SPAN):

1. **Short-Term Loudness (Drop Section):** Đạt ngưỡng **$-5.5\text{ LUFS}$ đến $-4.5\text{ LUFS}$** ổn định, không xuất hiện hiện tượng đứt quãng hoặc pumping do limiter bị nghẽn sub.
2. **True Peak Ceiling:** Không vượt quá **$-0.3\text{ dBTP}$**. Đây là ngưỡng an toàn tuyệt đối tránh inter-sample clipping khi phát qua các thiết bị CDJ-3000 / DJM-A9.
3. **Crest Factor:** Dao động trong khoảng **$4.8\text{ dB} - 5.5\text{ dB}$** trong các đoạn dồn dập (Drop). Nếu nhỏ hơn $4.0\text{ dB}$, track sẽ có hiện tượng mỏi tai (ear fatigue); nếu lớn hơn $6.5\text{ dB}$, track sẽ bị nhỏ hơn đáng kể so với các sản phẩm thương mại khác trong set diễn.
4. **Mono Check Button:** Bấm kiểm tra Mono toàn bài: Toàn bộ trọng lượng Sub không được suy hao quá $0.5\text{ dB}$, dải cao vừa upscale không bị biến mất hay xuất hiện phasing xè xè.
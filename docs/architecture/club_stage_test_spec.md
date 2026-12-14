 Kế Hoạch Chuẩn Hóa Module "Club Test" (Kiến Trúc Kết Hợp Python & C#)

## 1. Mục tiêu
Chuyển đổi tính năng **Test** từ việc nghe phát lại cảm tính thành một quy trình kiểm định âm học nhất quán:
* Loại bỏ ảo giác tâm lý do chênh lệch âm lượng (**Loudness Bias**).
* Phát hiện sớm các lỗi nhiễu tần số cao hoặc gắt tiếng do thuật toán **AI Upscale** sinh ra.
* Dự đoán chính xác độ phản hồi của bản phối khi phát trên hệ thống loa PA công suất lớn tại Club/Festival.
* Tận dụng sức mạnh xử lý AI/DSP của **Python** ở tầng Backend và độ trễ thấp của **C# (NAudio/NWaves)** ở tầng giao diện phát nhạc theo thời gian thực.

---

## 2. Chuẩn hóa Bộ Thông số Kỹ thuật (Club QC Benchmarks)
Hệ thống cần tích hợp bộ đo lường tự động và hiển thị cảnh báo nếu bản phối vượt quá ngưỡng an toàn cho nhạc Club/Festival:

| Chỉ số đo lường | Ngưỡng chuẩn Club | Mục đích kiểm định | Công cụ đo (Python / C#) |
| :--- | :--- | :--- | :--- |
| **Integrated Loudness** | `-8.0` đến `-6.0 LUFS` | Đảm bảo độ lớn cạnh tranh khi chơi set DJ; cảnh báo nếu vượt quá `-5.5 LUFS` gây bệt tiếng. | `pyloudnorm` (Python) / Bộ lọc K-weighting tự viết (C#) |
| **True Peak** | `-1.0` đến `-0.3 dBTP` | Ngăn chặn méo tín hiệu (clipping) khi đi qua bộ xử lý DSP/Limiter của dàn loa sự kiện. | Oversampling 4x + `numpy.max` (Python) / `NAudio` (C#) |
| **Crest Factor (Độ động)** | `6 dB` – `9 dB` | Đảm bảo tiếng Kick giữ được lực đấm (punch), không bị nén phẳng mất độ nảy. | Chênh lệch giữa `True Peak` và `RMS/LUFS` |
| **Phase Correlation** | Trên `+0.5` (toàn dải) và trên `+0.85` (dưới `120Hz`) | Tránh hiện tượng triệt tiêu dải trầm khi hệ thống loa Club đấu nối ở chế độ Mono. | `NWaves` Hilbert Transform / Tích vô hướng L-R |
| **AI High-Freq Ratio** | Chênh lệch dải `16kHz–22kHz` so với `4kHz–10kHz` | Phát hiện sớm hiện tượng chói gắt (harshness) hoặc nhiễu kim loại do thuật toán Upscale sinh ra. | `librosa` / `scipy.fft` (Python) hoặc `NWaves.Fft` (C#) |

---

## 3. Chuẩn hóa Chuỗi Tín hiệu & Các Chế độ Kiểm âm
Để kết quả kiểm tra giữa các bài nhạc luôn đồng nhất, đường đi tín hiệu (Signal Chain) trong phần Test tuân thủ 3 nguyên tắc:

1. **Khóa cân bằng âm lượng (Loudness-Matched A/B):** Tự động tính toán và bù trừ mức Gain để tín hiệu *Original (Trước xử lý)*, *Mastered (Sau xử lý)* và *Club Sim* luôn chênh nhau không quá `±0.2 LUFS` khi người dùng bấm chuyển đổi.
2. **Chuyển mạch không trễ (Zero-Latency Crossfade):** Áp dụng đường cong chuyển đổi mượt trong `15ms` khi bật/tắt các bộ lọc để tránh tiếng nổ tách (click/pop).
3. **4 Kịch bản Kiểm âm Cố định (Standardized Presets):**
   * **Main Dancefloor (Sweet Spot):** Kích hoạt IR không gian lớn (RT60 khoảng `1.0s – 1.2s`), tỷ lệ `75% Dry / 25% Wet` kết hợp Crossfeed tai nghe (`12%`).
   * **Sub-Bass & Low-End Stress:** Áp dụng bộ lọc thông thấp cắt tại `150Hz` kèm mô phỏng cộng hưởng góc phòng để soi độ rền (boomy) giữa Kick và Sub-bass.
   * **High-SPL PA Harshness Check:** Mô phỏng đáp tuyến loa Line Array ở mức âm lượng lớn (nhấn nhẹ vùng `2.5kHz – 5kHz` và trên `12kHz`) để bắt lỗi chói gắt từ AI Upscale.
   * **Mono Club Sum:** Cộng gộp hai kênh `L + R` (giảm `-6dB`) để kiểm tra hiện tượng lệch pha và hụt năng lượng.

---

## 4. Kiến Trúc Kết Hợp Python & C#

```text
[File Nhạc Gốc] 
       │
       ▼
┌──────────────────────────────────────────────────────────┐
│ TẦNG 1: PYTHON BACKEND (AI Upscale, Mastering & QC Scan) │
│  • AI Upscale (Tái tạo dải cao 16kHz - 22kHz)            │
│  • Mastering Chain (Spotify Pedalboard + VST3/Limiter)   │
│  • Đo LUFS (pyloudnorm) & Tính Auto-Gain bù trừ A/B      │
│  • Xuất file tạm (Mastered.wav) + File báo cáo QC.json   │
└──────────────────────┬───────────────────────────────────┘
                       │ (IPC / Local File / Named Pipe)
                       ▼
┌──────────────────────────────────────────────────────────┐
│ TẦNG 2: C# DESKTOP UI (Real-time Club Test & Playback)   │
│  • NAudio (WASAPI/ASIO) quản lý luồng phát độ trễ thấp   │
│  • Nút chuyển A/B tức thì (Original vs Mastered)         │
│  • NWaves (OlaBlockConvolver) chạy IR giả lập loa Club   │
│  • Bộ lọc IIR (Solo Sub <150Hz, Mono Sum, Crossfeed)     │
└──────────────────────────────────────────────────────────┘
```

### 4.1. Chuẩn hóa File Cấu hình Trung gian (`qc_metadata.json`)
Python sẽ xuất kèm file JSON này để C# tự động cân bằng âm lượng khi người dùng bấm chuyển đổi A/B hoặc bật giả lập loa Club:

```json
{
  "track_info": {
    "sample_rate": 48000,
    "bit_depth": 24
  },
  "loudness_matching": {
    "original_lufs": -11.4,
    "mastered_lufs": -6.8,
    "ab_compensation_gain_db": -4.6,
    "true_peak_dbtp": -0.5,
    "phase_correlation_sub": 0.94
  },
  "qc_warnings": [
    {
      "code": "AI_HF_HARSHNESS",
      "severity": "warning",
      "message": "Năng lượng dải 16kHz-20kHz tăng +4.2dB sau khi Upscale, nên kiểm tra bằng preset High-SPL."
    }
  ],
  "club_presets": [
    {
      "id": "main_dancefloor",
      "name": "Main Dancefloor (Sweet Spot)",
      "ir_file": "assets/ir/dancefloor_48k.wav",
      "wet_ratio": 0.25,
      "makeup_gain_db": -1.2,
      "crossfeed": 0.12
    },
    {
      "id": "sub_stress",
      "name": "Sub-Bass & Low-End (<150Hz)",
      "ir_file": "assets/ir/sub_room_48k.wav",
      "wet_ratio": 0.35,
      "makeup_gain_db": -2.0,
      "lowpass_hz": 150
    }
  ]
}
```

---

## 5. Mã Nguồn Triển Khai Mẫu (Python & C#)

### 5.1. Backend Python: Xử lý Mastering, Nạp VST3 & Tính Auto-Gain (`backend_processor.py`)
Sử dụng **Spotify Pedalboard** (có thể gọi thẳng plugin VST3 miễn phí hoặc dùng bộ xử lý tích hợp) và **pyloudnorm**:

```python
import json
import numpy as np
import pyloudnorm as pyln
from pedalboard import Pedalboard, Compressor, Limiter, HighShelfFilter, load_plugin
from pedalboard.io import AudioFile

def measure_lufs(audio_data: np.ndarray, sample_rate: int) -> float:
    meter = pyln.Meter(sample_rate)
    # pyloudnorm yêu cầu shape (samples, channels)
    return float(meter.integrated_loudness(audio_data.T))

def process_and_analyze(original_path: str, upscaled_path: str, output_master_path: str, qc_json_path: str):
    with AudioFile(original_path) as f_orig:
        orig_audio = f_orig.read(f_orig.frames)
        sr = f_orig.samplerate

    with AudioFile(upscaled_path) as f_up:
        up_audio = f_up.read(f_up.frames)

    # Chuỗi Mastering (Có thể thay thế bằng load_plugin("path/to/free_limiter.vst3"))
    mastering_board = Pedalboard([
        HighShelfFilter(cutoff_frequency_hz=16000, gain_db=-1.5), # Làm mượt dải cao sau AI Upscale
        Compressor(threshold_db=-12.0, ratio=2.5, attack_ms=10.0, release_ms=100.0),
        Limiter(threshold_db=-0.5, release_ms=50.0)
    ])

    mastered_audio = mastering_board(up_audio, sr)

    # Xuất file Mastered 24-bit WAV để C# phát real-time
    with AudioFile(output_master_path, "w", sr, mastered_audio.shape[0], bit_depth=24) as f_out:
        f_out.write(mastered_audio)

    # Tính toán chỉ số QC và mức bù âm lượng A/B
    orig_lufs = measure_lufs(orig_audio, sr)
    mast_lufs = measure_lufs(mastered_audio, sr)
    true_peak_db = float(20 * np.log10(np.max(np.abs(mastered_audio)) + 1e-12))

    qc_report = {
        "sample_rate": sr,
        "original_lufs": round(orig_lufs, 2),
        "mastered_lufs": round(mast_lufs, 2),
        "ab_compensation_gain_db": round(orig_lufs - mast_lufs, 2),
        "true_peak_dbtp": round(true_peak_db, 2)
    }

    with open(qc_json_path, "w", encoding="utf-8") as jf:
        json.dump(qc_report, jf, indent=2, ensure_ascii=False)

    return qc_report
```

### 5.2. Frontend C#: Bộ Giả Lập Loa Club Real-time (`ClubTestSampleProvider.cs`)
Tích hợp vào luồng phát **NAudio** (`ISampleProvider`) kết hợp thuật toán tích chập theo khối **NWaves** (`OlaBlockConvolver`) xử lý độc lập 2 kênh Stereo:

```csharp
using System;
using NAudio.Wave;
using NWaves.Filters.BiQuad;
using NWaves.Operations.Convolution;

public class ClubTestSampleProvider : ISampleProvider
{
    private readonly ISampleProvider _source;
    private readonly OlaBlockConvolver _convolverLeft;
    private readonly OlaBlockConvolver _convolverRight;
    private readonly LowPassFilter _subFilterLeft;
    private readonly LowPassFilter _subFilterRight;

    public bool IsClubSimEnabled { get; set; } = false;
    public bool IsMonoSumEnabled { get; set; } = false;
    public bool IsSubSoloEnabled { get; set; } = false;
    public float WetRatio { get; set; } = 0.25f;
    public float MakeupGainLinear { get; set; } = 1.0f;

    public WaveFormat WaveFormat => _source.WaveFormat;

    public ClubTestSampleProvider(ISampleProvider source, float[] irLeft, float[] irRight)
    {
        _source = source;
        int fftSize = 2048;

        // Khởi tạo bộ xử lý tích chập (Convolution) cho 2 kênh Stereo
        _convolverLeft = new OlaBlockConvolver(irLeft, fftSize);
        _convolverRight = new OlaBlockConvolver(irRight, fftSize);

        // Khởi tạo bộ lọc thông thấp tại 150Hz để soi dải Sub-bass
        double normalizedFreq = 150.0 / source.WaveFormat.SampleRate;
        _subFilterLeft = new LowPassFilter(normalizedFreq);
        _subFilterRight = new LowPassFilter(normalizedFreq);
    }

    public int Read(float[] buffer, int offset, int count)
    {
        int samplesRead = _source.Read(buffer, offset, count);
        int frames = samplesRead / 2; // Giả định tín hiệu Stereo (2 channels)

        if (frames == 0) return 0;

        float[] dryL = new float[frames];
        float[] dryR = new float[frames];
        float[] wetL = new float[frames];
        float[] wetR = new float[frames];

        // Tách kênh Trái / Phải
        for (int i = 0; i < frames; i++)
        {
            dryL[i] = buffer[offset + i * 2];
            dryR[i] = buffer[offset + i * 2 + 1];
        }

        // Chạy Convolution nếu bật giả lập loa Club
        if (IsClubSimEnabled)
        {
            _convolverLeft.Process(dryL, wetL);
            _convolverRight.Process(dryR, wetR);
        }

        float dryRatio = 1.0f - WetRatio;

        for (int i = 0; i < frames; i++)
        {
            float outL = IsClubSimEnabled ? (dryL[i] * dryRatio + wetL[i] * WetRatio) * MakeupGainLinear : dryL[i];
            float outR = IsClubSimEnabled ? (dryR[i] * dryRatio + wetR[i] * WetRatio) * MakeupGainLinear : dryR[i];

            // Chế độ soi dải trầm dưới 150Hz
            if (IsSubSoloEnabled)
            {
                outL = _subFilterLeft.Process(outL);
                outR = _subFilterRight.Process(outR);
            }

            // Chế độ gộp Mono kiểm tra triệt tiêu pha
            if (IsMonoSumEnabled)
            {
                float mono = (outL + outR) * 0.5f;
                outL = mono;
                outR = mono;
            }

            buffer[offset + i * 2] = outL;
            buffer[offset + i * 2 + 1] = outR;
        }

        return samplesRead;
    }
}
```

---

## 6. Lộ trình Triển khai Kỹ thuật (4 Giai đoạn)

1. **Giai đoạn 1 — Chuẩn hóa Kho IR & File JSON Giao tiếp:** Tiền xử lý 4 file Impulse Response chuẩn `24-bit / 48kHz` (cắt pre-delay, chuẩn hóa đỉnh `-6 dBFS`) và thống nhất cấu trúc `qc_metadata.json` giữa Python và C#.
2. **Giai đoạn 2 — Tích hợp Đo lường QC trên Python:** Cài đặt `pedalboard` và `pyloudnorm` vào pipeline xử lý sau bước AI Upscale để tự động đo LUFS, True Peak và xuất file bù âm lượng.
3. **Giai đoạn 3 — Xây dựng Bộ Phát A/B & Club Sim trên C#:** Tích hợp `NAudio` và `NWaves` vào giao diện Desktop, hỗ trợ chuyển đổi không trễ giữa *Original (đã bù Gain)*, *Mastered* và *Club Simulator*.
4. **Giai đoạn 4 — Hoàn thiện Công cụ Soi Lỗi & Blind Test:** Bổ sung các nút chuyển nhanh (*Solo Sub <150Hz*, *Mono Sum*), hiển thị cảnh báo nếu vượt ngưỡng Club QC và thêm chế độ nghe mù (*Blind A/B*) để đánh giá khách quan trước khi xuất file cuối cùng.
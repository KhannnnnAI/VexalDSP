using System;
using Avalonia.Media;

namespace VexalDSP.Studio.Models;

/// <summary>
/// One ~5.0 ms (240-sample) MiniMeters waveform slice: true asymmetric min/max per channel,
/// RMS core, smoothed 3-band tone position, and packed 7-band rainbow colors.
/// </summary>
public struct WaveMicroSlice
{
    public float MinL, MaxL, MinR, MaxR;
    public float RmsL, RmsR;
    public float ToneL, ToneR;
    public int Color7L, Color7R;
}

/// <summary>
/// Unified 42 FPS Real-Time Audio Analysis Packet streamed from AudioDspAnalyzerCore
/// (driven by either StudioAudioPlayer File A/B/C OR Windows WASAPI System Loopback).
/// </summary>
public sealed class AudioAnalysisFrame
{
    public static readonly AudioAnalysisFrame Empty = new();

    public int SampleRate { get; init; } = 48000;

    /// <summary>96 linear frequency bands spanning 0 .. 24 kHz normalized [0..1] (Linear RTA).</summary>
    public float[] Spectrum96 { get; init; } = new float[96];

    /// <summary>96 linear peak-hold values [0..1].</summary>
    public float[] PeakHold96 { get; init; } = new float[96];

    /// <summary>Dedicated crisp 2048-pt STFT (42.7 ms) linear spectrogram slice spanning 0 .. 24 kHz [0..1] (zero 1.36s blur!).</summary>
    public float[] SpectrogramLinear256 { get; init; } = new float[256];

    /// <summary>512 linear frequency bands spanning 0 .. 24 kHz normalized [0..1] (High-Res Linear Spectrum).</summary>
    public float[] LinearSpectrum256 { get; init; } = new float[512];
    public float[] LinearPeakHold256 { get; init; } = new float[512];
    public float[] LinearRawDb256 { get; init; } = CreateDefaultDb(512);
    public float[] LinearMid256 { get; init; } = new float[512];
    public float[] LinearSide256 { get; init; } = new float[512];
    public float[] LinearLeft256 { get; init; } = new float[512];
    public float[] LinearRight256 { get; init; } = new float[512];

    /// <summary>128 logarithmic frequency bands spanning 25 Hz .. 24 kHz normalized [0..1] (legacy compatibility).</summary>
    public float[] LogSpectrum128 { get; init; } = new float[128];

    /// <summary>128 logarithmic peak-hold trace [0..1].</summary>
    public float[] LogPeakHold128 { get; init; } = new float[128];

    /// <summary>128 logarithmic Mid &amp; Side spectra [0..1] (legacy compatibility).</summary>
    public float[] LogMid128 { get; init; } = new float[128];
    public float[] LogSide128 { get; init; } = new float[128];

    /// <summary>
    /// High-resolution 512-point logarithmic spectrum (20 Hz .. 24 kHz, ~50 pts/octave = 4 pts/semitone!)
    /// with Catmull-Rom low-end interpolation, fractional-octave smoothing, and selectable slope/tilt.
    /// </summary>
    public float[] LogSpectrum256 { get; init; } = new float[512];
    public float[] LogPeakHold256 { get; init; } = new float[512];
    public float[] LogRawDb256 { get; init; } = CreateDefaultDb(512);
    public float[] LogMid256 { get; init; } = new float[512];
    public float[] LogSide256 { get; init; } = new float[512];
    public float[] LogLeft256 { get; init; } = new float[512];
    public float[] LogRight256 { get; init; } = new float[512];

    /// <summary>Normalized [0..1] plot position of the dominant peak for the MiniMeters peak dot marker.</summary>
    public float PeakNormX { get; init; }
    public float PeakNormY { get; init; }

    /// <summary>Zero-crossing stabilized waveform samples (512 samples) for Mono &amp; Stereo Dual-Trace Oscilloscope.</summary>
    public float[] OscSamples { get; init; } = new float[512];
    public float[] OscSamplesL { get; init; } = new float[512];
    public float[] OscSamplesR { get; init; } = new float[512];

    /// <summary>Stereo L/R sample pairs [-1..1] for the rotated 45-degree Lissajous / Polar Vectorscope.</summary>
    public float[] VectorL { get; init; } = new float[256];
    public float[] VectorR { get; init; } = new float[256];

    /// <summary>Block peaks [0..1], spectral centroid [0..1], and vivid 7-band L/R colors for Multiband Scrolling Waveform.</summary>
    public float WavePeakL { get; init; }
    public float WavePeakR { get; init; }
    public float SpectralCentroidNorm { get; init; }
    public Color WaveColor7L { get; init; } = Color.Parse("#22D3EE");
    public Color WaveColor7R { get; init; } = Color.Parse("#22D3EE");

    /// <summary>All ~5.0 ms micro-slices captured since the previous frame.</summary>
    public WaveMicroSlice[] WaveSlices { get; set; } = Array.Empty<WaveMicroSlice>();

    /// <summary>Broadcast-grade ITU-R BS.1770-4 / EBU R128 K-Weighted Loudness &amp; Mastering Meter Telemetry.</summary>
    public float PeakDbL { get; init; } = -72f;
    public float PeakDbR { get; init; } = -72f;
    public float RmsDbL { get; init; } = -72f;
    public float RmsDbR { get; init; } = -72f;
    public float PeakHoldDbL { get; init; } = -72f;
    public float PeakHoldDbR { get; init; } = -72f;
    public float TruePeakDbtp { get; init; } = -72f;
    public float MomentaryLufs { get; init; } = -70f;
    public float ShortTermLufs { get; init; } = -70f;
    public float IntegratedLufs { get; init; } = -70f;
    public float RmsFastDb { get; init; } = -72f;
    public float PhaseCorrelation { get; init; } = 1.0f;
    public float StereoBalance { get; init; } // -1.0 = Full Left, 0.0 = Center, +1.0 = Full Right
    public bool IsClipped { get; init; }

    /// <summary>Parabolic-interpolated dominant FFT peak pitch readout: "-11.68dB | 186.13Hz | F#3 + 10 Cents".</summary>
    public double PeakFreqHz { get; init; }
    public float PeakDb { get; init; } = -96f;
    public string PeakPitchReadout { get; init; } = "-inf dB | -- Hz | --";

    /// <summary>Real-time detected tempo (BPM) from low-band onset autocorrelation (0 if silent/undetermined).</summary>
    public float LiveBpm { get; init; }

    public bool IsActive { get; init; }

    private static float[] CreateDefaultDb(int len)
    {
        var arr = new float[len];
        Array.Fill(arr, -120f);
        return arr;
    }

    private static readonly string[] NoteNames =
    {
        "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"
    };

    public static string FormatNoteAndCents(double freqHz)
    {
        if (freqHz < 16.0 || freqHz > 24000.0 || double.IsNaN(freqHz))
            return "--";

        double midiFloat = 69.0 + 12.0 * Math.Log2(freqHz / 440.0);
        int midiNearest = (int)Math.Round(midiFloat);
        int cents = (int)Math.Round((midiFloat - midiNearest) * 100.0);
        int noteIdx = ((midiNearest % 12) + 12) % 12;
        int octave = (midiNearest / 12) - 1;
        string sign = cents >= 0 ? "+" : "-";
        return $"{NoteNames[noteIdx]}{octave} {sign} {Math.Abs(cents)} Cents";
    }

    public static string FormatPitchLine(float db, double freqHz)
    {
        if (db <= -95f || freqHz < 18.0)
            return "-inf dB | -- Hz | --";
        return $"{db:F2}dB | {freqHz:F2}Hz | {FormatNoteAndCents(freqHz)}";
    }
}

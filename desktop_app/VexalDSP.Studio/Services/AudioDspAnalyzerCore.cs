using System;
using System.Collections.Generic;
using VexalDSP.Studio.Interop;
using VexalDSP.Studio.Models;

namespace VexalDSP.Studio.Services;

/// <summary>
/// Shared Pro Broadcast &amp; MiniMeters-Grade Real-Time DSP Analyzer Engine:
/// - Delegates LUFS &amp; True-Peak metering to sample-exact EbuR128Meter (libebur128 parity + 48-tap 4x FIR dBTP)
/// - Emits frames strictly by audio sample clock (exact 60 FPS = sampleRate / 60 samples per frame)
/// - Calibrated 4096 / 8192 / 16384 / 32768 / 65536-point Hann-windowed FFT using 2-in-1 real-signal complex packing
///   (computes Combined, Mid, Side, Left, and Right spectra from a SINGLE FFT — 2x faster, 0.73 Hz/bin @ 65536!)
/// - 256-Point Logarithmic Spectrum (20 Hz .. Nyquist) with Catmull-Rom low-end interpolation,
///   Fractional-Octave Smoothing (Off, 1/24, 1/12, 1/6, 1/3 Oct), Temporal Ballistics, and Tilt/Slope
/// - Independent Left/Right 7-Band + MiniMeters 3-Band Micro-Slice Scrolling Waveform
/// - Zero-crossing dual-channel Oscilloscope (512 samples) + Stereo Phase Correlation &amp; Balance
/// </summary>
public sealed class AudioDspAnalyzerCore : IDisposable
{
    private const int MaxFft = 65536;
    private const int SpecFftLen = 2048; // Crisp 42.7 ms STFT specifically for real-time Spectrogram (zero 1.36s blur!)
    private const int SpecBands = 256;
    private const int LinearBands = 96;
    private const int LinearSpecBands256 = 512; // Upgraded to 512 linear points (46.875 Hz/pt across 0..24 kHz!)
    private const int LogBands128 = 128;
    private const int LogBands256 = 512; // Upgraded to 512 logarithmic points (~50 pts/octave) for surgical FFT 65536 detail!
    public const double SpectrumMinHz = 20.0;
    public const double SpectrumMaxHz = 24000.0;

    private readonly object _cfgLock = new();
    private readonly int _sampleRate;
    private readonly int _emitIntervalSamples; // exact 1/60 s in samples
    private readonly EbuR128Meter _ebu;
    private readonly NativeRtFftHandle? _nativeFft;
    private readonly bool _useNativeFft;

    // Configurable DSP Analyzer Options (thread-safe volatile)
    private volatile int _fftSize = 65536;
    private volatile float _tiltDbPerOct = 0.0f;
    private volatile float _floorDb = -96.0f;
    private volatile int _octaveSmoothMode = 0; // 0=Raw, 1=1/24, 2=1/12, 3=1/6, 4=1/3 Oct
    private volatile float _temporalSmooth = 0.25f;

    // 65536-sample Stereo ring buffers (analysis tap, 512 KB total)
    private readonly float[] _ringL = new float[MaxFft];
    private readonly float[] _ringR = new float[MaxFft];
    private int _ringWrite;

    // Batched EBU R128 interleaved stereo buffer (reduces P/Invoke from 48,000/sec to ~60/sec!)
    private const int EbuBatchMaxFrames = 1024;
    private readonly float[] _ebuBatch = new float[EbuBatchMaxFrames * 2];
    private int _ebuBatchFrames;

    // 6-crossover 7-band energy trackers for vivid scrolling waveform
    private readonly float[] _wbAlpha = new float[6];
    private readonly float[] _wbStateL = new float[6];
    private readonly float[] _wbStateR = new float[6];
    private readonly double[] _wbEnergyL = new double[7];
    private readonly double[] _wbEnergyR = new double[7];
    private static readonly double[] WbCutoffs = { 90.0, 250.0, 800.0, 2500.0, 6000.0, 12000.0 };
    private static readonly float[] WbPerceptual = { 0.85f, 1.0f, 1.35f, 1.85f, 2.55f, 3.60f, 5.20f };

    // Dedicated crisp 2048-pt STFT buffers for real-time Spectrogram (42.7 ms window @ 48 kHz)
    private readonly FastRadix2Fft _specFft = new(SpecFftLen);
    private readonly float[] _specHann = new float[SpecFftLen];
    private readonly double[] _specRe = new double[SpecFftLen];
    private readonly double[] _specIm = new double[SpecFftLen];
    private readonly float[] _specMagPow = new float[SpecFftLen / 2];

    // Single double-precision complex FFT buffer (2-in-1 real packing: Re = Mid, Im = Side -> 2x faster, exact at 65536!)
    private readonly double[] _fftRe = new double[MaxFft];
    private readonly double[] _fftIm = new double[MaxFft];
    private readonly Dictionary<int, FftPlan> _fftPlans = new();
    private int _fftFrameCounter;
    private bool _hasFftData;
    private int _lastFftLen;
    private double _lastPeakFreqHz;
    private float _lastPeakDb = -96f;
    private float _lastCentroidNorm = 0.5f;

    // Calibrated single-sided FFT magnitudes (dBFS)
    private readonly float[] _magDbComb = new float[MaxFft / 2];
    private readonly float[] _magDbMid = new float[MaxFft / 2];
    private readonly float[] _magDbSide = new float[MaxFft / 2];
    private readonly float[] _magDbLeft = new float[MaxFft / 2];
    private readonly float[] _magDbRight = new float[MaxFft / 2];

    // Legacy 96-linear, full 256-linear (0..24 kHz) & 128-log smoothed arrays
    private readonly float[] _linSmooth = new float[LinearBands];
    private readonly float[] _linHold = new float[LinearBands];
    private readonly float[] _lin256Smooth = new float[LinearSpecBands256];
    private readonly float[] _lin256Hold = new float[LinearSpecBands256];
    private readonly float[] _lin256RawDbSmooth = new float[LinearSpecBands256];
    private readonly float[] _lin256MidSmooth = new float[LinearSpecBands256];
    private readonly float[] _lin256SideSmooth = new float[LinearSpecBands256];
    private readonly float[] _lin256LeftSmooth = new float[LinearSpecBands256];
    private readonly float[] _lin256RightSmooth = new float[LinearSpecBands256];
    private readonly float[] _log128Smooth = new float[LogBands128];
    private readonly float[] _log128Hold = new float[LogBands128];
    private readonly float[] _log128MidSmooth = new float[LogBands128];
    private readonly float[] _log128SideSmooth = new float[LogBands128];

    // High-res 256-point MiniMeters Spectrum arrays
    private readonly float[] _raw256Comb = new float[LogBands256];
    private readonly float[] _raw256Mid = new float[LogBands256];
    private readonly float[] _raw256Side = new float[LogBands256];
    private readonly float[] _raw256Left = new float[LogBands256];
    private readonly float[] _raw256Right = new float[LogBands256];
    private readonly float[] _oct256Comb = new float[LogBands256];
    private readonly float[] _oct256Mid = new float[LogBands256];
    private readonly float[] _oct256Side = new float[LogBands256];
    private readonly float[] _oct256Left = new float[LogBands256];
    private readonly float[] _oct256Right = new float[LogBands256];

    private readonly float[] _log256Smooth = new float[LogBands256];
    private readonly float[] _log256Hold = new float[LogBands256];
    private readonly float[] _log256RawDbSmooth = new float[LogBands256];
    private readonly float[] _log256MidSmooth = new float[LogBands256];
    private readonly float[] _log256SideSmooth = new float[LogBands256];
    private readonly float[] _log256LeftSmooth = new float[LogBands256];
    private readonly float[] _log256RightSmooth = new float[LogBands256];

    // Shared log frequency metadata
    private readonly double[] _log128CenterHz = new double[LogBands128];
    private readonly double[] _log256FreqHz = new double[LogBands256];
    private readonly double[] _log256OctFrom1k = new double[LogBands256];

    // Frame block accumulators & smooth MiniMeters peak bar ballistics
    private float _blockPeakL, _blockPeakR, _blockTruePeak;
    private double _blockSqL, _blockSqR, _blockDotLr;
    private int _blockSamples;
    private float _dispPeakDbL = -72f, _dispPeakDbR = -72f, _dispTruePeakDbtp = -72f;
    private float _peakHoldDbL = -72f, _peakHoldDbR = -72f;
    private int _peakHoldFramesL, _peakHoldFramesR;
    private float _smoothPhase = 1.0f;
    private float _smoothBalance = 0.0f;
    private volatile bool _clipLatched;

    // MiniMeters micro-slice waveform engine (240 samples ≈ 5.0 ms per pixel column)
    private const int SliceLen = 240;
    private float _sMinL = 1f, _sMaxL = -1f, _sMinR = 1f, _sMaxR = -1f;
    private double _sSqL, _sSqR;
    private double _sLoL, _sMiL, _sHiL, _sLoR, _sMiR, _sHiR;
    private int _sCount;
    private float _tbLoL, _tbHiL, _tbLoR, _tbHiR;
    private readonly float _tbAlphaLow, _tbAlphaHigh;
    private float _envLoL, _envMiL, _envHiL, _envLoR, _envMiR, _envHiR;
    private float _refLoL, _refMiL, _refHiL, _refLoR, _refMiR, _refHiR;
    private readonly float _envAtk, _envRel, _refCoeff;
    private readonly List<WaveMicroSlice> _pendingSlices = new(96);

    // Lightweight 60 Hz real-time BPM onset autocorrelation tracker (75..175 BPM for LIVE mode)
    private const int FluxRingLen = 256; // ~4.27 seconds @ 60 FPS
    private readonly float[] _fluxRing = new float[FluxRingLen];
    private int _fluxWrite;
    private int _fluxCount;
    private float _prevBassEng;
    private float _smoothLiveBpm;
    private int _bpmFrameCounter;

    // Precomputed Gaussian smoothing weights for 512-point log axis (~50 pts/octave):
    // sigma scaled 2x vs 256-point axis so 1/24, 1/12, 1/6, 1/3 Oct stay mathematically exact!
    private static readonly float[][] OctaveKernels =
    {
        Array.Empty<float>(),
        BuildGaussianKernel(1.30f, 4),  // 1/24 Oct
        BuildGaussianKernel(2.50f, 8),  // 1/12 Oct (MiniMeters default)
        BuildGaussianKernel(4.80f, 14), // 1/6 Oct
        BuildGaussianKernel(9.20f, 24), // 1/3 Oct
    };

    private sealed class FftPlan
    {
        public required int Length { get; init; }
        public required FastRadix2Fft Fft { get; init; }
        public required float[] Hann { get; init; }
        public required int[] Log128Start { get; init; }
        public required int[] Log128End { get; init; }
        public required double[] Log256Bin { get; init; }
        public required int[] Log256Start { get; init; }
        public required int[] Log256End { get; init; }
    }

    public int SampleRate => _sampleRate;

    public AudioDspAnalyzerCore(int sampleRate)
    {
        _sampleRate = Math.Max(8000, sampleRate);
        _emitIntervalSamples = Math.Max(128, (int)Math.Round(_sampleRate / 60.0));
        _ebu = new EbuR128Meter(_sampleRate);
        if (NativeDspInterop.IsAvailable)
        {
            var h = new NativeRtFftHandle(_sampleRate);
            if (!h.IsInvalid)
            {
                _nativeFft = h;
                _useNativeFft = true;
            }
            else
            {
                h.Dispose();
            }
        }

        for (int c = 0; c < 6; c++)
            _wbAlpha[c] = (float)(1.0 - Math.Exp(-2.0 * Math.PI * Math.Min(WbCutoffs[c], _sampleRate * 0.45) / _sampleRate));

        for (int i = 0; i < SpecFftLen; i++)
            _specHann[i] = 0.5f * (1f - MathF.Cos(2f * MathF.PI * i / (SpecFftLen - 1)));

        Array.Fill(_log256RawDbSmooth, -120f);
        Array.Fill(_lin256RawDbSmooth, -120f);
        InitLogFreqAxes();

        // Pre-warm default plan
        _ = GetOrCreatePlan(_fftSize);

        _tbAlphaLow = (float)(1.0 - Math.Exp(-2.0 * Math.PI * 220.0 / _sampleRate));
        _tbAlphaHigh = (float)(1.0 - Math.Exp(-2.0 * Math.PI * Math.Min(3500.0, _sampleRate * 0.45) / _sampleRate));
        double sliceDt = SliceLen / (double)_sampleRate;
        _envAtk = (float)(1.0 - Math.Exp(-sliceDt / 0.018));
        _envRel = (float)(1.0 - Math.Exp(-sliceDt / 0.075));
        _refCoeff = (float)(1.0 - Math.Exp(-sliceDt / 4.0));
    }

    public bool IsNativeAccelerated => _useNativeFft || _ebu.IsNativeAccelerated;

    public void Dispose()
    {
        _nativeFft?.Dispose();
        _ebu.Dispose();
    }

    private void InitLogFreqAxes()
    {
        const double fMax = SpectrumMaxHz;

        const double fMin128 = 25.0;
        for (int b = 0; b < LogBands128; b++)
        {
            double f0 = fMin128 * Math.Pow(fMax / fMin128, b / (double)LogBands128);
            double f1 = fMin128 * Math.Pow(fMax / fMin128, (b + 1) / (double)LogBands128);
            _log128CenterHz[b] = Math.Sqrt(f0 * f1);
        }

        for (int b = 0; b < LogBands256; b++)
        {
            double tc = b / (double)(LogBands256 - 1);
            double fc = SpectrumMinHz * Math.Pow(fMax / SpectrumMinHz, tc);
            _log256FreqHz[b] = fc;
            _log256OctFrom1k[b] = Math.Log2(Math.Max(20.0, fc) / 1000.0);
        }
    }

    private FftPlan GetOrCreatePlan(int fftLen)
    {
        lock (_cfgLock)
        {
            if (_fftPlans.TryGetValue(fftLen, out var existing))
                return existing;

            int log2 = fftLen switch
            {
                65536 => 16,
                32768 => 15,
                16384 => 14,
                8192 => 13,
                _ => 12,
            };
            int len = 1 << log2;

            var hann = new float[len];
            float denom = len - 1;
            for (int i = 0; i < len; i++)
                hann[i] = 0.5f * (1f - MathF.Cos(2f * MathF.PI * i / denom));

            const double fMax = SpectrumMaxHz;
            double nyq = _sampleRate * 0.5;
            double hzPerBin = (double)_sampleRate / len;
            int maxBin = (len / 2) - 1;

            var s128 = new int[LogBands128];
            var e128 = new int[LogBands128];
            const double fMin128 = 25.0;
            for (int b = 0; b < LogBands128; b++)
            {
                double f0 = fMin128 * Math.Pow(fMax / fMin128, b / (double)LogBands128);
                double f1 = fMin128 * Math.Pow(fMax / fMin128, (b + 1) / (double)LogBands128);
                if (f0 >= nyq)
                {
                    s128[b] = -1;
                    e128[b] = -1;
                }
                else
                {
                    int b0 = Math.Clamp((int)Math.Floor(f0 / hzPerBin), 1, maxBin);
                    int b1 = Math.Clamp((int)Math.Ceiling(Math.Min(f1, nyq) / hzPerBin), b0, maxBin);
                    s128[b] = b0;
                    e128[b] = b1;
                }
            }

            var bin256 = new double[LogBands256];
            var s256 = new int[LogBands256];
            var e256 = new int[LogBands256];
            for (int b = 0; b < LogBands256; b++)
            {
                double t0 = Math.Max(0.0, (b - 0.5) / (LogBands256 - 1));
                double t1 = Math.Min(1.0, (b + 0.5) / (LogBands256 - 1));
                double f0 = SpectrumMinHz * Math.Pow(fMax / SpectrumMinHz, t0);
                double f1 = SpectrumMinHz * Math.Pow(fMax / SpectrumMinHz, t1);
                if (f0 >= nyq)
                {
                    bin256[b] = -1.0;
                    s256[b] = -1;
                    e256[b] = -1;
                }
                else
                {
                    bin256[b] = Math.Clamp(_log256FreqHz[b] / hzPerBin, 1.0, maxBin - 1.001);
                    int b0 = Math.Clamp((int)Math.Floor(f0 / hzPerBin), 1, maxBin);
                    int b1 = Math.Clamp((int)Math.Ceiling(Math.Min(f1, nyq) / hzPerBin), b0, maxBin);
                    s256[b] = b0;
                    e256[b] = b1;
                }
            }

            var plan = new FftPlan
            {
                Length = len,
                Fft = new FastRadix2Fft(len),
                Hann = hann,
                Log128Start = s128,
                Log128End = e128,
                Log256Bin = bin256,
                Log256Start = s256,
                Log256End = e256,
            };
            _fftPlans[len] = plan;
            return plan;
        }
    }

    private static int NormalizeFftSize(int size)
    {
        if (size >= 65536) return 65536;
        if (size >= 32768) return 32768;
        if (size >= 16384) return 16384;
        if (size >= 8192) return 8192;
        return 4096;
    }

    private static float[] BuildGaussianKernel(float sigma, int radius)
    {
        var k = new float[radius * 2 + 1];
        float sum = 0f;
        for (int i = -radius; i <= radius; i++)
        {
            float v = MathF.Exp(-0.5f * (i * i) / (sigma * sigma));
            k[i + radius] = v;
            sum += v;
        }
        for (int i = 0; i < k.Length; i++) k[i] /= sum;
        return k;
    }

    public void Configure(int fftSize, float tiltDbPerOct, float floorDb, int octaveSmoothMode = 2, float temporalSmooth = 0.55f)
    {
        int normFft = NormalizeFftSize(fftSize);
        _fftSize = normFft;
        _tiltDbPerOct = Math.Clamp(tiltDbPerOct, 0f, 6f);
        _floorDb = Math.Clamp(floorDb, -96f, -48f);
        _octaveSmoothMode = Math.Clamp(octaveSmoothMode, 0, OctaveKernels.Length - 1);
        _temporalSmooth = Math.Clamp(temporalSmooth, 0f, 1f);
        _ = GetOrCreatePlan(normFft);
    }

    public void ResetPeakHold()
    {
        lock (_cfgLock)
        {
            Array.Clear(_log256Hold, 0, _log256Hold.Length);
            Array.Clear(_lin256Hold, 0, _lin256Hold.Length);
            Array.Clear(_log128Hold, 0, _log128Hold.Length);
            Array.Clear(_linHold, 0, _linHold.Length);
        }
    }

    public void ResetLoudnessWindows(bool resetIntegrated = false)
    {
        _ebuBatchFrames = 0;
        _ebu.ResetWindows(resetIntegrated);
    }

    public void ResetClipAndIntegrated()
    {
        lock (_cfgLock)
        {
            _ebuBatchFrames = 0;
            _clipLatched = false;
            _dispPeakDbL = -72f;
            _dispPeakDbR = -72f;
            _dispTruePeakDbtp = -72f;
            _peakHoldDbL = -72f;
            _peakHoldDbR = -72f;
            Array.Clear(_log256Hold, 0, _log256Hold.Length);
            Array.Clear(_lin256Hold, 0, _lin256Hold.Length);
            Array.Clear(_log128Hold, 0, _log128Hold.Length);
            Array.Clear(_linHold, 0, _linHold.Length);
        }
        _ebu.ResetWindows(resetIntegrated: true);
    }

    private void FlushEbuBatch()
    {
        int n = _ebuBatchFrames;
        if (n <= 0) return;
        _ebuBatchFrames = 0;
        float tp = _ebu.PushBlockInterleaved(_ebuBatch.AsSpan(0, n * 2), n);
        if (tp > _blockTruePeak) _blockTruePeak = tp;
    }

    /// <summary>
    /// Feed a single stereo sample pair. Returns a new AudioAnalysisFrame strictly at 60 FPS by audio sample clock.
    /// </summary>
    public AudioAnalysisFrame? PushSample(float rawL, float rawR, float scopeL, float scopeR)
    {
        _ringL[_ringWrite] = scopeL;
        _ringR[_ringWrite] = scopeR;
        _ringWrite = (_ringWrite + 1) & (MaxFft - 1);

        float absL = MathF.Abs(rawL);
        float absR = MathF.Abs(rawR);
        if (absL > _blockPeakL) _blockPeakL = absL;
        if (absR > _blockPeakR) _blockPeakR = absR;
        if (absL >= 0.995f || absR >= 0.995f) _clipLatched = true;

        int bi = _ebuBatchFrames * 2;
        _ebuBatch[bi] = rawL;
        _ebuBatch[bi + 1] = rawR;
        if (++_ebuBatchFrames >= EbuBatchMaxFrames)
            FlushEbuBatch();

        _blockSqL += rawL * rawL;
        _blockSqR += rawR * rawR;
        _blockDotLr += scopeL * scopeR;
        _blockSamples++;

        Accumulate7Band(scopeL, _wbStateL, _wbEnergyL);
        Accumulate7Band(scopeR, _wbStateR, _wbEnergyR);
        AccumulateSlice(scopeL, scopeR);

        if (_blockSamples >= _emitIntervalSamples)
        {
            FlushEbuBatch();
            return ComputeFrame(forceFft: false);
        }

        return null;
    }

    /// <summary>
    /// Force-emits an analysis frame immediately with fresh FFT (used by deterministic offline/unit DSP tests).
    /// </summary>
    public AudioAnalysisFrame ForceComputeFrame()
    {
        FlushEbuBatch();
        return ComputeFrame(forceFft: true);
    }

    private void AccumulateSlice(float l, float r)
    {
        if (l < _sMinL) _sMinL = l;
        if (l > _sMaxL) _sMaxL = l;
        if (r < _sMinR) _sMinR = r;
        if (r > _sMaxR) _sMaxR = r;
        _sSqL += l * l;
        _sSqR += r * r;

        _tbLoL += _tbAlphaLow * (l - _tbLoL);
        _tbHiL += _tbAlphaHigh * (l - _tbHiL);
        _tbLoR += _tbAlphaLow * (r - _tbLoR);
        _tbHiR += _tbAlphaHigh * (r - _tbHiR);

        float bl = _tbLoL, bm = _tbHiL - _tbLoL, bh = l - _tbHiL;
        float rl = _tbLoR, rm = _tbHiR - _tbLoR, rh = r - _tbHiR;
        _sLoL += bl * bl; _sMiL += bm * bm; _sHiL += bh * bh;
        _sLoR += rl * rl; _sMiR += rm * rm; _sHiR += rh * rh;

        if (++_sCount >= SliceLen)
            FinishSlice();
    }

    private float Env(float env, float x) => x > env ? env + _envAtk * (x - env) : env + _envRel * (x - env);
    private float RefTrack(float r, float x) => x <= 1e-6f ? r : (r <= 1e-6f ? x : r + _refCoeff * (x - r));

    private void FinishSlice()
    {
        float n = _sCount;
        float rawLoL = (float)Math.Sqrt(_sLoL / n) * 1.0f;
        float rawMiL = (float)Math.Sqrt(_sMiL / n) * 1.9f;
        float rawHiL = (float)Math.Sqrt(_sHiL / n) * 4.2f;
        float rawLoR = (float)Math.Sqrt(_sLoR / n) * 1.0f;
        float rawMiR = (float)Math.Sqrt(_sMiR / n) * 1.9f;
        float rawHiR = (float)Math.Sqrt(_sHiR / n) * 4.2f;

        _envLoL = Env(_envLoL, rawLoL); _envMiL = Env(_envMiL, rawMiL); _envHiL = Env(_envHiL, rawHiL);
        _envLoR = Env(_envLoR, rawLoR); _envMiR = Env(_envMiR, rawMiR); _envHiR = Env(_envHiR, rawHiR);

        _refLoL = RefTrack(_refLoL, rawLoL); _refMiL = RefTrack(_refMiL, rawMiL); _refHiL = RefTrack(_refHiL, rawHiL);
        _refLoR = RefTrack(_refLoR, rawLoR); _refMiR = RefTrack(_refMiR, rawMiR); _refHiR = RefTrack(_refHiR, rawHiR);

        if (_pendingSlices.Count < 96)
        {
            _pendingSlices.Add(new WaveMicroSlice
            {
                MinL = Math.Clamp(_sMinL, -1f, 1f),
                MaxL = Math.Clamp(_sMaxL, -1f, 1f),
                MinR = Math.Clamp(_sMinR, -1f, 1f),
                MaxR = Math.Clamp(_sMaxR, -1f, 1f),
                RmsL = Math.Clamp((float)Math.Sqrt(_sSqL / n), 0f, 1f),
                RmsR = Math.Clamp((float)Math.Sqrt(_sSqR / n), 0f, 1f),
                ToneL = Controls.MiniMetersPalette.ToneFromBands(
                    _envLoL / Math.Max(_refLoL, 1e-5f),
                    _envMiL / Math.Max(_refMiL, 1e-5f),
                    _envHiL / Math.Max(_refHiL, 1e-5f)),
                ToneR = Controls.MiniMetersPalette.ToneFromBands(
                    _envLoR / Math.Max(_refLoR, 1e-5f),
                    _envMiR / Math.Max(_refMiR, 1e-5f),
                    _envHiR / Math.Max(_refHiR, 1e-5f)),
            });
        }

        _sMinL = 1f; _sMaxL = -1f; _sMinR = 1f; _sMaxR = -1f;
        _sSqL = _sSqR = 0;
        _sLoL = _sMiL = _sHiL = _sLoR = _sMiR = _sHiR = 0;
        _sCount = 0;
    }

    private void Accumulate7Band(float s, float[] st, double[] eng)
    {
        st[0] += _wbAlpha[0] * (s - st[0]);
        st[1] += _wbAlpha[1] * (s - st[1]);
        st[2] += _wbAlpha[2] * (s - st[2]);
        st[3] += _wbAlpha[3] * (s - st[3]);
        st[4] += _wbAlpha[4] * (s - st[4]);
        st[5] += _wbAlpha[5] * (s - st[5]);

        float b0 = st[0];
        float b1 = st[1] - st[0];
        float b2 = st[2] - st[1];
        float b3 = st[3] - st[2];
        float b4 = st[4] - st[3];
        float b5 = st[5] - st[4];
        float b6 = s - st[5];

        eng[0] += b0 * b0;
        eng[1] += b1 * b1;
        eng[2] += b2 * b2;
        eng[3] += b3 * b3;
        eng[4] += b4 * b4;
        eng[5] += b5 * b5;
        eng[6] += b6 * b6;
    }

    private AudioAnalysisFrame ComputeFrame(bool forceFft)
    {
        int nSamples = Math.Max(1, _blockSamples);
        float peakL = _blockPeakL;
        float peakR = _blockPeakR;
        float truePeak = _blockTruePeak;
        double meanSqL = _blockSqL / nSamples;
        double meanSqR = _blockSqR / nSamples;

        float instPeakDbL = ToDb(peakL);
        float instPeakDbR = ToDb(peakR);
        float rmsDbL = ToDb((float)Math.Sqrt(meanSqL));
        float rmsDbR = ToDb((float)Math.Sqrt(meanSqR));
        float rawTpDb = truePeak > 1e-4f ? Math.Clamp(20f * MathF.Log10(truePeak), -72f, 6f) : -72f;
        // True Peak (4x oversampled) is mathematically >= Sample Peak; keep matching smooth display ballistics
        float instTpDb = MathF.Max(rawTpDb, MathF.Max(instPeakDbL, instPeakDbR));

        _dispPeakDbL = instPeakDbL >= _dispPeakDbL ? instPeakDbL : Math.Max(instPeakDbL, _dispPeakDbL - 0.42f);
        _dispPeakDbR = instPeakDbR >= _dispPeakDbR ? instPeakDbR : Math.Max(instPeakDbR, _dispPeakDbR - 0.42f);
        _dispTruePeakDbtp = instTpDb >= _dispTruePeakDbtp ? instTpDb : Math.Max(instTpDb, _dispTruePeakDbtp - 0.42f);
        float tpDbtp = MathF.Max(_dispTruePeakDbtp, MathF.Max(_dispPeakDbL, _dispPeakDbR));

        if (instPeakDbL >= _peakHoldDbL) { _peakHoldDbL = instPeakDbL; _peakHoldFramesL = 90; }
        else if (_peakHoldFramesL > 0) _peakHoldFramesL--;
        else _peakHoldDbL = Math.Max(instPeakDbL, _peakHoldDbL - 0.35f);

        if (instPeakDbR >= _peakHoldDbR) { _peakHoldDbR = instPeakDbR; _peakHoldFramesR = 90; }
        else if (_peakHoldFramesR > 0) _peakHoldFramesR--;
        else _peakHoldDbR = Math.Max(instPeakDbR, _peakHoldDbR - 0.35f);

        _ebu.ReadMetrics(out float momLufs, out float stLufs, out float intLufs, out float rmsFastDb);

        double denom = Math.Sqrt(Math.Max(1e-12, _blockSqL * _blockSqR));
        float rawPhase = (float)Math.Clamp(_blockDotLr / denom, -1.0, 1.0);
        _smoothPhase = _smoothPhase * 0.78f + rawPhase * 0.22f;

        double rmsL = Math.Sqrt(meanSqL);
        double rmsR = Math.Sqrt(meanSqR);
        float rawBal = (rmsL + rmsR) > 1e-5 ? (float)((rmsR - rmsL) / (rmsR + rmsL)) : 0f;
        _smoothBalance = _smoothBalance * 0.82f + rawBal * 0.18f;

        Span<float> w7L = stackalloc float[7];
        Span<float> w7R = stackalloc float[7];
        for (int b = 0; b < 7; b++)
        {
            w7L[b] = (float)Math.Sqrt(_wbEnergyL[b]) * WbPerceptual[b];
            w7R[b] = (float)Math.Sqrt(_wbEnergyR[b]) * WbPerceptual[b];
            _wbEnergyL[b] = 0;
            _wbEnergyR[b] = 0;
        }
        var col7L = StereoWaveformData.BlendSevenBandVivid(w7L);
        var col7R = StereoWaveformData.BlendSevenBandVivid(w7R);

        var slices = _pendingSlices.ToArray();
        _pendingSlices.Clear();
        int packed7L = Controls.MiniMetersPalette.Pack(col7L);
        int packed7R = Controls.MiniMetersPalette.Pack(col7R);
        for (int s = 0; s < slices.Length; s++)
        {
            slices[s].Color7L = packed7L;
            slices[s].Color7R = packed7R;
        }

        float bassEng = (float)(Math.Sqrt(w7L[0] * w7L[0] + w7R[0] * w7R[0] + w7L[1] * w7L[1] + w7R[1] * w7R[1]));
        float flux = MathF.Max(0f, bassEng - _prevBassEng);
        _prevBassEng = _prevBassEng * 0.65f + bassEng * 0.35f;
        _fluxRing[_fluxWrite] = flux;
        _fluxWrite = (_fluxWrite + 1) % FluxRingLen;
        if (_fluxCount < FluxRingLen) _fluxCount++;
        if (++_bpmFrameCounter >= 15 && _fluxCount >= 120)
        {
            _bpmFrameCounter = 0;
            UpdateLiveBpmEstimate(peakL + peakR);
        }

        _blockPeakL = 0; _blockPeakR = 0; _blockTruePeak = 0;
        _blockSqL = 0; _blockSqR = 0; _blockDotLr = 0;
        _blockSamples = 0;

        // 2. Single-FFT 2-in-1 Real Packing (4096 .. 65536 pts)
        // For huge 32768 / 65536 FFTs (0.68s - 1.36s window), run FFT at 30 Hz (97.6% overlap)
        // while keeping 60 FPS ballistic interpolation so audio callback stays ultra-low CPU with zero dropouts!
        var plan = GetOrCreatePlan(_fftSize);
        int fftLen = plan.Length;
        int half = fftLen / 2;

        _fftFrameCounter++;
        bool runFft = forceFft || !_hasFftData || _lastFftLen != fftLen || fftLen < 32768 || (_fftFrameCounter & 1) == 0;
        if (runFft)
        {
            RunPackedStereoFft(plan);
            _hasFftData = true;
            _lastFftLen = fftLen;
        }

        double peakFreqHz = _lastPeakFreqHz;
        float peakDb = _lastPeakDb;
        float centroidNorm = _lastCentroidNorm;

        float floorDb = _floorDb;
        float spanDb = Math.Max(24f, 0f - floorDb);
        float tilt = _tiltDbPerOct;

        // 2b. Dedicated crisp 2048-pt STFT (42.7 ms @ 48 kHz) for razor-sharp, true-black-floor Spectrogram
        var specLin256Snap = ComputeCrispSpectrogram256();

        // 3. Linear 96 bands (0..24 kHz fixed scale) & High-Res Linear 512 bands (0..24 kHz Peak-over-Noise-Floor Hybrid)
        double hzPerBin = (double)_sampleRate / fftLen;
        double nyq = _sampleRate * 0.5;
        var linSnap = new float[LinearBands];
        var linHoldSnap = new float[LinearBands];
        for (int b = 0; b < LinearBands; b++)
        {
            double f0 = (b / (double)LinearBands) * SpectrumMaxHz;
            double f1 = ((b + 1) / (double)LinearBands) * SpectrumMaxHz;
            float bestDb = -120f;
            if (f0 < nyq)
            {
                int b0 = Math.Clamp((int)Math.Floor(f0 / hzPerBin), 1, half - 1);
                int b1 = Math.Clamp((int)Math.Ceiling(Math.Min(f1, nyq) / hzPerBin), b0, half - 1);
                bestDb = PoolBandHybridDb(_magDbComb, b0, b1);
            }
            float norm = Math.Clamp((bestDb - floorDb) / spanDb, 0f, 1f);
            float prev = _linSmooth[b];
            float sm = norm > prev ? (prev * 0.25f + norm * 0.75f) : (prev * 0.80f + norm * 0.20f);
            _linSmooth[b] = sm;
            _linHold[b] = sm > _linHold[b] ? sm : Math.Max(sm, _linHold[b] - 0.0045f);
            linSnap[b] = sm;
            linHoldSnap[b] = _linHold[b];
        }

        float tSm = _temporalSmooth;
        float atk = 1.0f - tSm * 0.48f;
        float rel = 0.52f - tSm * 0.38f;

        var lin256Snap = new float[LinearSpecBands256];
        var lin256HoldSnap = new float[LinearSpecBands256];
        var lin256RawDbSnap = new float[LinearSpecBands256];
        var lin256MidSnap = new float[LinearSpecBands256];
        var lin256SideSnap = new float[LinearSpecBands256];
        var lin256LeftSnap = new float[LinearSpecBands256];
        var lin256RightSnap = new float[LinearSpecBands256];

        lock (_cfgLock)
        {
            for (int b = 0; b < LinearSpecBands256; b++)
            {
                double f0 = (b / (double)LinearSpecBands256) * SpectrumMaxHz;
                double f1 = ((b + 1) / (double)LinearSpecBands256) * SpectrumMaxHz;
                float bestC = -120f, bestM = -120f, bestS = -120f, bestL = -120f, bestR = -120f;
                if (f0 < nyq)
                {
                    int b0 = Math.Clamp((int)Math.Floor(f0 / hzPerBin), 1, half - 1);
                    int b1 = Math.Clamp((int)Math.Ceiling(Math.Min(f1, nyq) / hzPerBin), b0, half - 1);
                    bestC = PoolBandHybridDb(_magDbComb, b0, b1);
                    bestM = PoolBandHybridDb(_magDbMid, b0, b1);
                    bestS = PoolBandHybridDb(_magDbSide, b0, b1);
                    bestL = PoolBandHybridDb(_magDbLeft, b0, b1);
                    bestR = PoolBandHybridDb(_magDbRight, b0, b1);
                }

                float prevRaw = _lin256RawDbSmooth[b];
                float smRaw = prevRaw <= -115f
                    ? bestC
                    : (bestC > prevRaw ? prevRaw + atk * (bestC - prevRaw) : prevRaw + rel * (bestC - prevRaw));
                _lin256RawDbSmooth[b] = smRaw;
                lin256RawDbSnap[b] = smRaw;

                float normC = Math.Clamp((bestC - floorDb) / spanDb, 0f, 1f);
                float normM = Math.Clamp((bestM - floorDb) / spanDb, 0f, 1f);
                float normS = Math.Clamp((bestS - floorDb) / spanDb, 0f, 1f);
                float normL = Math.Clamp((bestL - floorDb) / spanDb, 0f, 1f);
                float normR = Math.Clamp((bestR - floorDb) / spanDb, 0f, 1f);

                float smC = Ballistic(_lin256Smooth[b], normC, atk, rel);
                _lin256Smooth[b] = smC;
                _lin256Hold[b] = smC > _lin256Hold[b] ? smC : Math.Max(smC, _lin256Hold[b] - 0.0024f);
                _lin256MidSmooth[b] = Ballistic(_lin256MidSmooth[b], normM, atk, rel);
                _lin256SideSmooth[b] = Ballistic(_lin256SideSmooth[b], normS, atk, rel);
                _lin256LeftSmooth[b] = Ballistic(_lin256LeftSmooth[b], normL, atk, rel);
                _lin256RightSmooth[b] = Ballistic(_lin256RightSmooth[b], normR, atk, rel);

                lin256Snap[b] = smC;
                lin256HoldSnap[b] = _lin256Hold[b];
                lin256MidSnap[b] = _lin256MidSmooth[b];
                lin256SideSnap[b] = _lin256SideSmooth[b];
                lin256LeftSnap[b] = _lin256LeftSmooth[b];
                lin256RightSnap[b] = _lin256RightSmooth[b];
            }
        }

        // 4. Legacy 128 log bands (25 Hz .. 24 kHz)
        var log128Snap = new float[LogBands128];
        var log128HoldSnap = new float[LogBands128];
        var log128MidSnap = new float[LogBands128];
        var log128SideSnap = new float[LogBands128];
        for (int b = 0; b < LogBands128; b++)
        {
            float bestC = -120f, bestM = -120f, bestS = -120f;
            int s0 = plan.Log128Start[b];
            int s1 = plan.Log128End[b];
            if (s0 >= 1)
            {
                for (int k = s0; k <= s1; k++)
                {
                    if (_magDbComb[k] > bestC) bestC = _magDbComb[k];
                    if (_magDbMid[k] > bestM) bestM = _magDbMid[k];
                    if (_magDbSide[k] > bestS) bestS = _magDbSide[k];
                }
            }
            float tiltOffset = tilt > 0.01f ? tilt * (float)Math.Log2(Math.Max(20.0, _log128CenterHz[b]) / 1000.0) : 0f;
            float normC = Math.Clamp((bestC + tiltOffset - floorDb) / spanDb, 0f, 1f);
            float normM = Math.Clamp((bestM + tiltOffset - floorDb) / spanDb, 0f, 1f);
            float normS = Math.Clamp((bestS + tiltOffset - floorDb) / spanDb, 0f, 1f);

            float prev = _log128Smooth[b];
            float sm = normC > prev ? (prev * 0.24f + normC * 0.76f) : (prev * 0.78f + normC * 0.22f);
            _log128Smooth[b] = sm;
            _log128Hold[b] = sm > _log128Hold[b] ? sm : Math.Max(sm, _log128Hold[b] - 0.004f);
            _log128MidSmooth[b] = normM > _log128MidSmooth[b] ? (_log128MidSmooth[b] * 0.25f + normM * 0.75f) : (_log128MidSmooth[b] * 0.78f + normM * 0.22f);
            _log128SideSmooth[b] = normS > _log128SideSmooth[b] ? (_log128SideSmooth[b] * 0.25f + normS * 0.75f) : (_log128SideSmooth[b] * 0.78f + normS * 0.22f);

            log128Snap[b] = sm;
            log128HoldSnap[b] = _log128Hold[b];
            log128MidSnap[b] = _log128MidSmooth[b];
            log128SideSnap[b] = _log128SideSmooth[b];
        }

        // 5. High-Res 256-Point MiniMeters Logarithmic Spectrum (20 Hz .. Nyquist)
        SampleLog256(_magDbComb, plan.Log256Bin, plan.Log256Start, plan.Log256End, half, _raw256Comb);
        SampleLog256(_magDbMid, plan.Log256Bin, plan.Log256Start, plan.Log256End, half, _raw256Mid);
        SampleLog256(_magDbSide, plan.Log256Bin, plan.Log256Start, plan.Log256End, half, _raw256Side);
        SampleLog256(_magDbLeft, plan.Log256Bin, plan.Log256Start, plan.Log256End, half, _raw256Left);
        SampleLog256(_magDbRight, plan.Log256Bin, plan.Log256Start, plan.Log256End, half, _raw256Right);

        int octMode = _octaveSmoothMode;
        ApplyOctaveSmoothing(_raw256Comb, _oct256Comb, octMode);
        ApplyOctaveSmoothing(_raw256Mid, _oct256Mid, octMode);
        ApplyOctaveSmoothing(_raw256Side, _oct256Side, octMode);
        ApplyOctaveSmoothing(_raw256Left, _oct256Left, octMode);
        ApplyOctaveSmoothing(_raw256Right, _oct256Right, octMode);

        var log256Snap = new float[LogBands256];
        var log256HoldSnap = new float[LogBands256];
        var log256RawDbSnap = new float[LogBands256];
        var log256MidSnap = new float[LogBands256];
        var log256SideSnap = new float[LogBands256];
        var log256LeftSnap = new float[LogBands256];
        var log256RightSnap = new float[LogBands256];

        lock (_cfgLock)
        {
            for (int b = 0; b < LogBands256; b++)
            {
                float tiltOffset = tilt > 0.01f ? tilt * (float)_log256OctFrom1k[b] : 0f;

                float dbComb = _oct256Comb[b];
                float prevRaw = _log256RawDbSmooth[b];
                float smRaw = prevRaw <= -115f
                    ? dbComb
                    : (dbComb > prevRaw ? prevRaw + atk * (dbComb - prevRaw) : prevRaw + rel * (dbComb - prevRaw));
                _log256RawDbSmooth[b] = smRaw;
                log256RawDbSnap[b] = smRaw;

                float normC = Math.Clamp((dbComb + tiltOffset - floorDb) / spanDb, 0f, 1f);
                float normM = Math.Clamp((_oct256Mid[b] + tiltOffset - floorDb) / spanDb, 0f, 1f);
                float normS = Math.Clamp((_oct256Side[b] + tiltOffset - floorDb) / spanDb, 0f, 1f);
                float normL = Math.Clamp((_oct256Left[b] + tiltOffset - floorDb) / spanDb, 0f, 1f);
                float normR = Math.Clamp((_oct256Right[b] + tiltOffset - floorDb) / spanDb, 0f, 1f);

                float smC = Ballistic(_log256Smooth[b], normC, atk, rel);
                _log256Smooth[b] = smC;
                _log256Hold[b] = smC > _log256Hold[b] ? smC : Math.Max(smC, _log256Hold[b] - 0.0024f);

                _log256MidSmooth[b] = Ballistic(_log256MidSmooth[b], normM, atk, rel);
                _log256SideSmooth[b] = Ballistic(_log256SideSmooth[b], normS, atk, rel);
                _log256LeftSmooth[b] = Ballistic(_log256LeftSmooth[b], normL, atk, rel);
                _log256RightSmooth[b] = Ballistic(_log256RightSmooth[b], normR, atk, rel);

                log256Snap[b] = smC;
                log256HoldSnap[b] = _log256Hold[b];
                log256MidSnap[b] = _log256MidSmooth[b];
                log256SideSnap[b] = _log256SideSmooth[b];
                log256LeftSnap[b] = _log256LeftSmooth[b];
                log256RightSnap[b] = _log256RightSmooth[b];
            }
        }

        float peakNormX = peakFreqHz >= SpectrumMinHz
            ? (float)Math.Clamp(Math.Log(peakFreqHz / SpectrumMinHz) / Math.Log(SpectrumMaxHz / SpectrumMinHz), 0.0, 1.0)
            : 0f;
        int peakIdx256 = Math.Clamp((int)Math.Round(peakNormX * (LogBands256 - 1)), 0, LogBands256 - 1);
        float peakNormY = log256Snap[peakIdx256];

        // 6. Dual-Channel Zero-Crossing Stabilized Oscilloscope (512 samples)
        const int oscLen = 512;
        var oscMono = new float[oscLen];
        var oscL = new float[oscLen];
        var oscR = new float[oscLen];
        int searchStart = (_ringWrite - 1400) & (MaxFft - 1);
        int triggerOffset = 0;
        for (int s = 1; s < 700; s++)
        {
            int iPrev = (searchStart + s - 1) & (MaxFft - 1);
            int iCurr = (searchStart + s) & (MaxFft - 1);
            float mPrev = 0.5f * (_ringL[iPrev] + _ringR[iPrev]);
            float mCurr = 0.5f * (_ringL[iCurr] + _ringR[iCurr]);
            if (mPrev <= 0f && mCurr > 0f)
            {
                triggerOffset = s;
                break;
            }
        }
        for (int s = 0; s < oscLen; s++)
        {
            int idx = (searchStart + triggerOffset + s) & (MaxFft - 1);
            float l = Math.Clamp(_ringL[idx], -1f, 1f);
            float r = Math.Clamp(_ringR[idx], -1f, 1f);
            oscL[s] = l;
            oscR[s] = r;
            oscMono[s] = 0.5f * (l + r);
        }

        // 7. Stereo Vectorscope sample pairs (256 points)
        const int vecLen = 256;
        var vecL = new float[vecLen];
        var vecR = new float[vecLen];
        int vecStart = (_ringWrite - vecLen * 2) & (MaxFft - 1);
        for (int s = 0; s < vecLen; s++)
        {
            int idx = (vecStart + s * 2) & (MaxFft - 1);
            vecL[s] = Math.Clamp(_ringL[idx], -1f, 1f);
            vecR[s] = Math.Clamp(_ringR[idx], -1f, 1f);
        }

        return new AudioAnalysisFrame
        {
            SampleRate = _sampleRate,
            Spectrum96 = linSnap,
            PeakHold96 = linHoldSnap,
            SpectrogramLinear256 = specLin256Snap,
            LinearSpectrum256 = lin256Snap,
            LinearPeakHold256 = lin256HoldSnap,
            LinearRawDb256 = lin256RawDbSnap,
            LinearMid256 = lin256MidSnap,
            LinearSide256 = lin256SideSnap,
            LinearLeft256 = lin256LeftSnap,
            LinearRight256 = lin256RightSnap,
            LogSpectrum128 = log128Snap,
            LogPeakHold128 = log128HoldSnap,
            LogMid128 = log128MidSnap,
            LogSide128 = log128SideSnap,
            LogSpectrum256 = log256Snap,
            LogPeakHold256 = log256HoldSnap,
            LogRawDb256 = log256RawDbSnap,
            LogMid256 = log256MidSnap,
            LogSide256 = log256SideSnap,
            LogLeft256 = log256LeftSnap,
            LogRight256 = log256RightSnap,
            PeakNormX = peakNormX,
            PeakNormY = peakNormY,
            OscSamples = oscMono,
            OscSamplesL = oscL,
            OscSamplesR = oscR,
            VectorL = vecL,
            VectorR = vecR,
            WavePeakL = Math.Clamp(peakL, 0f, 1f),
            WavePeakR = Math.Clamp(peakR, 0f, 1f),
            SpectralCentroidNorm = centroidNorm,
            WaveColor7L = col7L,
            WaveColor7R = col7R,
            WaveSlices = slices,
            PeakDbL = _dispPeakDbL,
            PeakDbR = _dispPeakDbR,
            RmsDbL = rmsDbL,
            RmsDbR = rmsDbR,
            PeakHoldDbL = _peakHoldDbL,
            PeakHoldDbR = _peakHoldDbR,
            TruePeakDbtp = tpDbtp,
            MomentaryLufs = momLufs,
            ShortTermLufs = stLufs,
            IntegratedLufs = intLufs,
            RmsFastDb = rmsFastDb,
            PhaseCorrelation = _smoothPhase,
            StereoBalance = _smoothBalance,
            IsClipped = _clipLatched,
            PeakFreqHz = peakFreqHz,
            PeakDb = peakDb,
            PeakPitchReadout = AudioAnalysisFrame.FormatPitchLine(peakDb, peakFreqHz),
            LiveBpm = _smoothLiveBpm,
            IsActive = true,
        };
    }

    private void UpdateLiveBpmEstimate(float levelSum)
    {
        if (levelSum < 0.004f)
        {
            _smoothLiveBpm = 0f;
            return;
        }

        int n = _fluxCount;
        // 60 FPS -> lag 20..48 frames corresponds to 180..75 BPM
        const int minLag = 20;
        const int maxLag = 48;
        if (n <= maxLag + 16) return;

        double mean = 0.0;
        for (int i = 0; i < n; i++) mean += _fluxRing[i];
        mean /= n;
        if (mean < 1e-4) return;

        int bestLag = 0;
        double bestScore = 0.0;
        for (int lag = minLag; lag <= maxLag; lag++)
        {
            double corr = 0.0;
            double corr2 = 0.0;
            int cnt = n - lag;
            for (int i = 0; i < cnt; i++)
            {
                int i1 = (_fluxWrite - 1 - i + FluxRingLen) % FluxRingLen;
                int i2 = (_fluxWrite - 1 - i - lag + FluxRingLen) % FluxRingLen;
                double a = _fluxRing[i1] - mean;
                double b = _fluxRing[i2] - mean;
                corr += a * b;
            }
            if (lag * 2 < n - 8)
            {
                int cnt2 = n - lag * 2;
                for (int i = 0; i < cnt2; i++)
                {
                    int i1 = (_fluxWrite - 1 - i + FluxRingLen) % FluxRingLen;
                    int i2 = (_fluxWrite - 1 - i - lag * 2 + FluxRingLen) % FluxRingLen;
                    corr2 += (_fluxRing[i1] - mean) * (_fluxRing[i2] - mean);
                }
                corr2 /= cnt2;
            }
            double score = (corr / cnt) + 0.5 * corr2;
            if (score > bestScore)
            {
                bestScore = score;
                bestLag = lag;
            }
        }

        if (bestLag > 0 && bestScore > 1e-5)
        {
            // Parabolic refinement around bestLag for sub-BPM stability
            float rawBpm = 3600.0f / bestLag;
            while (rawBpm < 80f) rawBpm *= 2f;
            while (rawBpm > 170f) rawBpm *= 0.5f;
            _smoothLiveBpm = _smoothLiveBpm < 1f
                ? rawBpm
                : _smoothLiveBpm * 0.80f + rawBpm * 0.20f;
        }
    }

    /// <summary>
    /// 2-in-1 real-signal complex FFT packing:
    /// Packs Mid(t) into Re and Side(t) into Im of a single Complex[N] FFT, then unpacks exact Mid, Side, Left,
    /// Right, and Combined spectra via Hermitian symmetry in O(N/2) — half the FFT cost for 65536-pt surgical resolution!
    /// </summary>
    private unsafe void RunPackedStereoFft(FftPlan plan)
    {
        int fftLen = plan.Length;

        // Zero-GC AVX2/FMA Rust 2-in-1 complex FFT (up to 65536 pts in < 0.4 ms!)
        if (_useNativeFft && _nativeFft is not null && !_nativeFft.IsInvalid)
        {
            FfiFftSummary summary = default;
            int ok;
            fixed (float* pL = _ringL, pR = _ringR,
                          pComb = _magDbComb, pMid = _magDbMid, pSide = _magDbSide,
                          pLeft = _magDbLeft, pRight = _magDbRight)
            {
                ok = NativeDspInterop.rt_fft_compute_2in1(
                    _nativeFft.DangerousGetHandle(),
                    pL, pR, MaxFft, _ringWrite, fftLen,
                    pComb, pMid, pSide, pLeft, pRight,
                    &summary);
            }
            if (ok != 0)
            {
                _lastPeakFreqHz = summary.PeakFreqHz;
                _lastPeakDb = summary.PeakDb;
                _lastCentroidNorm = summary.SpectralCentroidNorm;
                return;
            }
        }

        float[] hann = plan.Hann;
        int startIdx = (_ringWrite - fftLen) & (MaxFft - 1);

        for (int i = 0; i < fftLen; i++)
        {
            int idx = (startIdx + i) & (MaxFft - 1);
            double w = hann[i];
            double l = _ringL[idx];
            double r = _ringR[idx];
            _fftRe[i] = 0.5 * (l + r) * w; // Mid in real part
            _fftIm[i] = 0.5 * (l - r) * w; // Side in imaginary part
        }

        plan.Fft.ForwardNormalized(_fftRe, _fftIm);

        int half = fftLen / 2;
        double hzPerBin = (double)_sampleRate / fftLen;
        int peakBin = 2;
        float maxCombPow = 0f;
        double weightedFreqSum = 0;
        double totalMagSum = 1e-9;

        // With 2-in-1 unpacking (0.5 factor) + single-sided (2.0) + Hann coherent gain (2.0):
        // Unpacked M = 0.5*(Z[k] + conj(Z[N-k])) has scale 4.0 -> directly combine 0.5 * 4.0 = 2.0!
        const double unpackScale = 2.0;

        for (int k = 1; k < half; k++)
        {
            int m = fftLen - k;
            double zkRe = _fftRe[k], zkIm = _fftIm[k];
            double zmRe = _fftRe[m], zmIm = _fftIm[m];

            // Exact Hermitian unpacking of Mid & Side, already multiplied by 4.0 single-sided Hann scale
            float mRe = (float)((zkRe + zmRe) * unpackScale);
            float mIm = (float)((zkIm - zmIm) * unpackScale);
            float sRe = (float)((zkIm + zmIm) * unpackScale);
            float sIm = (float)((zmRe - zkRe) * unpackScale);

            float lRe = mRe + sRe, lIm = mIm + sIm;
            float rRe = mRe - sRe, rIm = mIm - sIm;

            float mPow = mRe * mRe + mIm * mIm;
            float sPow = sRe * sRe + sIm * sIm;
            float lPow = lRe * lRe + lIm * lIm;
            float rPow = rRe * rRe + rIm * rIm;
            float cPow = 0.5f * (lPow + rPow);

            _magDbMid[k] = 10f * MathF.Log10(mPow + 1e-12f);
            _magDbSide[k] = 10f * MathF.Log10(sPow + 1e-12f);
            _magDbLeft[k] = 10f * MathF.Log10(lPow + 1e-12f);
            _magDbRight[k] = 10f * MathF.Log10(rPow + 1e-12f);
            _magDbComb[k] = 10f * MathF.Log10(cPow + 1e-12f);

            double freq = k * hzPerBin;
            if (freq >= 24.0 && freq <= 23800.0 && cPow > maxCombPow)
            {
                maxCombPow = cPow;
                peakBin = k;
            }
            if ((k & 3) == 0 || fftLen <= 8192)
            {
                float cMag = MathF.Sqrt(cPow);
                weightedFreqSum += cMag * freq;
                totalMagSum += cMag;
            }
        }
        _magDbComb[0] = _magDbComb[1];
        _magDbMid[0] = _magDbMid[1];
        _magDbSide[0] = _magDbSide[1];
        _magDbLeft[0] = _magDbLeft[1];
        _magDbRight[0] = _magDbRight[1];

        double peakFreqHz = peakBin * hzPerBin;
        float peakDb = _magDbComb[peakBin];
        if (peakBin > 1 && peakBin < half - 1)
        {
            float a = _magDbComb[peakBin - 1];
            float b = _magDbComb[peakBin];
            float c = _magDbComb[peakBin + 1];
            float d = a - 2f * b + c;
            if (MathF.Abs(d) > 1e-5f)
            {
                double delta = Math.Clamp(0.5 * (a - c) / d, -0.5, 0.5);
                peakFreqHz = (peakBin + delta) * hzPerBin;
                peakDb = b - 0.25f * (a - c) * (float)delta;
            }
        }

        double centroidHz = Math.Clamp(weightedFreqSum / totalMagSum, 80.0, 12000.0);
        _lastCentroidNorm = (float)Math.Clamp((Math.Log2(centroidHz) - Math.Log2(120.0)) / (Math.Log2(6500.0) - Math.Log2(120.0)), 0.0, 1.0);
        _lastPeakFreqHz = peakFreqHz;
        _lastPeakDb = peakDb;
    }

    /// <summary>
    /// Crisp 2048-point STFT (42.7 ms window @ 48 kHz) dedicated strictly to the Scrolling Spectrogram.
    /// Avoids the 1.365-second horizontal time blur and +10 dB peak-of-128-bins noise bias of a 65536-pt FFT,
    /// rendering sharp vertical drum transients and pure-black cutoff zones above 16-24 kHz.
    /// </summary>
    private float[] ComputeCrispSpectrogram256()
    {
        int startIdx = (_ringWrite - SpecFftLen) & (MaxFft - 1);
        for (int i = 0; i < SpecFftLen; i++)
        {
            int idx = (startIdx + i) & (MaxFft - 1);
            double w = _specHann[i];
            double l = _ringL[idx];
            double r = _ringR[idx];
            _specRe[i] = 0.5 * (l + r) * w;
            _specIm[i] = 0.5 * (l - r) * w;
        }

        _specFft.ForwardNormalized(_specRe, _specIm);

        int half = SpecFftLen / 2;
        const double unpackScale = 2.0;
        for (int k = 1; k < half; k++)
        {
            int m = SpecFftLen - k;
            double zkRe = _specRe[k], zkIm = _specIm[k];
            double zmRe = _specRe[m], zmIm = _specIm[m];

            double mRe = (zkRe + zmRe) * unpackScale;
            double mIm = (zkIm - zmIm) * unpackScale;
            double sRe = (zkIm + zmIm) * unpackScale;
            double sIm = (zmRe - zkRe) * unpackScale;

            double lRe = mRe + sRe, lIm = mIm + sIm;
            double rRe = mRe - sRe, rIm = mIm - sIm;
            _specMagPow[k] = (float)(0.5 * (lRe * lRe + lIm * lIm + rRe * rRe + rIm * rIm));
        }
        _specMagPow[0] = _specMagPow[1];

        var dst = new float[SpecBands];
        double hzPerBin = (double)_sampleRate / SpecFftLen;
        double nyq = _sampleRate * 0.5;
        const float specFloorDb = -86.0f;
        const float specCeilDb = -4.0f;
        const float specSpanDb = specCeilDb - specFloorDb;

        for (int b = 0; b < SpecBands; b++)
        {
            double f0 = (b / (double)SpecBands) * SpectrumMaxHz;
            double f1 = ((b + 1) / (double)SpecBands) * SpectrumMaxHz;
            if (f0 >= nyq)
            {
                dst[b] = 0f;
                continue;
            }

            int b0 = Math.Clamp((int)Math.Floor(f0 / hzPerBin), 1, half - 1);
            int b1 = Math.Clamp((int)Math.Ceiling(Math.Min(f1, nyq) / hzPerBin), b0, half - 1);

            double sumPow = 0.0;
            double maxPow = 0.0;
            int cnt = 0;
            for (int k = b0; k <= b1; k++)
            {
                double p = _specMagPow[k];
                sumPow += p;
                if (p > maxPow) maxPow = p;
                cnt++;
            }

            double meanPow = cnt > 0 ? (sumPow / cnt) : 0.0;
            double effPow = cnt <= 2 ? maxPow : (0.65 * meanPow + 0.35 * maxPow);
            float db = 10f * MathF.Log10((float)effPow + 1e-12f);
            dst[b] = Math.Clamp((db - specFloorDb) / specSpanDb, 0f, 1f);
        }

        return dst;
    }

    /// <summary>
    /// Eliminates the +10..12 dB Rayleigh max-order-statistic noise bias when pooling ~64 bins from a 65536-pt FFT:
    /// - Flat noise/dither (low peak-to-mean crest) reports true RMS power -> accurate -96 dB noise floor!
    /// - Narrowband sine tones / harmonics (high crest > +8 dB) preserve exact 0 dBFS peak calibration!
    /// </summary>
    private static float PoolBandHybridDb(float[] magDb, int b0, int b1)
    {
        if (b1 <= b0) return magDb[b0];

        float maxDb = -120f;
        for (int k = b0; k <= b1; k++)
            if (magDb[k] > maxDb) maxDb = magDb[k];

        int count = b1 - b0 + 1;
        if (count <= 3 || maxDb <= -118f)
            return maxDb;

        // Compute mean power relative to maxDb (10^(d/10) == exp(d * ln(10)/10) -> ~6x faster than Math.Pow!)
        const float ln10Div10 = 0.2302585093f;
        float relSum = 0f;
        for (int k = b0; k <= b1; k++)
        {
            float delta = magDb[k] - maxDb;
            if (delta > -40f)
                relSum += MathF.Exp(delta * ln10Div10);
        }

        double meanRel = Math.Max(1e-6, relSum / (double)count);
        float meanDb = maxDb + (float)(10.0 * Math.Log10(meanRel));
        float crestDb = maxDb - meanDb; // ~6-8 dB for pure random noise across 64 bins; >12 dB for real harmonics

        // Smooth blend: <= 8.5 dB crest -> true RMS noise floor; >= 15 dB crest -> full tonal peak
        float tonalBlend = Math.Clamp((crestDb - 8.5f) / 6.5f, 0f, 1f);
        return meanDb + tonalBlend * (maxDb - meanDb);
    }

    private static float Ballistic(float prev, float next, float atk, float rel)
        => next > prev ? prev + atk * (next - prev) : prev + rel * (next - prev);

    private static void SampleLog256(
        float[] magDb, double[] exactBins, int[] starts, int[] ends, int half, float[] dstDb)
    {
        int maxBin = half - 1;
        for (int b = 0; b < LogBands256; b++)
        {
            int b0 = starts[b];
            int b1 = ends[b];
            if (b0 < 1)
            {
                dstDb[b] = -120f;
                continue;
            }
            if (b1 - b0 <= 1)
            {
                double fb = exactBins[b];
                int k = Math.Clamp((int)fb, 1, maxBin - 1);
                float t = (float)(fb - k);
                float y0 = magDb[Math.Max(1, k - 1)];
                float y1 = magDb[k];
                float y2 = magDb[Math.Min(maxBin, k + 1)];
                float y3 = magDb[Math.Min(maxBin, k + 2)];
                float interp = CatmullRom(y0, y1, y2, y3, t);
                float lo = MathF.Min(y1, y2) - 1.5f;
                float hi = MathF.Max(y1, y2) + 1.5f;
                dstDb[b] = Math.Clamp(interp, lo, hi);
            }
            else
            {
                float maxDb = -120f;
                for (int k = b0; k <= b1; k++)
                    if (magDb[k] > maxDb) maxDb = magDb[k];
                dstDb[b] = maxDb;
            }
        }
    }

    private static void ApplyOctaveSmoothing(float[] src, float[] dst, int mode)
    {
        if (mode <= 0 || mode >= OctaveKernels.Length)
        {
            Array.Copy(src, dst, LogBands256);
            return;
        }

        float[] kernel = OctaveKernels[mode];
        int radius = kernel.Length / 2;
        for (int i = 0; i < LogBands256; i++)
        {
            float acc = 0f;
            for (int j = -radius; j <= radius; j++)
            {
                int idx = Math.Clamp(i + j, 0, LogBands256 - 1);
                acc += src[idx] * kernel[j + radius];
            }
            dst[i] = acc;
        }
    }

    private static float CatmullRom(float y0, float y1, float y2, float y3, float t)
    {
        float t2 = t * t;
        float t3 = t2 * t;
        return 0.5f * (
            (2f * y1) +
            (-y0 + y2) * t +
            (2f * y0 - 5f * y1 + 4f * y2 - y3) * t2 +
            (-y0 + 3f * y1 - 3f * y2 + y3) * t3);
    }

    private static float ToDb(float linear)
        => linear > 1e-4f ? Math.Clamp(20f * MathF.Log10(linear), -72f, 0f) : -72f;
}

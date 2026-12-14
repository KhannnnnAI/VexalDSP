using System;
using System.IO;
using System.Threading;
using VexalDSP.Studio.Interop;
using VexalDSP.Studio.Models;
using NAudio.CoreAudioApi;
using NAudio.Wave;
using NAudio.Wave.SampleProviders;

namespace VexalDSP.Studio.Services;

public sealed class NativeLiveTelemetrySnapshot
{
    public bool IsActive { get; init; }
    public string Mode { get; init; } = "native_causal_onnx";
    public string EpName { get; init; } = "DirectML";
    public string IsolationTag { get; init; } = "";
    public string OutputDeviceName { get; init; } = "";
    public string ThrottleTag { get; init; } = "HIGH PURITY";
    public double E2eLatencyMs { get; init; }
    public double InferMsLast { get; init; }
    public double InferMsAvg { get; init; }
    public double MdxInferMs { get; init; }
    public double ScnetInferMs { get; init; }
    public int EngineMode { get; init; }
    public double BufferFillMs { get; init; }
    public double DriftPpm { get; init; }
    public ulong ProcessedHops { get; init; }
    public ulong Underruns { get; init; }
    public float[] StemPeaks { get; init; } = new float[4];
    public string? Error { get; init; }
}

/// <summary>
/// In-Process Ultra-Low-Latency (< 100 ms) Real-Time Live Stem Separation Engine.
///
/// Replaces the legacy 380-500 ms Python WebSocket pipeline with a zero-allocation 3-thread architecture:
/// - Thread 1 (Capture): Event-Driven Windows WASAPI Per-Process Loopback (INCLUDE target PID or EXCLUDE self)
///   with MMCSS "Pro Audio" priority pushing directly into Rust SPSC RingBuffer (`live_engine_push_input`).
/// - Thread 2 (Rust AI Worker): Causal STFT (`n_fft=2048, hop=512`) -> ONNX Runtime (`DirectML FP16 / CUDA / CPU INT8`)
///   with Ping-Pong Hidden State Pool -> Adaptive Load Governor -> Complex Ratio Mask + Mixture Consistency -> iSTFT OLA.
/// - Thread 3 (Render): WASAPI Event-Driven / ASIO output pulling through Rust PI Clock Drift 4-pt Hermite Resampler
///   + Zero-Click 12 ms Raised-Cosine `StemMixerEngine` (`live_engine_pull_output`).
/// </summary>
public sealed unsafe class NativeLiveStemEngine : IDisposable
{
    private readonly object _lock = new();
    private readonly object _outputLock = new();
    private readonly AudioSessionDucker _ducker = new();

    private NativeLiveEngineHandle? _engine;
    private PerProcessLoopbackCapture? _dedicatedCapture;
    private AudioOutputRoutingConfig _routing = new();
    private IWavePlayer? _directOut;
    private MMDevice? _directDevice;
    private NativePullSampleProvider? _directProvider;
    private Timer? _telemetryTimer;

    private bool _usingVirtualSink;
    private string? _savedOriginalDefaultDeviceId;
    private string? _virtualSinkDeviceId;
    private string _directDeviceName = "Current Device";
    private string _isolationTag = "ZERO-BLEED";
    private string _mode = "native_causal_onnx";

    private int _sampleRate = 44100;
    private uint _targetRootPid;
    private volatile bool _isActive;
    private volatile bool _directAudioEnabled = true;
    private volatile bool _masterMono;
    private volatile float _outputTrimLin = 1.0f;
    private bool _disposed;

    // Auto-calibrated Mode B float32 makeup gain (for zero-driver Sub-Audible Session Ducking)
    private volatile float _makeupGain = 1.0f;
    private float _preDuckRefRms;
    private long _duckStartTicks;
    private double _calSqSum;
    private int _calSamples;
    private volatile bool _calLocked;
    private bool _needsMakeup;
    private bool _linearDeepened;

    // Pre-allocated zero-allocation scratch buffers
    private readonly float[] _pushScaledScratch = new float[8192 * 2];
    private readonly float[] _visualPullScratch = new float[2048 * 2];
    private readonly (bool Muted, bool Solo, bool Kill, float GainDb, float Pan)[] _chState =
        new (bool, bool, bool, float, float)[4];

    public bool IsActive => _isActive;
    public bool IsUsingVirtualSink => _usingVirtualSink;
    public bool IsUsingDedicatedAppCapture => _dedicatedCapture is { IsRunning: true };
    public string DirectDeviceName => _directDeviceName;
    public string IsolationModeTag => _isolationTag;
    public string Mode => _mode;

    public event Action<float[], int, FfiStemMixerMeters>? MixedSliceReady;
    public event Action<NativeLiveTelemetrySnapshot>? TelemetryUpdated;

    public NativeLiveStemEngine()
    {
        AppDomain.CurrentDomain.ProcessExit += (_, _) =>
        {
            if (_usingVirtualSink && !string.IsNullOrWhiteSpace(_savedOriginalDefaultDeviceId))
                WindowsDefaultDeviceSwitcher.RestoreOriginalDefaultDevice(_savedOriginalDefaultDeviceId);
        };
    }

    public static string? ResolveDefaultModelPath(int epMode)
    {
        string fileName = epMode == 3 ? "band_scnet_causal_int8.onnx" : "band_scnet_causal_fp16.onnx";
        return ResolveLiveStemAsset(fileName);
    }

    public static string? ResolveMdxModelPath(int epMode)
    {
        string fileName = epMode == 3 ? "mdx_hq3_t32_int8.onnx" : "mdx_hq3_t32_fp16.onnx";
        return ResolveLiveStemAsset(fileName);
    }

    private static string? ResolveLiveStemAsset(string fileName)
    {
        string baseDir = AppContext.BaseDirectory;
        string? envRoot = Environment.GetEnvironmentVariable("VEXALDSP_REPO_ROOT");

        string[] directCandidates =
        {
            Path.Combine(baseDir, "assets", "models", "live_stems", fileName),
            Path.Combine(baseDir, "models", fileName),
            string.IsNullOrWhiteSpace(envRoot)
                ? string.Empty
                : Path.Combine(envRoot, "assets", "models", "live_stems", fileName),
        };
        foreach (string c in directCandidates)
        {
            if (!string.IsNullOrWhiteSpace(c) && File.Exists(c))
                return c;
        }

        // Walk upward from AppContext.BaseDirectory to find repo-level assets/models/live_stems
        var dir = new DirectoryInfo(baseDir);
        for (int depth = 0; depth < 8 && dir is not null; depth++, dir = dir.Parent)
        {
            string candidate = Path.Combine(dir.FullName, "assets", "models", "live_stems", fileName);
            if (File.Exists(candidate))
                return candidate;
        }

        return null;
    }

    public void SetOutputTrimDb(double trimDb)
    {
        double clamped = Math.Clamp(trimDb, -18.0, 18.0);
        _outputTrimLin = (float)Math.Pow(10.0, clamped / 20.0);
    }

    public void ApplyOutputRouting(AudioOutputRoutingConfig config, bool forceReinit = false)
    {
        var next = config.Clone();
        next.LatencyMs = Math.Clamp(next.LatencyMs, 10, 40); // Clamp tightly for < 100 ms target

        bool changed;
        lock (_outputLock)
        {
            changed = forceReinit
                || _routing.DriverMode != next.DriverMode
                || !string.Equals(_routing.MasterDeviceId, next.MasterDeviceId, StringComparison.OrdinalIgnoreCase)
                || !string.Equals(_routing.AsioDriverName, next.AsioDriverName, StringComparison.OrdinalIgnoreCase)
                || _routing.AsioChannelOffset != next.AsioChannelOffset
                || _routing.LatencyMs != next.LatencyMs;

            _routing = next;
            _masterMono = next.MasterMono;

            if (_isActive && _directAudioEnabled && changed)
                StartDirectOutputLocked();
        }
    }

    /// <summary>
    /// Start the in-process native live stem engine (Hybrid HQ ~135-155 ms or Ultra-Low < 60 ms).
    /// - `hybridMode`: `0=Ultra-Low Band-SCNet (<60ms)`, `1=2-Stem HQ Fast (MDX-HQ3 ~135ms)`, `2=4-Stem Hybrid HQ (MDX-HQ3 + Band-SCNet ~148ms)`.
    /// - `epMode`: `0=Auto (DirectML->CUDA->CPU)`, `1=DirectML`, `2=CUDA`, `3=CPU INT8`, `-1=STFT Identity Passthrough`.
    public bool Start(
        int sampleRate,
        uint targetRootPid,
        int epMode,
        int hybridMode,
        bool directAudioEnabled,
        bool hasSelfExcludedLoopback,
        float preDuckReferenceRms,
        AudioOutputRoutingConfig? routingConfig,
        out string? error)
    {
        Stop();
        error = null;

        if (!NativeDspInterop.IsAvailable)
        {
            error = "vexaldsp_ffi.dll chưa sẵn sàng — không thể chạy Native Live Stem Engine.";
            return false;
        }

        if (routingConfig is not null)
        {
            lock (_outputLock)
            {
                _routing = routingConfig.Clone();
                _routing.LatencyMs = Math.Clamp(_routing.LatencyMs, 10, 25);
                _masterMono = _routing.MasterMono;
            }
        }

        // Phase 3: Lock dedicated capture to 44.1 kHz (matching MDX-HQ3 + Band-SCNet native STFT rate)
        _sampleRate = targetRootPid > 0 ? 44100 : Math.Max(8000, sampleRate);
        _targetRootPid = targetRootPid;

        NativeLiveEngineHandle handle;
        if (hybridMode == 1 || hybridMode == 2)
        {
            _mode = hybridMode == 2 ? "native_hybrid_4stem_hq" : "native_mdx_2stem_hq";
            string? mdxPath = epMode < 0 ? null : ResolveMdxModelPath(epMode);
            string? scnetPath = (hybridMode == 2 && epMode >= 0) ? ResolveDefaultModelPath(epMode) : null;
            if (epMode >= 0 && string.IsNullOrEmpty(mdxPath))
            {
                error = "Không tìm thấy model MDX-HQ3 tối ưu (mdx_hq3_t32_fp16.onnx).";
                return false;
            }
            handle = NativeLiveEngineHandle.CreateHybrid(
                mdxPath,
                scnetPath,
                hybridMode,
                epMode < 0 ? 0 : epMode,
                dmlDeviceId: 0,
                sampleRate: _sampleRate);
        }
        else
        {
            _mode = epMode < 0 ? "native_passthrough" : "native_causal_onnx";
            string? modelPath = epMode < 0 ? null : ResolveDefaultModelPath(epMode);
            handle = new NativeLiveEngineHandle(
                modelPath,
                epMode < 0 ? 0 : epMode,
                dmlDeviceId: 0,
                sampleRate: _sampleRate,
                nFft: 2048,
                hopSize: 512);
        }

        if (handle.IsInvalid)
        {
            handle.Dispose();
            error = $"Không thể khởi tạo Rust Native Live Engine (mode={_mode}, ep={epMode}).";
            return false;
        }

        // Apply saved stem channel states immediately
        NativeDspInterop.live_engine_set_residual_mode(handle.DangerousGetHandle(), 1);
        for (int i = 0; i < 4; i++)
        {
            var c = _chState[i];
            NativeDspInterop.live_engine_set_stem_params(
                handle.DangerousGetHandle(), i, c.Muted ? 1 : 0, c.Solo ? 1 : 0, c.Kill ? 1 : 0, c.GainDb, c.Pan);
        }

        // If a specific app PID is selected, open Event-Driven Per-Process Loopback INCLUDE mode!
        if (targetRootPid > 0)
        {
            var cap = new PerProcessLoopbackCapture(_sampleRate, targetRootPid, includeMode: true);
            cap.RawPacketAvailable += OnDedicatedRawPacket;
            if (!cap.Start(out string? capErr))
            {
                cap.Dispose();
                handle.Dispose();
                error = $"Không thể mở Per-Process Loopback cho PID {targetRootPid}: {capErr}";
                return false;
            }
            _dedicatedCapture = cap;
        }

        var virtSink = directAudioEnabled && targetRootPid == 0
            ? WindowsDefaultDeviceSwitcher.FindSilentVirtualSink()
            : null;
        string? explicitPhysicalId = GetEffectivePhysicalDeviceId();
        bool canUseVirtualSink = virtSink.HasValue
            && !string.Equals(virtSink.Value.Id, explicitPhysicalId, StringComparison.OrdinalIgnoreCase);

        _directAudioEnabled = directAudioEnabled && (canUseVirtualSink || hasSelfExcludedLoopback || targetRootPid > 0);
        _preDuckRefRms = preDuckReferenceRms;
        _calSqSum = 0.0;
        _calSamples = 0;
        _calLocked = false;
        _linearDeepened = false;
        _makeupGain = 1.0f;

        lock (_lock)
        {
            _engine = handle;
            _isActive = true;
        }

        if (_directAudioEnabled)
        {
            ActivateZeroBleedIsolation(virtSink, canUseVirtualSink);
            lock (_outputLock) StartDirectOutputLocked();
        }
        else
        {
            _isolationTag = "VISUAL ONLY";
            _needsMakeup = false;
            _calLocked = true;
        }

        // 30 FPS lock-free telemetry poll (lightweight, leaves GPU free for AI)
        _telemetryTimer = new Timer(_ => PollTelemetry(), null, 33, 33);
        return true;
    }

    private void OnDedicatedRawPacket(nint ptr, int frames)
    {
        if (!_isActive || frames <= 0) return;
        PushInterleavedPointer(ptr, frames);
    }

    /// <summary>
    /// Zero-allocation entry point called directly by SystemLoopbackService or PerProcessLoopbackCapture.
    /// </summary>
    public void PushInterleavedPointer(nint interleavedPtr, int frames)
    {
        if (!_isActive || frames <= 0 || interleavedPtr == IntPtr.Zero) return;
        var eng = _engine;
        if (eng is null || eng.IsInvalid) return;

        float* src = (float*)interleavedPtr;
        if (!_needsMakeup)
        {
            // Direct zero-copy into Rust Lock-Free SPSC RingBuffer!
            NativeDspInterop.live_engine_push_input(eng.DangerousGetHandle(), src, frames);
            return;
        }

        // Mode B (Sub-Audible Lock): apply silence gate + calibrated makeup gain in pre-allocated scratch
        int rem = frames;
        int offset = 0;
        int maxChunk = _pushScaledScratch.Length / 2;

        fixed (float* dst = _pushScaledScratch)
        {
            while (rem > 0)
            {
                int n = Math.Min(rem, maxChunk);
                for (int i = 0; i < n; i++)
                {
                    float l = src[(offset + i) * 2];
                    float r = src[(offset + i) * 2 + 1];
                    ApplyModeBMakeup(ref l, ref r);
                    dst[i * 2] = l;
                    dst[i * 2 + 1] = r;
                }
                NativeDspInterop.live_engine_push_input(eng.DangerousGetHandle(), dst, n);
                offset += n;
                rem -= n;
            }
        }
    }

    /// <summary>
    /// Managed stereo packet push (used when fed from SystemLoopbackService's managed capture buffer).
    /// </summary>
    public void PushInterleavedManaged(float[] interleaved, int frames)
    {
        if (!_isActive || frames <= 0 || interleaved.Length < frames * 2) return;
        fixed (float* p = interleaved)
        {
            PushInterleavedPointer((nint)p, frames);
        }
    }

    private void ApplyModeBMakeup(ref float l, ref float r)
    {
        float gain = _makeupGain;
        if (MathF.Max(MathF.Abs(l), MathF.Abs(r)) < 2.5e-8f)
        {
            l = 0f;
            r = 0f;
            return;
        }

        if (!_calLocked)
        {
            long sinceDuckMs = Environment.TickCount64 - _duckStartTicks;
            if (sinceDuckMs < 200)
            {
                l = 0f;
                r = 0f;
                return;
            }

            float sq = 0.5f * (l * l + r * r);
            // Ignore noise floor / silence dips (< -105 dBFS) during calibration so we NEVER lock onto 1,000,000x gain!
            if (sq > 3e-11f)
            {
                _calSqSum += sq;
                _calSamples++;
                int targetSamples = Math.Max(8192, (int)(0.25 * _sampleRate));
                if (_calSamples >= targetSamples)
                {
                    float rmsAfter = (float)Math.Sqrt(_calSqSum / _calSamples);
                    float targetRms = _preDuckRefRms > 0.015f ? Math.Clamp(_preDuckRefRms, 0.05f, 0.30f) : 0.14f;
                    double attenDb = 20.0 * Math.Log10(Math.Max(1e-12, rmsAfter / Math.Max(targetRms, 1e-5)));

                    if (!_linearDeepened && attenDb > -82.0)
                    {
                        _linearDeepened = true;
                        _ducker.DeepenDuckForLinearDevice();
                        _duckStartTicks = Environment.TickCount64;
                        _calSqSum = 0.0;
                        _calSamples = 0;
                        _isolationTag = "DEEPENING LOCK...";
                        l = 0f;
                        r = 0f;
                        return;
                    }

                    // Cap makeup gain safely (max ~+96 dB = 65000x) to prevent noise-floor explosion
                    float computed = Math.Clamp(targetRms / Math.Max(rmsAfter, 5e-6f), 1.0f, 65_000.0f);
                    _makeupGain = computed;
                    _calLocked = true;
                    _isolationTag = _targetRootPid > 0
                        ? $"PID {_targetRootPid} ({attenDb:F0} dB)"
                        : $"SILENT SRC ({attenDb:F0} dB)";
                    gain = computed;
                }
                else
                {
                    l = 0f;
                    r = 0f;
                    return;
                }
            }
            else
            {
                l = 0f;
                r = 0f;
                return;
            }
        }

        // Dynamic safety ceiling: if calibrated makeup gain ever overshoots on a loud chorus,
        // instantly pull _makeupGain down smoothly so the signal NEVER brickwall-clips into white noise!
        float sl = l * gain;
        float sr = r * gain;
        float absPeak = MathF.Max(MathF.Abs(sl), MathF.Abs(sr));
        if (absPeak > 0.96f && gain > 1.0f)
        {
            float scaleDown = 0.90f / absPeak;
            float newGain = Math.Max(1.0f, gain * scaleDown);
            _makeupGain = newGain;
            sl = l * newGain;
            sr = r * newGain;
        }

        l = float.IsFinite(sl) ? Math.Clamp(sl, -0.99f, 0.99f) : 0f;
        r = float.IsFinite(sr) ? Math.Clamp(sr, -0.99f, 0.99f) : 0f;
    }

    public void SetChannelState(int idx, bool muted, bool solo, bool kill = false, float gainDb = 0f, float pan = 0f)
    {
        if (idx < 0 || idx >= 4) return;
        _chState[idx] = (muted, solo, kill, gainDb, pan);
        var eng = _engine;
        if (eng is { IsInvalid: false })
        {
            NativeDspInterop.live_engine_set_stem_params(
                eng.DangerousGetHandle(), idx, muted ? 1 : 0, solo ? 1 : 0, kill ? 1 : 0, gainDb, pan);
        }
    }

    public void ResetAllUnmuted()
    {
        for (int i = 0; i < 4; i++)
            _chState[i] = (false, false, false, 0f, 0f);
        var eng = _engine;
        if (eng is { IsInvalid: false })
            NativeDspInterop.live_engine_reset_all(eng.DangerousGetHandle());
    }

    private int PullMixedAudioBlock(float[] buffer, int offset, int reqFrames)
    {
        int totalFloats = reqFrames * 2;
        // CRITICAL: NAudio's WaveBuffer aliases a byte[] as float[] via [FieldOffset(0)].
        // NEVER use Array.Clear or Array.Copy on `buffer` (CLR sees byte[] and widens bytes 0..255 into floats!).
        for (int i = 0; i < totalFloats; i++)
            buffer[offset + i] = 0f;

        if (!_isActive || _disposed || reqFrames <= 0)
            return totalFloats;

        var eng = _engine;
        if (eng is null || eng.IsInvalid)
            return totalFloats;

        fixed (float* pOut = &buffer[offset])
        {
            NativeDspInterop.live_engine_pull_output(eng.DangerousGetHandle(), pOut, reqFrames);
        }

        float trim = _outputTrimLin;
        bool mono = _masterMono;
        for (int i = 0; i < reqFrames; i++)
        {
            float l = buffer[offset + i * 2] * trim;
            float r = buffer[offset + i * 2 + 1] * trim;
            if (!float.IsFinite(l)) l = 0f;
            if (!float.IsFinite(r)) r = 0f;
            if (mono)
            {
                float m = 0.5f * (l + r);
                l = m;
                r = m;
            }
            buffer[offset + i * 2] = Math.Clamp(l, -0.995f, 0.995f);
            buffer[offset + i * 2 + 1] = Math.Clamp(r, -0.995f, 0.995f);
        }

        // Forward mixed audio slice to VexalDSP 6-in-1 MiniMeters (copy float-by-float, safe with NAudio WaveBuffer)
        var sliceCb = MixedSliceReady;
        if (sliceCb is not null && totalFloats <= _visualPullScratch.Length)
        {
            for (int i = 0; i < totalFloats; i++)
                _visualPullScratch[i] = buffer[offset + i];
            FfiLiveEngineTelemetry telem = default;
            NativeDspInterop.live_engine_get_telemetry(eng.DangerousGetHandle(), &telem);
            sliceCb(_visualPullScratch, reqFrames, telem.Meters);
        }

        return totalFloats;
    }

    private void PollTelemetry()
    {
        if (!_isActive || _disposed) return;
        var eng = _engine;
        if (eng is null || eng.IsInvalid) return;

        // In Visual-Only mode (no DirectOut pulling), drain frames gently so meters stay alive
        if (!_directAudioEnabled)
        {
            int frames = Math.Min(1024, _visualPullScratch.Length / 2);
            fixed (float* p = _visualPullScratch)
            {
                int pulled = NativeDspInterop.live_engine_pull_output(eng.DangerousGetHandle(), p, frames);
                if (pulled > 0)
                {
                    FfiLiveEngineTelemetry tVis = default;
                    NativeDspInterop.live_engine_get_telemetry(eng.DangerousGetHandle(), &tVis);
                    MixedSliceReady?.Invoke(_visualPullScratch, pulled, tVis.Meters);
                }
            }
        }

        FfiLiveEngineTelemetry telem = default;
        if (NativeDspInterop.live_engine_get_telemetry(eng.DangerousGetHandle(), &telem) == 0)
            return;

        var peaks = new float[4];
        for (int i = 0; i < 4; i++)
            peaks[i] = MathF.Max(telem.Meters.PeakL[i], telem.Meters.PeakR[i]);

        string epName = telem.EpActive switch
        {
            1 => "DirectML FP16",
            2 => "CUDA FP16",
            3 => "CPU INT8",
            _ => "STFT Passthrough",
        };
        string throttleTag = telem.ThrottleLevel switch
        {
            1 => "ECO (>16kHz BYPASS)",
            2 => "SAFE BYPASS",
            _ => "HIGH PURITY",
        };

        TelemetryUpdated?.Invoke(new NativeLiveTelemetrySnapshot
        {
            IsActive = true,
            Mode = _mode,
            EpName = epName,
            IsolationTag = _isolationTag,
            OutputDeviceName = _directDeviceName,
            ThrottleTag = throttleTag,
            E2eLatencyMs = Math.Round(telem.E2eLatencyMsEst, 1),
            InferMsLast = Math.Round(telem.InferMsLast, 2),
            InferMsAvg = Math.Round(telem.InferMsAvg, 2),
            MdxInferMs = Math.Round(telem.MdxInferMs, 2),
            ScnetInferMs = Math.Round(telem.ScnetInferMs, 2),
            EngineMode = telem.EngineMode,
            BufferFillMs = Math.Round(telem.OutputBufferFillMs, 1),
            DriftPpm = Math.Round(telem.DriftPpm, 1),
            ProcessedHops = telem.ProcessedHops,
            Underruns = telem.OutputUnderruns,
            StemPeaks = peaks,
        });
    }

    private void ActivateZeroBleedIsolation((string Id, string Name)? virtSink, bool canUseVirtualSink)
    {
        if (canUseVirtualSink && virtSink.HasValue)
        {
            if (WindowsDefaultDeviceSwitcher.SwitchToVirtualSink(virtSink.Value.Id, out string? origId))
            {
                _usingVirtualSink = true;
                _savedOriginalDefaultDeviceId = origId;
                _virtualSinkDeviceId = virtSink.Value.Id;
                _needsMakeup = false;
                _makeupGain = 1.0f;
                _calLocked = true;
                _isolationTag = "ZERO-BLEED SINK (-∞ dB)";
                return;
            }
        }

        _usingVirtualSink = false;
        _needsMakeup = true;
        _calLocked = false;
        _linearDeepened = false;
        _calSqSum = 0.0;
        _calSamples = 0;
        _duckStartTicks = Environment.TickCount64;
        _ducker.StartDucking(AudioSessionDucker.InitialDuckVolume, _targetRootPid > 0 ? _targetRootPid : null);
        _isolationTag = _targetRootPid > 0 ? $"PID {_targetRootPid} LOCK" : "ZERO-BLEED LOCK";
    }

    private void DeactivateZeroBleedIsolation()
    {
        _ducker.RestoreAll();
        if (_usingVirtualSink)
        {
            WindowsDefaultDeviceSwitcher.RestoreOriginalDefaultDevice(_savedOriginalDefaultDeviceId);
            _usingVirtualSink = false;
            _savedOriginalDefaultDeviceId = null;
            _virtualSinkDeviceId = null;
        }
    }

    private string? GetEffectivePhysicalDeviceId()
    {
        lock (_outputLock)
        {
            if (!string.IsNullOrWhiteSpace(_routing.MasterDeviceId))
                return _routing.MasterDeviceId;
        }
        if (_usingVirtualSink && !string.IsNullOrWhiteSpace(_savedOriginalDefaultDeviceId))
            return _savedOriginalDefaultDeviceId;
        return WindowsDefaultDeviceSwitcher.GetCurrentDefaultRenderDeviceId();
    }

    private void StartDirectOutputLocked()
    {
        StopDirectOutputLocked();
        try
        {
            var provider = new NativePullSampleProvider(this, _sampleRate);
            int lat = Math.Clamp(_routing.LatencyMs, 10, 30);

            if (_routing.DriverMode == AudioDriverMode.Asio && !string.IsNullOrWhiteSpace(_routing.AsioDriverName))
            {
                try
                {
                    var asio = new AsioOut(_routing.AsioDriverName) { ChannelOffset = Math.Max(0, _routing.AsioChannelOffset) };
                    asio.Init(provider);
                    asio.Play();
                    _directOut = asio;
                    _directProvider = provider;
                    _directDeviceName = $"{_routing.AsioDriverName} (ASIO)";
                    return;
                }
                catch { }
            }

            string? targetId = !string.IsNullOrWhiteSpace(_routing.MasterDeviceId)
                ? _routing.MasterDeviceId
                : (_usingVirtualSink ? _savedOriginalDefaultDeviceId : null);

            if (_usingVirtualSink && string.Equals(targetId, _virtualSinkDeviceId, StringComparison.OrdinalIgnoreCase))
                targetId = _savedOriginalDefaultDeviceId;

            var mm = AudioDeviceEnumeratorService.ResolveWasapiDevice(targetId);
            if (mm is null) return;

            _directDeviceName = AudioDeviceEnumeratorService.ShortenDeviceName(mm.FriendlyName, 22);
            IWavePlayer output;
            if (_routing.DriverMode == AudioDriverMode.WasapiExclusive)
            {
                int exclLat = Math.Clamp(lat, 10, 15);
                try
                {
                    var excl = new WasapiOut(mm, AudioClientShareMode.Exclusive, useEventSync: true, latency: exclLat);
                    excl.Init(provider);
                    excl.Play();
                    output = excl;
                    _directDeviceName += $" (EX {exclLat}ms)";
                }
                catch
                {
                    // Some HDMI / USB DACs only accept Exclusive at their native MixFormat rate (e.g. 48 kHz)
                    int devSr = mm.AudioClient.MixFormat.SampleRate;
                    bool exResampledOk = false;
                    output = null!;
                    if (devSr != _sampleRate && devSr >= 44100)
                    {
                        try
                        {
                            ISampleProvider resampled = new WdlResamplingSampleProvider(provider, devSr);
                            var excl48 = new WasapiOut(mm, AudioClientShareMode.Exclusive, useEventSync: true, latency: exclLat);
                            excl48.Init(resampled);
                            excl48.Play();
                            output = excl48;
                            _directDeviceName += $" (EX {devSr / 1000}k)";
                            exResampledOk = true;
                        }
                        catch { }
                    }

                    if (!exResampledOk)
                    {
                        var shared = new WasapiOut(mm, AudioClientShareMode.Shared, useEventSync: true, latency: Math.Clamp(lat, 12, 20));
                        shared.Init(provider);
                        shared.Play();
                        output = shared;
                    }
                }
            }
            else
            {
                var shared = new WasapiOut(mm, AudioClientShareMode.Shared, useEventSync: true, latency: Math.Clamp(lat, 12, 20));
                shared.Init(provider);
                shared.Play();
                output = shared;
            }

            _directDevice = mm;
            _directOut = output;
            _directProvider = provider;
        }
        catch (Exception ex)
        {
            StopDirectOutputLocked();
            _directDeviceName = $"Output err: {ex.Message}";
        }
    }

    private void StopDirectOutputLocked()
    {
        try { _directOut?.Stop(); } catch { }
        try { _directOut?.Dispose(); } catch { }
        _directOut = null;
        _directProvider = null;
        try { _directDevice?.Dispose(); } catch { }
        _directDevice = null;
    }

    public void Stop()
    {
        _isActive = false;
        try { _telemetryTimer?.Dispose(); } catch { }
        _telemetryTimer = null;

        try { _dedicatedCapture?.Dispose(); } catch { }
        _dedicatedCapture = null;

        lock (_outputLock) StopDirectOutputLocked();
        DeactivateZeroBleedIsolation();

        lock (_lock)
        {
            try { _engine?.Dispose(); } catch { }
            _engine = null;
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        Stop();
        _ducker.Dispose();
    }

    private sealed class NativePullSampleProvider : ISampleProvider
    {
        private readonly NativeLiveStemEngine _owner;
        public WaveFormat WaveFormat { get; }

        public NativePullSampleProvider(NativeLiveStemEngine owner, int sampleRate)
        {
            _owner = owner;
            WaveFormat = WaveFormat.CreateIeeeFloatWaveFormat(sampleRate, 2);
        }

        public int Read(float[] buffer, int offset, int count)
            => _owner.PullMixedAudioBlock(buffer, offset, count / 2);
    }
}

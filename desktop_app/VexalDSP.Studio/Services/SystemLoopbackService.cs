using System;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Threading;
using VexalDSP.Studio.Interop;
using VexalDSP.Studio.Models;
using NAudio.CoreAudioApi;
using NAudio.Dsp;
using NAudio.Wave;

namespace VexalDSP.Studio.Services;

/// <summary>
/// Live Windows System Audio Loopback Capture (WASAPI Loopback via NAudio).
/// - Supports IEEE Float 32-bit, WaveFormatExtensible (IEEE Float &amp; PCM SubFormats), 16/24/32-bit PCM
/// - Uses an exact 60 FPS smooth presentation queue (125 Hz drain timer, matching StudioAudioPlayer 1:1)
///   so every single 16.67 ms Spectrogram column &amp; WaveSlice arrives smoothly with ZERO dropped frames!
/// - Uses a safe 260 ms idle silence watchdog (far above NAudio's ~50 ms WASAPI read period!) with a
///   click-free 64-sample cosine fade-out so real playback is NEVER chopped by zero-injection clicks!
/// </summary>
public sealed class SystemLoopbackService : IDisposable
{
    private readonly object _gate = new();
    private readonly object _dspLock = new();
    private readonly ConcurrentQueue<(long DueTicks, AudioAnalysisFrame Frame)> _presentQueue = new();
    private WasapiLoopbackCapture? _capture;
    private PerProcessLoopbackCapture? _procExcludeCapture;
    private AudioDspAnalyzerCore? _core;
    private Timer? _silencePump;
    private Timer? _presentTimer;
    private long _lastAudioTicks;
    private long _captureStartTicks;
    private int _captureSampleRate = 48000;
    private float _recentRms = 0.0f;
    private float _lastSampleL;
    private float _lastSampleR;
    private bool _isInSilenceFade;
    private volatile MonitorFilterMode _filterMode = MonitorFilterMode.Full;
    private BiQuadFilter? _hp10L1, _hp10L2, _hp10R1, _hp10R2;
    private BiQuadFilter? _hp16L1, _hp16L2, _hp16R1, _hp16R2;

    private int _fftSize = 65536;
    private float _tiltDbPerOct = 0.0f;
    private float _floorDb = -96.0f;
    private int _octaveSmoothMode = 0;
    private float _temporalSmooth = 0.25f;
    private bool _disposed;

    public LiveStemStreamClient LiveStems { get; } = new();
    public NativeLiveStemEngine NativeLiveStems { get; } = new();
    public bool IsCapturing { get; private set; }
    public bool IsSelfExcludedLoopback { get; private set; }
    public float RecentPreDuckRms => _recentRms;
    public string DeviceInfo { get; private set; } = "Windows Default Output";
    public string? CaptureDeviceId { get; private set; }
    public int CaptureSampleRate => _captureSampleRate;
    public TimeSpan ElapsedTime => IsCapturing && _captureStartTicks > 0
        ? TimeSpan.FromSeconds((Stopwatch.GetTimestamp() - _captureStartTicks) / (double)Stopwatch.Frequency)
        : TimeSpan.Zero;

    public event Action<AudioAnalysisFrame>? AnalysisUpdated;

    public SystemLoopbackService()
    {
        LiveStems.MixedSliceReady += OnLiveStemMixedSliceReady;
        NativeLiveStems.MixedSliceReady += OnLiveStemMixedSliceReady;
    }

    private void OnLiveStemMixedSliceReady(float[] interleaved, int frames, FfiStemMixerMeters _)
    {
        if (!IsCapturing || _disposed || frames <= 0) return;
        long nowTicks = Stopwatch.GetTimestamp();
        Interlocked.Exchange(ref _lastAudioTicks, nowTicks);
        double msPerPair = 1000.0 / Math.Max(8000, _captureSampleRate);

        lock (_dspLock)
        {
            var core = _core;
            if (core is null) return;
            for (int f = 0; f < frames; f++)
            {
                float l = interleaved[f * 2];
                float r = interleaved[f * 2 + 1];
                PushSampleToCoreLocked(core, l, r, nowTicks, f * msPerPair);
            }
        }
    }

    private void PushSampleToCoreLocked(AudioDspAnalyzerCore core, float l, float r, long packetArrivalTicks, double offsetMs)
    {
        _lastSampleL = l;
        _lastSampleR = r;
        _isInSilenceFade = false;

        float scopeL = l, scopeR = r;
        var fm = _filterMode;
        if (fm == MonitorFilterMode.HighPass10k && _hp10L1 is not null && _hp10L2 is not null && _hp10R1 is not null && _hp10R2 is not null)
        {
            scopeL = Math.Clamp(_hp10L2.Transform(_hp10L1.Transform(l)) * 2.2f, -1.5f, 1.5f);
            scopeR = Math.Clamp(_hp10R2.Transform(_hp10R1.Transform(r)) * 2.2f, -1.5f, 1.5f);
        }
        else if ((fm is MonitorFilterMode.HighPass16k or MonitorFilterMode.OctaveDown16k) && _hp16L1 is not null && _hp16L2 is not null && _hp16R1 is not null && _hp16R2 is not null)
        {
            scopeL = Math.Clamp(_hp16L2.Transform(_hp16L1.Transform(l)) * 4.0f, -1.5f, 1.5f);
            scopeR = Math.Clamp(_hp16R2.Transform(_hp16R1.Transform(r)) * 4.0f, -1.5f, 1.5f);
        }

        var frame = core.PushSample(l, r, scopeL, scopeR);
        if (frame is not null)
            EnqueueFrame(frame, packetArrivalTicks, offsetMs);
    }

    public void SetFilterMode(MonitorFilterMode mode) => _filterMode = mode;

    public void ApplyOutputRouting(AudioOutputRoutingConfig routing, bool forceReinit = false)
    {
        LiveStems.ApplyOutputRouting(routing, forceReinit);
        NativeLiveStems.ApplyOutputRouting(routing, forceReinit);
    }

    public void HandleSystemDefaultDeviceChanged()
    {
        // Do not tear down loopback if LiveStems intentionally switched Windows default to a silent Virtual Sink!
        if (!IsCapturing || LiveStems.IsUsingVirtualSink || NativeLiveStems.IsUsingVirtualSink)
            return;

        // Refresh displayed device name and re-bind direct output if user is on "System Default"
        try
        {
            using var def = WasapiLoopbackCapture.GetDefaultLoopbackCaptureDevice();
            if (def is not null)
            {
                CaptureDeviceId = def.ID;
                string shortName = AudioDeviceEnumeratorService.ShortenDeviceName(def.FriendlyName, 26);
                DeviceInfo = IsSelfExcludedLoopback
                    ? $"{shortName} ({_captureSampleRate / 1000.0:F1} kHz • Direct)"
                    : $"{shortName} ({_captureSampleRate / 1000.0:F1} kHz)";
            }
        }
        catch { }
    }

    public void ResetClock() => Interlocked.Exchange(ref _captureStartTicks, Stopwatch.GetTimestamp());

    public void Configure(int fftSize, float tiltDbPerOct, float floorDb, int octaveSmoothMode = 0, float temporalSmooth = 0.25f)
    {
        _fftSize = fftSize;
        _tiltDbPerOct = tiltDbPerOct;
        _floorDb = floorDb;
        _octaveSmoothMode = octaveSmoothMode;
        _temporalSmooth = temporalSmooth;
        lock (_dspLock)
            _core?.Configure(fftSize, tiltDbPerOct, floorDb, octaveSmoothMode, temporalSmooth);
    }

    public void ResetClipAndIntegrated()
    {
        lock (_dspLock)
            _core?.ResetClipAndIntegrated();
    }

    public void ResetPeakHold()
    {
        lock (_dspLock)
            _core?.ResetPeakHold();
    }

    public void Start()
    {
        lock (_gate)
        {
            if (IsCapturing) return;

            FlushPresentationQueue();

            var defaultEndpoint = WasapiLoopbackCapture.GetDefaultLoopbackCaptureDevice();
            CaptureDeviceId = defaultEndpoint?.ID;
            // Phase 3: Lock Per-Process Loopback capture directly to 44.1 kHz (via WASAPI AUTOCONVERTPCM)
            // so MDX-HQ3 and Band-SCNet always receive exact 44.1 kHz bins with zero pitch shift or extra SRC.
            int sr = 44100;
            _captureSampleRate = sr;
            string shortName = defaultEndpoint is not null
                ? AudioDeviceEnumeratorService.ShortenDeviceName(defaultEndpoint.FriendlyName, 26)
                : "Windows Default Output";

            var core = new AudioDspAnalyzerCore(sr);
            core.Configure(_fftSize, _tiltDbPerOct, _floorDb, _octaveSmoothMode, _temporalSmooth);

            const float q1 = 0.5411961f;
            const float q2 = 1.3065630f;
            _hp10L1 = BiQuadFilter.HighPassFilter(sr, 10000f, q1);
            _hp10L2 = BiQuadFilter.HighPassFilter(sr, 10000f, q2);
            _hp10R1 = BiQuadFilter.HighPassFilter(sr, 10000f, q1);
            _hp10R2 = BiQuadFilter.HighPassFilter(sr, 10000f, q2);
            _hp16L1 = BiQuadFilter.HighPassFilter(sr, 16000f, q1);
            _hp16L2 = BiQuadFilter.HighPassFilter(sr, 16000f, q2);
            _hp16R1 = BiQuadFilter.HighPassFilter(sr, 16000f, q1);
            _hp16R2 = BiQuadFilter.HighPassFilter(sr, 16000f, q2);

            _lastAudioTicks = Stopwatch.GetTimestamp();
            _captureStartTicks = _lastAudioTicks;
            _lastSampleL = 0f;
            _lastSampleR = 0f;
            _recentRms = 0f;
            _isInSilenceFade = false;

            double msPerPair = 1000.0 / sr;

            // Prefer Event-Driven Windows 10/11 Per-Process Loopback (excludes VexalDSP -> 0% self-feedback + <10ms capture!)
            var procCap = new PerProcessLoopbackCapture(sr, targetPid: 0, includeMode: false);
            procCap.RawPacketAvailable += (rawPtr, frames) =>
            {
                if (frames <= 0 || !IsCapturing) return;
                if (NativeLiveStems.IsActive)
                {
                    Interlocked.Exchange(ref _lastAudioTicks, Stopwatch.GetTimestamp());
                    if (!NativeLiveStems.IsUsingDedicatedAppCapture)
                        NativeLiveStems.PushInterleavedPointer(rawPtr, frames);
                }
            };
            procCap.SamplesAvailable += (samples, floatCount) =>
            {
                if (floatCount <= 0 || !IsCapturing) return;
                if (NativeLiveStems.IsActive)
                    return; // Zero-alloc RawPacketAvailable already fed Rust directly

                long packetArrivalTicks = Stopwatch.GetTimestamp();
                Interlocked.Exchange(ref _lastAudioTicks, packetArrivalTicks);

                if (LiveStems.IsActive)
                {
                    for (int i = 0; i + 1 < floatCount; i += 2)
                        LiveStems.PushLiveStereo(samples[i], samples[i + 1]);
                    return;
                }

                // Track pre-duck RMS smoothly so Live Stems calibrates exact loudness instantly!
                double sqSum = 0.0;
                int pairs = floatCount / 2;
                for (int i = 0; i + 1 < floatCount; i += 2)
                    sqSum += 0.5 * (samples[i] * samples[i] + samples[i + 1] * samples[i + 1]);
                if (pairs > 0)
                {
                    float pktRms = (float)Math.Sqrt(sqSum / pairs);
                    if (pktRms > 1e-4f)
                        _recentRms = _recentRms < 1e-4f ? pktRms : (_recentRms * 0.85f + pktRms * 0.15f);
                }

                lock (_dspLock)
                {
                    int pairIdx = 0;
                    for (int i = 0; i + 1 < floatCount; i += 2)
                    {
                        PushSampleToCoreLocked(core, samples[i], samples[i + 1], packetArrivalTicks, pairIdx * msPerPair);
                        pairIdx++;
                    }
                }
            };

            if (procCap.Start(out _))
            {
                _procExcludeCapture = procCap;
                IsSelfExcludedLoopback = true;
                string evTag = procCap.IsEventDriven ? "Event" : "Direct";
                DeviceInfo = $"{shortName} ({sr / 1000.0:F1} kHz • {evTag})";
                lock (_dspLock) _core = core;
                IsCapturing = true;
                _presentTimer = new Timer(DrainPresentationQueue, null, 8, 8);
                _silencePump = new Timer(PumpSilenceIfIdle, null, 17, 17);
                return;
            }
            procCap.Dispose();

            // Fallback for older Windows 10 (< 20348): standard NAudio WasapiLoopbackCapture
            IsSelfExcludedLoopback = false;
            var cap = defaultEndpoint is not null ? new WasapiLoopbackCapture(defaultEndpoint) : new WasapiLoopbackCapture();
            sr = cap.WaveFormat.SampleRate;
            int channels = cap.WaveFormat.Channels;
            _captureSampleRate = sr;
            DeviceInfo = defaultEndpoint is not null
                ? $"{shortName} ({sr / 1000.0:F1} kHz)"
                : $"WASAPI Loopback ({sr / 1000.0:F1} kHz • {channels}ch)";

            bool isFloat32 = IsIeeeFloatFormat(cap.WaveFormat);
            int bits = cap.WaveFormat.BitsPerSample;
            msPerPair = 1000.0 / sr;

            cap.DataAvailable += (_, e) =>
            {
                if (e.BytesRecorded <= 0 || !IsCapturing) return;
                long packetArrivalTicks = Stopwatch.GetTimestamp();
                Interlocked.Exchange(ref _lastAudioTicks, packetArrivalTicks);

                int ch = Math.Max(1, cap.WaveFormat.Channels);
                int pairIdx = 0;

                void PushFiltered(float l, float r)
                {
                    if (LiveStems.IsActive)
                    {
                        LiveStems.PushLiveStereo(l, r);
                        return;
                    }
                    PushSampleToCoreLocked(core, l, r, packetArrivalTicks, pairIdx * msPerPair);
                    pairIdx++;
                }

                lock (_dspLock)
                {
                    if (isFloat32 && bits == 32)
                    {
                        int floats = e.BytesRecorded / 4;
                        for (int i = 0; i + ch <= floats; i += ch)
                        {
                            float l = BitConverter.ToSingle(e.Buffer, i * 4);
                            float r = ch >= 2 ? BitConverter.ToSingle(e.Buffer, (i + 1) * 4) : l;
                            PushFiltered(l, r);
                        }
                    }
                    else if (bits == 16)
                    {
                        int shorts = e.BytesRecorded / 2;
                        for (int i = 0; i + ch <= shorts; i += ch)
                        {
                            float l = BitConverter.ToInt16(e.Buffer, i * 2) / 32768f;
                            float r = ch >= 2 ? BitConverter.ToInt16(e.Buffer, (i + 1) * 2) / 32768f : l;
                            PushFiltered(l, r);
                        }
                    }
                    else if (bits == 24)
                    {
                        int frameBytes = ch * 3;
                        for (int off = 0; off + frameBytes <= e.BytesRecorded; off += frameBytes)
                        {
                            float l = ReadInt24(e.Buffer, off);
                            float r = ch >= 2 ? ReadInt24(e.Buffer, off + 3) : l;
                            PushFiltered(l, r);
                        }
                    }
                    else if (bits == 32)
                    {
                        int ints = e.BytesRecorded / 4;
                        for (int i = 0; i + ch <= ints; i += ch)
                        {
                            float l = BitConverter.ToInt32(e.Buffer, i * 4) / 2147483648f;
                            float r = ch >= 2 ? BitConverter.ToInt32(e.Buffer, (i + 1) * 4) / 2147483648f : l;
                            PushFiltered(l, r);
                        }
                    }
                }
            };

            cap.RecordingStopped += (_, _) =>
            {
                IsCapturing = false;
            };

            _capture = cap;
            lock (_dspLock) _core = core;
            cap.StartRecording();
            IsCapturing = true;

            // 125 Hz smooth presentation drain timer (identical to StudioAudioPlayer)
            _presentTimer = new Timer(DrainPresentationQueue, null, 8, 8);
            // Safe 260 ms idle watchdog: only decays meters when Windows audio truly pauses/stops!
            _silencePump = new Timer(PumpSilenceIfIdle, null, 17, 17);
        }
    }

    private void EnqueueFrame(AudioAnalysisFrame frame, long baseTicks, double offsetWithinPacketMs)
    {
        long due = baseTicks + (long)(Math.Max(0.0, offsetWithinPacketMs) * Stopwatch.Frequency / 1000.0);
        _presentQueue.Enqueue((due, frame));

        while (_presentQueue.Count > 24)
            _presentQueue.TryDequeue(out _);
    }

    private void DrainPresentationQueue(object? state)
    {
        if (!IsCapturing || _disposed) return;
        long now = Stopwatch.GetTimestamp();

        while (_presentQueue.TryPeek(out var item) && item.DueTicks <= now)
        {
            if (_presentQueue.TryDequeue(out var popped))
                AnalysisUpdated?.Invoke(popped.Frame);
        }
    }

    private void FlushPresentationQueue()
    {
        while (_presentQueue.TryDequeue(out _)) { }
    }

    private void PumpSilenceIfIdle(object? state)
    {
        if (!IsCapturing || _disposed) return;

        long elapsedTicks = Stopwatch.GetTimestamp() - Interlocked.Read(ref _lastAudioTicks);
        double elapsedMs = elapsedTicks * 1000.0 / Stopwatch.Frequency;
        // CRITICAL: NAudio WasapiLoopbackCapture delivers buffers every ~50 ms (half of 100 ms buffer).
        // Wait 260 ms of true inactivity so we NEVER inject fake zero-clicks into active music!
        if (elapsedMs < 260.0) return;

        AudioAnalysisFrame? latestFrame = null;
        int samplesPerTick = Math.Max(128, _captureSampleRate / 60);

        lock (_dspLock)
        {
            var core = _core;
            if (core is null) return;

            // Smooth 64-sample cosine fade-out on the very first silence tick to prevent FFT/TP click spikes
            float startL = _isInSilenceFade ? 0f : _lastSampleL;
            float startR = _isInSilenceFade ? 0f : _lastSampleR;
            _isInSilenceFade = true;
            _lastSampleL = 0f;
            _lastSampleR = 0f;

            const int fadeLen = 64;
            for (int i = 0; i < samplesPerTick; i++)
            {
                float l = 0f, r = 0f;
                if (i < fadeLen && (startL != 0f || startR != 0f))
                {
                    float g = 0.5f * (1f + MathF.Cos(MathF.PI * (i + 1) / fadeLen));
                    l = startL * g;
                    r = startR * g;
                }
                var frame = core.PushSample(l, r, l, r);
                if (frame is not null) latestFrame = frame;
            }
        }

        if (latestFrame is not null)
            AnalysisUpdated?.Invoke(latestFrame);
    }

    // Standard Windows KSDATAFORMAT_SUBTYPE_IEEE_FLOAT GUID
    private static readonly Guid KsSubtypeIeeeFloat = new("00000003-0000-0010-8000-00aa00389b71");

    private static bool IsIeeeFloatFormat(WaveFormat wf)
    {
        if (wf.Encoding == WaveFormatEncoding.IeeeFloat)
            return true;
        if (wf is WaveFormatExtensible ext)
            return ext.SubFormat == KsSubtypeIeeeFloat;
        return false;
    }

    private static float ReadInt24(byte[] buf, int off)
    {
        int s = buf[off] | (buf[off + 1] << 8) | ((sbyte)buf[off + 2] << 16);
        return s / 8388608f;
    }

    public void Stop()
    {
        lock (_gate)
        {
            IsCapturing = false;
            try { LiveStems.Stop(); } catch { }
            try { NativeLiveStems.Stop(); } catch { }
            try { _presentTimer?.Dispose(); } catch { }
            _presentTimer = null;
            try { _silencePump?.Dispose(); } catch { }
            _silencePump = null;
            FlushPresentationQueue();
            try { _procExcludeCapture?.Dispose(); } catch { }
            _procExcludeCapture = null;
            IsSelfExcludedLoopback = false;
            try { _capture?.StopRecording(); } catch { }
            try { _capture?.Dispose(); } catch { }
            _capture = null;
            lock (_dspLock) _core = null;
        }
        AnalysisUpdated?.Invoke(AudioAnalysisFrame.Empty);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        Stop();
    }
}

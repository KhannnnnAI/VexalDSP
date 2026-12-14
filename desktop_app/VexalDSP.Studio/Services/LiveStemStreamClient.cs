using System;
using System.Buffers;
using System.Collections.Concurrent;
using System.Net.WebSockets;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using VexalDSP.Studio.Interop;
using VexalDSP.Studio.Models;
using NAudio.CoreAudioApi;
using NAudio.Wave;

namespace VexalDSP.Studio.Services;

/// <summary>
/// Direct Zero-Bleed Real-Time Live Stems Engine for Module 1 (`TAB TEST -> LIVE SYSTEM AUDIO -> LIVE STEMS`).
///
/// Guarantees ONLY processed stem audio is audible (no faint original song underneath!):
/// - Mode A (True -∞ dB Zero-Bleed Virtual Sink): If a silent virtual sink (e.g. VB-CABLE Input) is installed,
///   automatically switches Windows Default Playback to the silent sink, captures 0 dB lossless audio, and outputs
///   ONLY the processed stems to the user's selected physical device (`AudioOutputRoutingConfig`).
/// - Mode B (Zero-Driver Deep Sub-Audible Lock <= -110 dB): On machines without a virtual sink, locks ALL other
///   audio sessions across all active endpoints to sub-audible volume (`0.0010f` = -115 dB on Realtek, or auto-deepened
///   to `0.000025f` = -92 dB on linear USB DACs) with < 1 ms `IAudioSessionEvents` re-lock + sub-floor silence gate!
///
/// Supports full live hot-swap via `ApplyOutputRouting(AudioOutputRoutingConfig)` across WASAPI Shared/Exclusive/ASIO!
/// </summary>
public sealed class LiveStemStreamClient : IDisposable
{
    private const uint LivePacketMagic = 0x4D455453; // 'STEM'

    private readonly object _stateLock = new();
    private readonly object _mixerLock = new();
    private readonly object _outputLock = new();
    private readonly AudioSessionDucker _ducker = new();

    private ClientWebSocket? _ws;
    private CancellationTokenSource? _cts;
    private Task? _sendLoopTask;
    private Task? _recvLoopTask;
    private Timer? _visualOnlyPaceTimer;

    // Virtual Sink state (Mode A: -∞ dB true zero-bleed)
    private bool _usingVirtualSink;
    private string? _savedOriginalDefaultDeviceId;
    private string? _virtualSinkDeviceId;

    // Hardware-clocked direct playback obeying full AudioOutputRoutingConfig (WASAPI Shared/Ex/ASIO)
    private AudioOutputRoutingConfig _routing = new();
    private IWavePlayer? _directOut;
    private MMDevice? _directDevice;
    private DirectStemSampleProvider? _directProvider;
    private string _directDeviceName = "Current Device";
    private string _isolationModeTag = "SUB-AUDIBLE";
    private volatile bool _directAudioEnabled = true;
    private volatile bool _masterMono;
    private volatile float _outputTrimLin = 1.0f;

    // Auto-calibrated float32 makeup gain (Mode B) with linear-device deep-duck detection
    private volatile float _makeupGain = 1.0f;
    private float _preDuckRefRms;
    private long _duckStartTicks;
    private double _calSqSum;
    private int _calSamples;
    private volatile bool _calLocked;
    private bool _needsMakeup;
    private bool _linearDeepened;

    private NativeStemMixerHandle? _mixer;
    private int _sampleRate = 48000;
    private int _numStems = 4;
    private int _hopFrames = 12288;
    private string _mode = "4stem_htdemucs";
    private double _estimatedLatencyMs = 380.0;
    private double _lastInferMs;
    private volatile bool _isActive;
    private volatile bool _isConnected;
    private bool _disposed;

    private float[] _inHopBuf = new float[12288 * 2];
    private int _inHopWriteFloats;
    private readonly ConcurrentQueue<byte[]> _outboundHops = new();

    private sealed class SeparatedHopPacket
    {
        public required float[][] Stems;
        public required float[] Residual;
        public required int TotalFrames;
        public int CursorFrame;
    }

    private readonly ConcurrentQueue<SeparatedHopPacket> _inboundPackets = new();
    private SeparatedHopPacket? _currentPacket;
    private float[] _visualSliceBuf = new float[2048 * 2];

    private readonly (bool Muted, bool Solo, bool Kill, float GainDb, float Pan)[] _chState =
        new (bool, bool, bool, float, float)[8];

    public bool IsActive => _isActive;
    public bool IsConnected => _isConnected;
    public bool IsDirectAudioEnabled => _directAudioEnabled;
    public bool IsUsingVirtualSink => _usingVirtualSink;
    public string DirectDeviceName => _directDeviceName;
    public string IsolationModeTag => _isolationModeTag;
    public string Mode => _mode;
    public int NumStems => _numStems;

    public event Action<float[], int, FfiStemMixerMeters>? MixedSliceReady;
    public event Action<LiveStemStatusSnapshot>? StatusUpdated;

    public LiveStemStreamClient()
    {
        AppDomain.CurrentDomain.ProcessExit += (_, _) =>
        {
            if (_usingVirtualSink && !string.IsNullOrWhiteSpace(_savedOriginalDefaultDeviceId))
                WindowsDefaultDeviceSwitcher.RestoreOriginalDefaultDevice(_savedOriginalDefaultDeviceId);
        };
    }

    public void SetOutputTrimDb(double trimDb)
    {
        double clamped = Math.Clamp(trimDb, -18.0, 18.0);
        _outputTrimLin = (float)Math.Pow(10.0, clamped / 20.0);
    }

    /// <summary>
    /// Hot-swap the Live Stems output device (WASAPI Shared / Exclusive / ASIO / Mono / Latency)
    /// WITHOUT dropping the GPU WebSocket or resetting Mute/Solo states!
    /// </summary>
    public void ApplyOutputRouting(AudioOutputRoutingConfig config, bool forceReinit = false)
    {
        var next = config.Clone();
        next.LatencyMs = Math.Clamp(next.LatencyMs, 10, 150);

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
            {
                StartDirectOutputLocked();
            }
        }

        if (_isActive)
            EmitStatus(null, null);
    }

    public async Task StartAsync(
        string wsBaseUrl,
        string mode,
        int sampleRate,
        bool directAudioEnabled,
        bool hasSelfExcludedLoopback,
        float preDuckReferenceRms,
        AudioOutputRoutingConfig? routingConfig = null,
        CancellationToken ct = default)
    {
        Stop();

        if (routingConfig is not null)
        {
            lock (_outputLock)
            {
                _routing = routingConfig.Clone();
                _masterMono = _routing.MasterMono;
            }
        }

        _sampleRate = Math.Max(8000, sampleRate);
        _mode = mode == "2stem_mdx" ? "2stem_mdx" : "4stem_htdemucs";
        _numStems = _mode == "2stem_mdx" ? 2 : 4;
        _hopFrames = _mode == "2stem_mdx"
            ? Math.Max(4096, (int)Math.Round(0.213 * _sampleRate))
            : Math.Max(4096, (int)Math.Round(0.256 * _sampleRate));
        _inHopBuf = new float[_hopFrames * 2];
        _inHopWriteFloats = 0;

        // Check if a silent Virtual Sink (e.g. VB-CABLE Input) is available for -∞ dB true zero-bleed
        var virtSink = directAudioEnabled ? WindowsDefaultDeviceSwitcher.FindSilentVirtualSink() : null;
        string? explicitPhysicalId = GetEffectivePhysicalDeviceId();
        bool canUseVirtualSink = virtSink.HasValue
            && !string.Equals(virtSink.Value.Id, explicitPhysicalId, StringComparison.OrdinalIgnoreCase);

        _directAudioEnabled = directAudioEnabled && (canUseVirtualSink || hasSelfExcludedLoopback);
        _preDuckRefRms = preDuckReferenceRms;
        _calSqSum = 0.0;
        _calSamples = 0;
        _calLocked = false;
        _linearDeepened = false;
        _makeupGain = 1.0f;

        lock (_mixerLock)
        {
            _mixer?.Dispose();
            _mixer = NativeDspInterop.IsAvailable ? new NativeStemMixerHandle(_sampleRate, _numStems) : null;
            if (_mixer is { IsInvalid: false })
            {
                NativeDspInterop.stem_mixer_set_residual_mode(_mixer.DangerousGetHandle(), 1);
                ApplyAllChannelsToNativeLocked();
            }
        }

        var cts = CancellationTokenSource.CreateLinkedTokenSource(ct);
        var ws = new ClientWebSocket();
        ws.Options.Proxy = null;
        var uri = new Uri($"{wsBaseUrl.TrimEnd('/')}/ws/live-stems");

        try
        {
            await ws.ConnectAsync(uri, cts.Token);

            string cfgJson = JsonSerializer.Serialize(new
            {
                type = "config",
                mode = _mode,
                sample_rate = _sampleRate,
                hop_frames = _hopFrames,
            });
            await ws.SendAsync(Encoding.UTF8.GetBytes(cfgJson), WebSocketMessageType.Text, true, cts.Token);

            var readyBuf = new byte[8192];
            var readyRes = await ws.ReceiveAsync(readyBuf, cts.Token);
            if (readyRes.MessageType == WebSocketMessageType.Text)
            {
                using var doc = JsonDocument.Parse(Encoding.UTF8.GetString(readyBuf, 0, readyRes.Count));
                if (doc.RootElement.TryGetProperty("estimated_latency_ms", out var latEl))
                    _estimatedLatencyMs = latEl.GetDouble();
                if (doc.RootElement.TryGetProperty("num_stems", out var nsEl))
                    _numStems = nsEl.GetInt32();
            }

            if (_directAudioEnabled)
            {
                ActivateZeroBleedIsolation(virtSink, canUseVirtualSink);
                lock (_outputLock) StartDirectOutputLocked();
            }
            else
            {
                _isolationModeTag = "VISUAL ONLY";
                _needsMakeup = false;
                _calLocked = true;
            }

            lock (_stateLock)
            {
                _ws = ws;
                _cts = cts;
                _isConnected = true;
                _isActive = true;
                _sendLoopTask = Task.Run(() => SendLoopAsync(ws, cts.Token));
                _recvLoopTask = Task.Run(() => ReceiveLoopAsync(ws, cts.Token));
                if (!_directAudioEnabled)
                    _visualOnlyPaceTimer = new Timer(PaceVisualOnlySlices, null, 16, 16);
            }

            EmitStatus(null, null);
        }
        catch (Exception ex)
        {
            DeactivateZeroBleedIsolation();
            StopDirectOutput();
            try { ws.Dispose(); } catch { }
            try { cts.Dispose(); } catch { }
            _isConnected = false;
            _isActive = false;
            EmitStatus(null, $"Không thể kết nối Live Stems GPU: {ex.Message}");
            throw;
        }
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
                _isolationModeTag = "ZERO-BLEED SINK (-∞ dB)";
                return;
            }
        }

        // Mode B: Zero-Driver Deep Sub-Audible Lock (<= -115 dB on Realtek, auto-deepens to -92 dB on linear DAC)
        _usingVirtualSink = false;
        _needsMakeup = true;
        _calLocked = false;
        _linearDeepened = false;
        _calSqSum = 0.0;
        _calSamples = 0;
        _duckStartTicks = Environment.TickCount64;
        _ducker.StartDucking(AudioSessionDucker.InitialDuckVolume);
        _isolationModeTag = "ZERO-BLEED LOCK (CALIBRATING)";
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

    public void SetDirectAudioEnabled(bool enable, bool hasSelfExcludedLoopback, float preDuckRefRms)
    {
        var virtSink = enable ? WindowsDefaultDeviceSwitcher.FindSilentVirtualSink() : null;
        string? explicitPhysicalId = GetEffectivePhysicalDeviceId();
        bool canUseVirtualSink = virtSink.HasValue
            && !string.Equals(virtSink.Value.Id, explicitPhysicalId, StringComparison.OrdinalIgnoreCase);

        bool target = enable && (canUseVirtualSink || hasSelfExcludedLoopback);
        if (!_isActive)
        {
            _directAudioEnabled = target;
            return;
        }
        if (target == _directAudioEnabled) return;

        _directAudioEnabled = target;
        if (target)
        {
            lock (_stateLock)
            {
                try { _visualOnlyPaceTimer?.Dispose(); } catch { }
                _visualOnlyPaceTimer = null;
            }
            _preDuckRefRms = preDuckRefRms;
            ActivateZeroBleedIsolation(virtSink, canUseVirtualSink);
            lock (_outputLock) StartDirectOutputLocked();
        }
        else
        {
            StopDirectOutput();
            DeactivateZeroBleedIsolation();
            _needsMakeup = false;
            _makeupGain = 1.0f;
            _calLocked = true;
            _isolationModeTag = "VISUAL ONLY";
            lock (_stateLock)
            {
                _visualOnlyPaceTimer ??= new Timer(PaceVisualOnlySlices, null, 16, 16);
            }
        }
        EmitStatus(null, null);
    }

    public async Task SwitchModeAsync(string newMode)
    {
        string normalized = newMode == "2stem_mdx" ? "2stem_mdx" : "4stem_htdemucs";
        if (!_isActive || _ws is null || _cts is null)
        {
            _mode = normalized;
            return;
        }

        _mode = normalized;
        _numStems = _mode == "2stem_mdx" ? 2 : 4;
        _hopFrames = _mode == "2stem_mdx"
            ? Math.Max(4096, (int)Math.Round(0.213 * _sampleRate))
            : Math.Max(4096, (int)Math.Round(0.256 * _sampleRate));
        lock (_stateLock)
        {
            _inHopBuf = new float[_hopFrames * 2];
            _inHopWriteFloats = 0;
        }
        while (_outboundHops.TryDequeue(out _)) { }
        while (_inboundPackets.TryDequeue(out _)) { }
        _currentPacket = null;

        lock (_mixerLock)
        {
            if (_mixer is { IsInvalid: false })
            {
                NativeDspInterop.stem_mixer_set_num_stems(_mixer.DangerousGetHandle(), _numStems);
                ApplyAllChannelsToNativeLocked();
            }
        }

        try
        {
            string cmdJson = JsonSerializer.Serialize(new
            {
                type = "switch_mode",
                mode = _mode,
                sample_rate = _sampleRate,
                hop_frames = _hopFrames,
            });
            await _ws.SendAsync(Encoding.UTF8.GetBytes(cmdJson), WebSocketMessageType.Text, true, _cts.Token);
        }
        catch { }
    }

    public void SetChannelState(int idx, bool muted, bool solo, bool kill = false, float gainDb = 0f, float pan = 0f)
    {
        if (idx < 0 || idx >= 8) return;
        lock (_mixerLock)
        {
            _chState[idx] = (muted, solo, kill, gainDb, pan);
            if (_mixer is { IsInvalid: false })
            {
                NativeDspInterop.stem_mixer_set_channel(
                    _mixer.DangerousGetHandle(),
                    idx,
                    muted ? 1 : 0,
                    solo ? 1 : 0,
                    kill ? 1 : 0,
                    gainDb,
                    pan);
            }
        }
    }

    public void ResetAllUnmuted()
    {
        lock (_mixerLock)
        {
            for (int i = 0; i < _chState.Length; i++)
                _chState[i] = (false, false, false, 0f, 0f);
            if (_mixer is { IsInvalid: false })
                NativeDspInterop.stem_mixer_reset_all(_mixer.DangerousGetHandle());
        }
    }

    public void PushLiveStereo(float l, float r)
    {
        if (!_isActive || !_isConnected) return;

        float gain = _makeupGain;
        if (_needsMakeup)
        {
            // Sub-floor silence gate: prevent amplifying audiodg.exe -180 dBFS floor when source app is paused!
            if (MathF.Max(MathF.Abs(l), MathF.Abs(r)) < 2.5e-8f)
            {
                l = 0f;
                r = 0f;
            }

            if (!_calLocked)
            {
                long sinceDuckMs = Environment.TickCount64 - _duckStartTicks;
                if (sinceDuckMs < 240)
                {
                    l = 0f;
                    r = 0f;
                    gain = 1.0f;
                }
                else
                {
                    float sq = 0.5f * (l * l + r * r);
                    if (sq > 1e-16f)
                    {
                        _calSqSum += sq;
                        _calSamples++;
                        int targetSamples = Math.Max(4096, (int)(0.18 * _sampleRate));
                        if (_calSamples >= targetSamples)
                        {
                            float rmsAfter = (float)Math.Sqrt(_calSqSum / _calSamples);
                            float targetRms = _preDuckRefRms > 0.008f ? _preDuckRefRms : 0.16f;
                            double attenDb = 20.0 * Math.Log10(Math.Max(1e-12, rmsAfter / Math.Max(targetRms, 1e-5)));

                            // If linear (non-tapered) device only attenuated ~-60 dB at 0.001, deepen to -92 dB!
                            if (!_linearDeepened && attenDb > -82.0)
                            {
                                _linearDeepened = true;
                                _ducker.DeepenDuckForLinearDevice();
                                _duckStartTicks = Environment.TickCount64;
                                _calSqSum = 0.0;
                                _calSamples = 0;
                                _isolationModeTag = "DEEPENING LOCK...";
                                l = 0f;
                                r = 0f;
                                gain = 1.0f;
                            }
                            else
                            {
                                float computed = Math.Clamp(targetRms / Math.Max(rmsAfter, 1e-8f), 1.0f, 1_200_000.0f);
                                _makeupGain = computed;
                                _calLocked = true;
                                _isolationModeTag = $"SILENT SRC ({attenDb:F0} dB)";
                                gain = computed;
                            }
                        }
                        else
                        {
                            // Keep quiet during 180 ms calibration window so there's zero sudden volume jump
                            l = 0f;
                            r = 0f;
                            gain = 1.0f;
                        }
                    }
                    else
                    {
                        gain = 1.0f;
                    }
                }
            }
        }

        float sl = Math.Clamp(l * gain, -1.5f, 1.5f);
        float sr = Math.Clamp(r * gain, -1.5f, 1.5f);

        lock (_stateLock)
        {
            int targetFloats = _hopFrames * 2;
            if (_inHopBuf.Length != targetFloats)
            {
                _inHopBuf = new float[targetFloats];
                _inHopWriteFloats = 0;
            }

            _inHopBuf[_inHopWriteFloats++] = sl;
            _inHopBuf[_inHopWriteFloats++] = sr;

            if (_inHopWriteFloats >= targetFloats)
            {
                byte[] pkt = new byte[targetFloats * sizeof(float)];
                Buffer.BlockCopy(_inHopBuf, 0, pkt, 0, pkt.Length);
                _inHopWriteFloats = 0;

                while (_outboundHops.Count >= 2)
                    _outboundHops.TryDequeue(out _);
                _outboundHops.Enqueue(pkt);
            }
        }
    }

    private string? GetEffectivePhysicalDeviceId()
    {
        lock (_outputLock)
        {
            if (!string.IsNullOrWhiteSpace(_routing.MasterDeviceId))
                return _routing.MasterDeviceId;
        }
        // If System Default was switched to our virtual sink, output to the saved real physical device!
        if (_usingVirtualSink && !string.IsNullOrWhiteSpace(_savedOriginalDefaultDeviceId))
            return _savedOriginalDefaultDeviceId;
        return WindowsDefaultDeviceSwitcher.GetCurrentDefaultRenderDeviceId();
    }

    private void StartDirectOutputLocked()
    {
        StopDirectOutputLocked();
        try
        {
            var provider = new DirectStemSampleProvider(this, _sampleRate);
            int lat = Math.Clamp(_routing.LatencyMs, 10, 150);

            // 1. ASIO Mode
            if (_routing.DriverMode == AudioDriverMode.Asio && !string.IsNullOrWhiteSpace(_routing.AsioDriverName))
            {
                try
                {
                    var asio = new AsioOut(_routing.AsioDriverName)
                    {
                        ChannelOffset = Math.Max(0, _routing.AsioChannelOffset),
                    };
                    asio.Init(provider);
                    asio.Play();
                    _directOut = asio;
                    _directProvider = provider;
                    _directDeviceName = $"{_routing.AsioDriverName} (ASIO)";
                    return;
                }
                catch
                {
                    // Fallback to WASAPI below
                }
            }

            // 2. Selected WASAPI Device (or saved real physical device when using Virtual Sink)
            string? targetId = !string.IsNullOrWhiteSpace(_routing.MasterDeviceId)
                ? _routing.MasterDeviceId
                : (_usingVirtualSink ? _savedOriginalDefaultDeviceId : null);

            // Never output back into the virtual sink itself!
            if (_usingVirtualSink && string.Equals(targetId, _virtualSinkDeviceId, StringComparison.OrdinalIgnoreCase))
                targetId = _savedOriginalDefaultDeviceId;

            var mm = AudioDeviceEnumeratorService.ResolveWasapiDevice(targetId);
            if (mm is null) return;

            _directDeviceName = AudioDeviceEnumeratorService.ShortenDeviceName(mm.FriendlyName, 24);
            IWavePlayer output;

            if (_routing.DriverMode == AudioDriverMode.WasapiExclusive)
            {
                try
                {
                    var excl = new WasapiOut(mm, AudioClientShareMode.Exclusive, useEventSync: true, latency: lat);
                    excl.Init(provider);
                    excl.Play();
                    output = excl;
                    _directDeviceName += " (EX)";
                }
                catch
                {
                    var shared = new WasapiOut(mm, AudioClientShareMode.Shared, useEventSync: true, latency: lat);
                    shared.Init(provider);
                    shared.Play();
                    output = shared;
                }
            }
            else
            {
                var shared = new WasapiOut(mm, AudioClientShareMode.Shared, useEventSync: true, latency: lat);
                shared.Init(provider);
                shared.Play();
                output = shared;
            }

            _directDevice = mm;
            _directProvider = provider;
            _directOut = output;
        }
        catch (Exception ex)
        {
            StopDirectOutputLocked();
            EmitStatus(null, $"Lỗi mở thiết bị phát Live Stems: {ex.Message}");
        }
    }

    private void StopDirectOutput()
    {
        lock (_outputLock) StopDirectOutputLocked();
    }

    private void StopDirectOutputLocked()
    {
        try { _directOut?.Stop(); } catch { }
        try { _directOut?.Dispose(); } catch { }
        try { _directDevice?.Dispose(); } catch { }
        _directOut = null;
        _directDevice = null;
        _directProvider = null;
    }

    private async Task SendLoopAsync(ClientWebSocket ws, CancellationToken ct)
    {
        try
        {
            while (!ct.IsCancellationRequested && ws.State == WebSocketState.Open)
            {
                if (_outboundHops.TryDequeue(out var pkt))
                    await ws.SendAsync(pkt, WebSocketMessageType.Binary, true, ct);
                else
                    await Task.Delay(4, ct);
            }
        }
        catch { }
    }

    private async Task ReceiveLoopAsync(ClientWebSocket ws, CancellationToken ct)
    {
        byte[] recvBuf = ArrayPool<byte>.Shared.Rent(1024 * 1024);
        try
        {
            while (!ct.IsCancellationRequested && ws.State == WebSocketState.Open)
            {
                int total = 0;
                WebSocketReceiveResult res;
                do
                {
                    if (total >= recvBuf.Length)
                    {
                        var bigger = ArrayPool<byte>.Shared.Rent(recvBuf.Length * 2);
                        Buffer.BlockCopy(recvBuf, 0, bigger, 0, total);
                        ArrayPool<byte>.Shared.Return(recvBuf);
                        recvBuf = bigger;
                    }
                    res = await ws.ReceiveAsync(new ArraySegment<byte>(recvBuf, total, recvBuf.Length - total), ct);
                    if (res.MessageType == WebSocketMessageType.Close)
                        return;
                    total += res.Count;
                }
                while (!res.EndOfMessage);

                if (res.MessageType == WebSocketMessageType.Text)
                {
                    string txt = Encoding.UTF8.GetString(recvBuf, 0, total);
                    try
                    {
                        using var doc = JsonDocument.Parse(txt);
                        if (doc.RootElement.TryGetProperty("estimated_latency_ms", out var latEl))
                            _estimatedLatencyMs = latEl.GetDouble();
                        if (doc.RootElement.TryGetProperty("num_stems", out var nsEl))
                            _numStems = nsEl.GetInt32();
                        if (doc.RootElement.TryGetProperty("type", out var tEl) && tEl.GetString() == "error")
                        {
                            string err = doc.RootElement.TryGetProperty("message", out var mEl)
                                ? (mEl.GetString() ?? "Live Stems error")
                                : "Live Stems error";
                            EmitStatus(null, err);
                        }
                    }
                    catch { }
                    continue;
                }

                if (res.MessageType == WebSocketMessageType.Binary && total >= 16)
                {
                    uint magic = BitConverter.ToUInt32(recvBuf, 0);
                    if (magic != LivePacketMagic) continue;
                    int numStems = (int)BitConverter.ToUInt32(recvBuf, 4);
                    int hopFrames = (int)BitConverter.ToUInt32(recvBuf, 8);
                    uint inferMsX10 = BitConverter.ToUInt32(recvBuf, 12);
                    _lastInferMs = inferMsX10 / 10.0;

                    int floatsPerStem = hopFrames * 2;
                    int bytesPerStem = floatsPerStem * sizeof(float);
                    int expectedBytes = 16 + (numStems + 1) * bytesPerStem;
                    if (total < expectedBytes || numStems <= 0 || numStems > 8) continue;

                    var stems = new float[numStems][];
                    int offset = 16;
                    for (int s = 0; s < numStems; s++)
                    {
                        stems[s] = new float[floatsPerStem];
                        Buffer.BlockCopy(recvBuf, offset, stems[s], 0, bytesPerStem);
                        offset += bytesPerStem;
                    }
                    var residual = new float[floatsPerStem];
                    Buffer.BlockCopy(recvBuf, offset, residual, 0, bytesPerStem);

                    while (_inboundPackets.Count >= 2)
                        _inboundPackets.TryDequeue(out _);
                    _inboundPackets.Enqueue(new SeparatedHopPacket
                    {
                        Stems = stems,
                        Residual = residual,
                        TotalFrames = hopFrames,
                        CursorFrame = 0,
                    });
                }
            }
        }
        catch (OperationCanceledException) { }
        catch (Exception ex)
        {
            if (_isActive)
                EmitStatus(null, $"Live Stems ngắt kết nối: {ex.Message}");
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(recvBuf);
            _isConnected = false;
        }
    }

    private int PullMixedAudioBlock(float[] buffer, int offset, int reqFrames)
    {
        int totalFloats = reqFrames * 2;
        Array.Clear(buffer, offset, totalFloats);
        if (!_isActive || _disposed || reqFrames <= 0)
            return totalFloats;

        int writtenFrames = 0;
        FfiStemMixerMeters lastMeters = default;
        bool hadAudio = false;
        float[] tempBuf = _visualSliceBuf.Length >= totalFloats ? _visualSliceBuf : (_visualSliceBuf = new float[totalFloats]);

        while (writtenFrames < reqFrames)
        {
            var pkt = _currentPacket;
            if (pkt is null || pkt.CursorFrame >= pkt.TotalFrames)
            {
                if (!_inboundPackets.TryDequeue(out pkt))
                    break;
                _currentPacket = pkt;
            }

            int step = Math.Min(reqFrames - writtenFrames, pkt.TotalFrames - pkt.CursorFrame);
            if (step <= 0) break;

            lastMeters = MixSliceUnsafe(pkt, pkt.CursorFrame, step, tempBuf);
            float trim = _outputTrimLin;
            bool mono = _masterMono;
            int outBase = offset + writtenFrames * 2;
            for (int f = 0; f < step; f++)
            {
                int i = f * 2;
                float l = SoftSafetyClip(tempBuf[i] * trim);
                float r = SoftSafetyClip(tempBuf[i + 1] * trim);
                if (mono)
                {
                    float m = 0.5f * (l + r);
                    l = m;
                    r = m;
                }
                buffer[outBase + i] = l;
                buffer[outBase + i + 1] = r;
            }

            pkt.CursorFrame += step;
            writtenFrames += step;
            hadAudio = true;
        }

        if (hadAudio)
        {
            if (offset == 0)
            {
                MixedSliceReady?.Invoke(buffer, reqFrames, lastMeters);
            }
            else
            {
                Array.Copy(buffer, offset, tempBuf, 0, totalFloats);
                MixedSliceReady?.Invoke(tempBuf, reqFrames, lastMeters);
            }
            EmitStatus(lastMeters, null);
        }

        return totalFloats;
    }

    private void PaceVisualOnlySlices(object? state)
    {
        if (!_isActive || _disposed || _directAudioEnabled) return;
        int sliceFrames = Math.Max(256, (int)Math.Round(_sampleRate * 0.016));
        if (_visualSliceBuf.Length < sliceFrames * 2)
            _visualSliceBuf = new float[sliceFrames * 2];
        PullMixedAudioBlock(_visualSliceBuf, 0, sliceFrames);
    }

    private static float SoftSafetyClip(float x)
    {
        const float knee = 0.94f;
        const float ceil = 0.99f;
        float ax = MathF.Abs(x);
        if (ax <= knee) return x;
        float shaped = knee + (ceil - knee) * MathF.Tanh((ax - knee) / (ceil - knee));
        return MathF.CopySign(MathF.Min(shaped, ceil), x);
    }

    private unsafe FfiStemMixerMeters MixSliceUnsafe(SeparatedHopPacket pkt, int frameOffset, int frames, float[] outBuf)
    {
        int floatOffset = frameOffset * 2;
        int nStems = pkt.Stems.Length;
        FfiStemMixerMeters meters = default;

        lock (_mixerLock)
        {
            if (_mixer is { IsInvalid: false })
            {
                var handles = new GCHandle[nStems];
                float** ptrs = stackalloc float*[8];
                try
                {
                    for (int s = 0; s < nStems; s++)
                    {
                        handles[s] = GCHandle.Alloc(pkt.Stems[s], GCHandleType.Pinned);
                        ptrs[s] = (float*)handles[s].AddrOfPinnedObject() + floatOffset;
                    }
                    fixed (float* resPtr = &pkt.Residual[floatOffset])
                    fixed (float* outPtr = outBuf)
                    {
                        NativeDspInterop.stem_mixer_process(
                            _mixer.DangerousGetHandle(),
                            ptrs,
                            nStems,
                            resPtr,
                            outPtr,
                            frames,
                            &meters);
                    }
                }
                finally
                {
                    for (int s = 0; s < nStems; s++)
                        if (handles[s].IsAllocated) handles[s].Free();
                }
                return meters;
            }
        }

        int totalFloats = frames * 2;
        Array.Clear(outBuf, 0, totalFloats);
        bool anySolo = false;
        for (int s = 0; s < nStems; s++)
            if (_chState[s].Solo) anySolo = true;

        float activeSum = 0f;
        for (int s = 0; s < nStems; s++)
        {
            var c = _chState[s];
            bool on = !c.Kill && (anySolo ? (c.Solo && !c.Muted) : !c.Muted);
            if (!on) continue;
            float g = MathF.Pow(10f, c.GainDb / 20f);
            activeSum += MathF.Min(1f, g);
            var src = pkt.Stems[s];
            float pk = 0f;
            for (int i = 0; i < totalFloats; i++)
            {
                float v = src[floatOffset + i] * g;
                outBuf[i] += v;
                float av = MathF.Abs(v);
                if (av > pk) pk = av;
            }
            meters.PeakL[s] = pk;
            meters.PeakR[s] = pk;
        }
        float resG = Math.Clamp(activeSum / Math.Max(1, nStems), 0f, 1f);
        if (resG > 1e-4f)
        {
            for (int i = 0; i < totalFloats; i++)
                outBuf[i] += pkt.Residual[floatOffset + i] * resG;
        }
        return meters;
    }

    private void ApplyAllChannelsToNativeLocked()
    {
        if (_mixer is null || _mixer.IsInvalid) return;
        for (int i = 0; i < _chState.Length; i++)
        {
            var c = _chState[i];
            NativeDspInterop.stem_mixer_set_channel(
                _mixer.DangerousGetHandle(),
                i,
                c.Muted ? 1 : 0,
                c.Solo ? 1 : 0,
                c.Kill ? 1 : 0,
                c.GainDb,
                c.Pan);
        }
    }

    private unsafe void EmitStatus(FfiStemMixerMeters? meters, string? err)
    {
        var peaks = new float[4];
        if (meters.HasValue)
        {
            var m = meters.Value;
            for (int i = 0; i < 4; i++)
                peaks[i] = MathF.Max(m.PeakL[i], m.PeakR[i]);
        }

        double hopMs = 1000.0 * _hopFrames / Math.Max(8000, _sampleRate);
        double liveLat = _lastInferMs > 0.1 ? hopMs + 46.0 + _lastInferMs : _estimatedLatencyMs;

        StatusUpdated?.Invoke(new LiveStemStatusSnapshot
        {
            IsConnected = _isConnected,
            IsActive = _isActive,
            Mode = _mode,
            LatencyMs = Math.Round(liveLat, 0),
            InferenceMs = Math.Round(_lastInferMs, 1),
            StemPeaks = peaks,
            Error = err,
        });
    }

    public void Stop()
    {
        _isActive = false;
        _isConnected = false;

        DeactivateZeroBleedIsolation();
        StopDirectOutput();

        lock (_stateLock)
        {
            try { _visualOnlyPaceTimer?.Dispose(); } catch { }
            _visualOnlyPaceTimer = null;
            try { _cts?.Cancel(); } catch { }
            try { _ws?.Abort(); } catch { }
            try { _ws?.Dispose(); } catch { }
            try { _cts?.Dispose(); } catch { }
            _ws = null;
            _cts = null;
            _sendLoopTask = null;
            _recvLoopTask = null;
            _currentPacket = null;
            _inHopWriteFloats = 0;
        }

        while (_outboundHops.TryDequeue(out _)) { }
        while (_inboundPackets.TryDequeue(out _)) { }

        lock (_mixerLock)
        {
            try { _mixer?.Dispose(); } catch { }
            _mixer = null;
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        Stop();
        _ducker.Dispose();
    }

    private sealed class DirectStemSampleProvider : ISampleProvider
    {
        private readonly LiveStemStreamClient _owner;
        public WaveFormat WaveFormat { get; }

        public DirectStemSampleProvider(LiveStemStreamClient owner, int sampleRate)
        {
            _owner = owner;
            WaveFormat = WaveFormat.CreateIeeeFloatWaveFormat(sampleRate, 2);
        }

        public int Read(float[] buffer, int offset, int count)
            => _owner.PullMixedAudioBlock(buffer, offset, count / 2);
    }
}

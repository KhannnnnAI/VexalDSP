using System;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using VexalDSP.Studio.Interop;
using VexalDSP.Studio.Models;
using NAudio.CoreAudioApi;
using NAudio.Dsp;
using NAudio.Wave;
using NAudio.Wave.SampleProviders;

namespace VexalDSP.Studio.Services;

public enum AudioSlot
{
    OriginalA,
    Vexal48kB,
    MasterC,
}

public enum MonitorFilterMode
{
    Full,
    HighPass10k,
    HighPass16k,
    OctaveDown16k,
}

/// <summary>
/// Native NAudio Studio Playback, DJ Audio Output Router (WASAPI Shared / Exclusive / ASIO + Dual-Out Booth/Cue),
/// Zero-Latency Loudness-Matched A/B/C Switcher, Real-Time Club &amp; Stage Acoustic Simulator, and 60 FPS Analyzer.
/// </summary>
public sealed class StudioAudioPlayer : IDisposable
{
    private readonly object _lock = new();
    private IWavePlayer? _output;
    private MMDevice? _masterMmDevice;
    private StudioMonitorSampleProvider? _dspProvider;
    private int _outputLatencyMs = 25;

    // Optional Secondary / Booth / Headphones Dual-Output (Rekordbox "PC Master / Cue Out" style)
    private IWavePlayer? _secondaryOutput;
    private MMDevice? _secondaryMmDevice;
    private BufferedWaveProvider? _secondaryBuffer;
    private SecondaryMonitorSampleProvider? _secondaryProvider;

    // Active DJ Audio Routing Configuration
    private AudioOutputRoutingConfig _routing = new();
    private string _activeDriverLabel = "WASAPI";
    private string _activeMasterDeviceLabel = "Default Audio";
    private string? _lastOutputNotice;

    // Presentation-time synchronized 60 FPS frame queue
    private readonly ConcurrentQueue<(long DueTicks, AudioAnalysisFrame Frame)> _presentQueue = new();
    private readonly Timer _presentTimer;

    private string? _pathA;
    private string? _pathB;
    private string? _pathC;
    private AudioSlot _activeSlot = AudioSlot.OriginalA;
    private MonitorFilterMode _filterMode = MonitorFilterMode.Full;
    private float _volume = 1.00f;
    private int _fftSize = 65536;
    private float _tiltDbPerOct = 0.0f;
    private float _floorDb = -96.0f;
    private int _octaveSmoothMode = 0;
    private float _temporalSmooth = 0.25f;

    // Loudness-Matched A/B/C state
    private bool _isLoudnessMatchEnabled;
    private float _compDbA;
    private float _compDbB;
    private float _compDbC;

    // Drop A-B Loop state
    private bool _isLoopEnabled;
    private double _loopStartSec;
    private double _loopEndSec = 16.0;

    // Blind A/B Mask state
    private bool _isBlindMaskActive;
    private string _blindActiveLabel = "SOURCE X";

    // Real-time Mastering Preview state (synchronized with offline Rust DSP chain)
    private FfiLiveMasteringParams _livePreviewParams = new()
    {
        Enabled = 0,
        HighLpfHz = 19800.0,
        DeharshDb = -1.6,
        MidHpfHz = 22.0,
        SideHpfHz = 130.0,
        DriveDb = 0.0,
        CeilingDb = -1.0,
        SoftClip = 1,
        Pad = 0,
        AirShelfDb = -1.2,
        ExciterMix = 0.12,
        ClipSplitDb = 2.6,
        ReleaseMs = 32.0,
    };

    // Real-time Club & Stage Acoustic Simulator state
    private FfiClubStageParams _clubStageParams = new()
    {
        SimEnabled = 0,
        DiagnosticMode = 0,
        WetRatio = 0.25f,
        MakeupGainDb = 0.0f,
        Crossfeed = 0.0f,
        PaLimiterEnabled = 0,
        PaDriveDb = 0.0f,
        PaCeilingDb = -0.5f,
        AirLpfHz = 22000.0,
        AirShelfDb = 0.0,
        ToneTrimDb = 0.0,
        HeadroomDb = 0.0f,
        SafetyLimiterEnabled = 1,
        SafetyCeilingDb = -0.5f,
    };
    private ClubStagePresetDto? _activeClubPreset;
    private ClubStagePresetService? _clubPresetService;
    private volatile float _lastPaGainReductionDb;

    private bool _disposed;

    public event Action<AudioAnalysisFrame>? AnalysisUpdated;
    public event Action? PlaybackStateChanged;

    public AudioSlot ActiveSlot => _activeSlot;
    public MonitorFilterMode FilterMode => _filterMode;
    public string? ActiveTrackPath => GetPathForSlot(_activeSlot);
    public string? TrackAPath => _pathA;
    public string? TrackBPath => _pathB;
    public string? TrackCPath => _pathC;
    public bool HasTrackA => !string.IsNullOrWhiteSpace(_pathA) && File.Exists(_pathA);
    public bool HasTrackB => !string.IsNullOrWhiteSpace(_pathB) && File.Exists(_pathB);
    public bool HasTrackC => !string.IsNullOrWhiteSpace(_pathC) && File.Exists(_pathC);

    public bool IsLoudnessMatchEnabled => _isLoudnessMatchEnabled;
    public bool IsLoopEnabled => _isLoopEnabled;
    public double LoopStartSec => _loopStartSec;
    public double LoopEndSec => _loopEndSec;
    public float LastPaGainReductionDb => _lastPaGainReductionDb;
    public AudioOutputRoutingConfig Routing => _routing.Clone();
    public string? LastOutputNotice => _lastOutputNotice;

    public string ActiveOutputSummary
    {
        get
        {
            string dev = AudioDeviceEnumeratorService.ShortenDeviceName(_activeMasterDeviceLabel, 22);
            string dual = _routing.SecondaryEnabled && !string.IsNullOrWhiteSpace(_routing.SecondaryDeviceId) ? " +2ND" : string.Empty;
            return $"{dev} • {_activeDriverLabel} {_routing.LatencyMs}ms{dual}";
        }
    }

    public bool IsBlindMaskActive
    {
        get => _isBlindMaskActive;
        set
        {
            _isBlindMaskActive = value;
            PlaybackStateChanged?.Invoke();
        }
    }

    public string BlindActiveLabel
    {
        get => _blindActiveLabel;
        set
        {
            _blindActiveLabel = value ?? "SOURCE X";
            if (_isBlindMaskActive)
                PlaybackStateChanged?.Invoke();
        }
    }

    public StudioAudioPlayer()
    {
        _presentTimer = new Timer(DrainPresentationQueue, null, 8, 8);
    }

    public bool IsPlaying
    {
        get { lock (_lock) return _output?.PlaybackState == PlaybackState.Playing; }
    }

    public TimeSpan CurrentTime
    {
        get { lock (_lock) return _dspProvider?.CurrentTime ?? TimeSpan.Zero; }
    }

    public TimeSpan TotalTime
    {
        get { lock (_lock) return _dspProvider?.TotalTime ?? TimeSpan.Zero; }
    }

    public int CurrentSampleRate
    {
        get { lock (_lock) return _dspProvider?.WaveFormat.SampleRate ?? 48000; }
    }

    public double ProgressRatio
    {
        get
        {
            lock (_lock)
            {
                var tot = _dspProvider?.TotalTime ?? TimeSpan.Zero;
                var cur = _dspProvider?.CurrentTime ?? TimeSpan.Zero;
                if (tot.TotalSeconds <= 0.01) return 0.0;
                return Math.Clamp(cur.TotalSeconds / tot.TotalSeconds, 0.0, 1.0);
            }
        }
    }

    public float Volume
    {
        get => _volume;
        set
        {
            _volume = Math.Clamp(value, 0f, 1.25f);
            lock (_lock)
                if (_dspProvider is not null) _dspProvider.Gain = _volume;
        }
    }

    /// <summary>
    /// Apply DJ Audio Output Routing (Master Device, WASAPI Shared/Exclusive/ASIO, Latency, Channel Offset,
    /// Master Mono, and Optional Secondary Booth/Headphone Dual-Output). Hot-swaps seamlessly mid-playback!
    /// </summary>
    public void ApplyAudioRouting(AudioOutputRoutingConfig config, bool forceReinit = false)
    {
        var next = config.Clone();
        next.LatencyMs = Math.Clamp(next.LatencyMs, 10, 150);
        next.SecondaryVolume = Math.Clamp(next.SecondaryVolume, 0f, 1.25f);

        bool needsReinit;
        TimeSpan resumePos = TimeSpan.Zero;
        bool wasPlaying = false;

        lock (_lock)
        {
            needsReinit =
                forceReinit
                || _routing.DriverMode != next.DriverMode
                || !string.Equals(_routing.MasterDeviceId, next.MasterDeviceId, StringComparison.OrdinalIgnoreCase)
                || !string.Equals(_routing.AsioDriverName, next.AsioDriverName, StringComparison.OrdinalIgnoreCase)
                || _routing.AsioChannelOffset != next.AsioChannelOffset
                || _routing.LatencyMs != next.LatencyMs
                || _routing.SecondaryEnabled != next.SecondaryEnabled
                || !string.Equals(_routing.SecondaryDeviceId, next.SecondaryDeviceId, StringComparison.OrdinalIgnoreCase);

            _routing = next;
            _activeMasterDeviceLabel = next.DriverMode == AudioDriverMode.Asio && !string.IsNullOrWhiteSpace(next.AsioDriverName)
                ? next.AsioDriverName
                : (!string.IsNullOrWhiteSpace(next.MasterDeviceName) ? next.MasterDeviceName : "Default Audio");
            _activeDriverLabel = next.DriverMode switch
            {
                AudioDriverMode.WasapiExclusive => "WASAPI EX",
                AudioDriverMode.Asio => $"ASIO {next.AsioChannelOffset + 1}-{next.AsioChannelOffset + 2}",
                _ => "WASAPI",
            };

            // Live parameter updates (zero playback glitch!)
            if (_dspProvider is not null)
            {
                _dspProvider.MasterMono = next.MasterMono;
                _dspProvider.SecondaryBypassClubSim = next.SecondaryBypassClubSim;
            }
            if (_secondaryProvider is not null)
            {
                _secondaryProvider.Gain = next.SecondaryVolume;
                _secondaryProvider.IsMono = next.SecondaryMono;
            }

            if (needsReinit && _dspProvider is not null)
            {
                resumePos = _dspProvider.CurrentTime;
                wasPlaying = _output?.PlaybackState == PlaybackState.Playing;
            }
        }

        if (needsReinit && GetPathForSlot(_activeSlot) is { Length: > 0 })
        {
            LoadSlotInternal(_activeSlot, resumePos, resumePlayback: wasPlaying);
        }

        PlaybackStateChanged?.Invoke();
    }

    /// <summary>
    /// Play a clean 0.8s L -> R stereo channel test ping (-14 dBFS, 440 Hz Left -> 587 Hz Right)
    /// directly through the selected Master or Secondary DJ output device.
    /// </summary>
    public async Task<string> PlayOutputTestToneAsync(bool testSecondary = false, CancellationToken ct = default)
    {
        AudioOutputRoutingConfig cfg;
        lock (_lock) cfg = _routing.Clone();

        return await Task.Run(() =>
        {
            IWavePlayer? player = null;
            MMDevice? mm = null;
            try
            {
                var tone = new StereoTestToneSampleProvider(48000);

                if (testSecondary)
                {
                    if (!cfg.SecondaryEnabled)
                        return "Hãy bật cổng phụ (BOOTH / CUE OUT) trước khi test.";
                    mm = AudioDeviceEnumeratorService.ResolveWasapiDevice(cfg.SecondaryDeviceId);
                    if (mm is null)
                        return "Không tìm thấy thiết bị cổng phụ để phát Test Tone.";
                    var wasapi = new WasapiOut(mm, AudioClientShareMode.Shared, true, Math.Max(25, cfg.LatencyMs));
                    wasapi.Init(tone);
                    player = wasapi;
                }
                else if (cfg.DriverMode == AudioDriverMode.Asio && !string.IsNullOrWhiteSpace(cfg.AsioDriverName))
                {
                    var asio = new AsioOut(cfg.AsioDriverName) { ChannelOffset = Math.Max(0, cfg.AsioChannelOffset) };
                    asio.Init(tone);
                    player = asio;
                }
                else
                {
                    mm = AudioDeviceEnumeratorService.ResolveWasapiDevice(cfg.MasterDeviceId);
                    var shareMode = cfg.DriverMode == AudioDriverMode.WasapiExclusive
                        ? AudioClientShareMode.Exclusive
                        : AudioClientShareMode.Shared;
                    try
                    {
                        var wasapi = mm is not null
                            ? new WasapiOut(mm, shareMode, true, cfg.LatencyMs)
                            : new WasapiOut(shareMode, true, cfg.LatencyMs);
                        wasapi.Init(tone);
                        player = wasapi;
                    }
                    catch
                    {
                        var fallback = mm is not null
                            ? new WasapiOut(mm, AudioClientShareMode.Shared, true, Math.Max(25, cfg.LatencyMs))
                            : new WasapiOut(AudioClientShareMode.Shared, true, Math.Max(25, cfg.LatencyMs));
                        fallback.Init(tone);
                        player = fallback;
                    }
                }

                player.Play();
                int waited = 0;
                while (player.PlaybackState == PlaybackState.Playing && waited < 1100 && !ct.IsCancellationRequested)
                {
                    Thread.Sleep(25);
                    waited += 25;
                }
                player.Stop();
                string targetLabel = testSecondary
                    ? (string.IsNullOrWhiteSpace(cfg.SecondaryDeviceName) ? "Booth / Headphones" : cfg.SecondaryDeviceName)
                    : _activeMasterDeviceLabel;
                return $"Đã phát Test Tone L → R thành công qua [{AudioDeviceEnumeratorService.ShortenDeviceName(targetLabel, 32)}].";
            }
            catch (Exception ex)
            {
                return $"Không thể phát Test Tone: {ex.Message}";
            }
            finally
            {
                try { player?.Stop(); } catch { }
                try { player?.Dispose(); } catch { }
                try { mm?.Dispose(); } catch { }
            }
        }, ct);
    }

    public void ConfigureAnalyzer(int fftSize, float tiltDbPerOct, float floorDb, int octaveSmoothMode = 2, float temporalSmooth = 0.55f)
    {
        _fftSize = fftSize;
        _tiltDbPerOct = tiltDbPerOct;
        _floorDb = floorDb;
        _octaveSmoothMode = octaveSmoothMode;
        _temporalSmooth = temporalSmooth;
        lock (_lock)
            _dspProvider?.ConfigureAnalyzer(fftSize, tiltDbPerOct, floorDb, octaveSmoothMode, temporalSmooth);
    }

    public void ConfigureLivePreview(FfiLiveMasteringParams parameters)
    {
        _livePreviewParams = parameters;
        lock (_lock)
            _dspProvider?.ConfigureLivePreview(parameters);
    }

    public bool IsLivePreviewEnabled => _livePreviewParams.Enabled != 0;

    public void ConfigureClubStageSim(FfiClubStageParams parameters)
    {
        _clubStageParams = parameters;
        if (parameters.SimEnabled == 0 || parameters.PaLimiterEnabled == 0)
            _lastPaGainReductionDb = 0f;
        lock (_lock)
            _dspProvider?.ConfigureClubStageSim(parameters);
    }

    public void LoadClubStagePresetIr(ClubStagePresetDto? preset, ClubStagePresetService presetService)
    {
        _activeClubPreset = preset;
        _clubPresetService = presetService;

        lock (_lock)
        {
            if (_dspProvider is null)
                return;

            if (preset is null)
            {
                _dspProvider.LoadClubStageIr(Array.Empty<float>(), Array.Empty<float>());
                return;
            }

            int streamSr = _dspProvider.WaveFormat.SampleRate;
            var (irL, irR) = presetService.LoadStereoIr(preset, streamSr);
            _dspProvider.LoadClubStageIr(irL, irR);
        }
    }

    public void SetLoudnessMatching(bool enabled, float gainDbA, float gainDbB, float gainDbC)
    {
        lock (_lock)
        {
            _isLoudnessMatchEnabled = enabled;
            _compDbA = Math.Clamp(gainDbA, -36f, 12f);
            _compDbB = Math.Clamp(gainDbB, -36f, 12f);
            _compDbC = Math.Clamp(gainDbC, -36f, 12f);

            if (_dspProvider is not null)
                _dspProvider.SetTargetSlotCompensationLinear(GetSlotCompensationLinear(_activeSlot));
        }
        PlaybackStateChanged?.Invoke();
    }

    public float GetSlotCompensationDb(AudioSlot slot) => slot switch
    {
        AudioSlot.OriginalA => _compDbA,
        AudioSlot.Vexal48kB => _compDbB,
        AudioSlot.MasterC => _compDbC,
        _ => 0f,
    };

    private float GetSlotCompensationLinear(AudioSlot slot)
    {
        if (!_isLoudnessMatchEnabled) return 1.0f;
        float db = GetSlotCompensationDb(slot);
        return MathF.Pow(10.0f, db / 20.0f);
    }

    public void SetLoopRegion(bool enabled, double startSec, double endSec, bool jumpToStart = false)
    {
        lock (_lock)
        {
            _loopStartSec = Math.Max(0.0, startSec);
            _loopEndSec = Math.Max(_loopStartSec + 1.0, endSec);
            _isLoopEnabled = enabled;
            _dspProvider?.ConfigureLoop(_isLoopEnabled, _loopStartSec, _loopEndSec);

            if (jumpToStart && _dspProvider is not null && _dspProvider.TotalTime.TotalSeconds > _loopStartSec)
            {
                _dspProvider.SeekTo(TimeSpan.FromSeconds(_loopStartSec));
                _secondaryBuffer?.ClearBuffer();
                FlushPresentationQueue();
            }
        }
        PlaybackStateChanged?.Invoke();
    }

    public void ResetClip()
    {
        lock (_lock)
            _dspProvider?.ResetClipLatch();
    }

    public void ResetPeakHold()
    {
        lock (_lock)
            _dspProvider?.ResetPeakHold();
    }

    public void SetTracks(string? trackA = null, string? trackB = null, string? trackC = null, AudioSlot? autoSelect = null)
    {
        bool shouldReload = false;
        lock (_lock)
        {
            if (trackA is not null) _pathA = trackA;
            if (trackB is not null) _pathB = trackB;
            if (trackC is not null) _pathC = trackC;

            if (autoSelect.HasValue && GetPathForSlot(autoSelect.Value) is not null)
            {
                _activeSlot = autoSelect.Value;
                shouldReload = true;
            }
            else if (_dspProvider is null && GetPathForSlot(_activeSlot) is not null)
            {
                shouldReload = true;
            }
        }

        if (shouldReload)
            LoadSlotInternal(_activeSlot, TimeSpan.Zero, resumePlayback: false);
        PlaybackStateChanged?.Invoke();
    }

    public bool SwitchSlot(AudioSlot slot)
    {
        lock (_lock)
        {
            string? targetPath = GetPathForSlot(slot);
            if (string.IsNullOrWhiteSpace(targetPath) || !File.Exists(targetPath))
                return false;

            if (_activeSlot == slot && _dspProvider is not null)
                return true;

            _activeSlot = slot;
            float newCompLin = GetSlotCompensationLinear(slot);

            if (_output is not null && _dspProvider is not null)
            {
                int streamSr = _dspProvider.WaveFormat.SampleRate;
                bool clubOrMatchActive = _isLoudnessMatchEnabled || _clubStageParams.SimEnabled != 0 || _output.PlaybackState == PlaybackState.Playing;

                try
                {
                    var nextReader = new AudioFileReader(targetPath);
                    TimeSpan curPos = _dspProvider.CurrentTime;
                    if (curPos > TimeSpan.Zero && curPos < nextReader.TotalTime)
                        nextReader.CurrentTime = curPos;

                    if (nextReader.WaveFormat.SampleRate == streamSr || clubOrMatchActive)
                    {
                        ISampleProvider nextChain = BuildCompatibleSourceChain(nextReader, streamSr);
                        _dspProvider.HotSwapSource(nextReader, nextChain, newCompLin);
                        PlaybackStateChanged?.Invoke();
                        return true;
                    }

                    nextReader.Dispose();
                }
                catch
                {
                    // Fall back to full reload
                }
            }

            TimeSpan fallbackPos = _dspProvider?.CurrentTime ?? TimeSpan.Zero;
            bool wasPlaying = _output?.PlaybackState == PlaybackState.Playing;
            LoadSlotInternal(slot, fallbackPos, resumePlayback: wasPlaying);
        }

        PlaybackStateChanged?.Invoke();
        return true;
    }

    public void SetFilterMode(MonitorFilterMode mode)
    {
        _filterMode = mode;
        lock (_lock)
            if (_dspProvider is not null) _dspProvider.FilterMode = mode;
        PlaybackStateChanged?.Invoke();
    }

    public void TogglePlayPause()
    {
        bool needInit;
        lock (_lock) needInit = _output is null || _dspProvider is null;

        if (needInit)
        {
            string? path = GetPathForSlot(_activeSlot);
            if (string.IsNullOrWhiteSpace(path) || !File.Exists(path)) return;
            LoadSlotInternal(_activeSlot, TimeSpan.Zero, resumePlayback: true);
            PlaybackStateChanged?.Invoke();
            return;
        }

        lock (_lock)
        {
            if (_output!.PlaybackState == PlaybackState.Playing)
            {
                _output.Pause();
                try { _secondaryOutput?.Pause(); } catch { }
                _secondaryBuffer?.ClearBuffer();
                FlushPresentationQueue();
            }
            else
            {
                if (_dspProvider is not null && _dspProvider.CurrentTime >= _dspProvider.TotalTime - TimeSpan.FromMilliseconds(80))
                    _dspProvider.SeekTo(TimeSpan.Zero);
                _secondaryBuffer?.ClearBuffer();
                _output.Play();
                try { _secondaryOutput?.Play(); } catch { }
            }
        }
        PlaybackStateChanged?.Invoke();
    }

    public void Stop()
    {
        lock (_lock)
        {
            _output?.Stop();
            try { _secondaryOutput?.Stop(); } catch { }
            _secondaryBuffer?.ClearBuffer();
            _dspProvider?.SeekTo(TimeSpan.Zero);
            _dspProvider?.ResetLoudnessWindows();
        }
        FlushPresentationQueue();
        AnalysisUpdated?.Invoke(AudioAnalysisFrame.Empty);
        PlaybackStateChanged?.Invoke();
    }

    public void SeekRatio(double ratio)
    {
        double clamped = Math.Clamp(ratio, 0.0, 0.998);
        lock (_lock)
        {
            if (_dspProvider is null || _dspProvider.TotalTime.TotalSeconds <= 0.01) return;
            _dspProvider.SeekTo(TimeSpan.FromSeconds(_dspProvider.TotalTime.TotalSeconds * clamped));
            _dspProvider.ResetLoudnessWindows();
            _secondaryBuffer?.ClearBuffer();
        }
        FlushPresentationQueue();
    }

    public void SeekSeconds(double seconds)
    {
        lock (_lock)
        {
            if (_dspProvider is null || _dspProvider.TotalTime.TotalSeconds <= 0.01) return;
            double clamped = Math.Clamp(seconds, 0.0, Math.Max(0.0, _dspProvider.TotalTime.TotalSeconds - 0.05));
            _dspProvider.SeekTo(TimeSpan.FromSeconds(clamped));
            _dspProvider.ResetLoudnessWindows();
            _secondaryBuffer?.ClearBuffer();
        }
        FlushPresentationQueue();
    }

    public string GetActiveTrackDisplayName()
    {
        if (_isBlindMaskActive)
            return $"BLIND A/B TEST  |  {_blindActiveLabel} (LOUDNESS MATCHED)";

        string? p = GetPathForSlot(_activeSlot);
        if (string.IsNullOrWhiteSpace(p)) return "NO SOURCE LOADED";
        string tag = _activeSlot switch
        {
            AudioSlot.OriginalA => "A • ORIG",
            AudioSlot.Vexal48kB => "B • SR 48K",
            AudioSlot.MasterC => "C • MASTER",
            _ => "AUDIO",
        };
        string matchTag = _isLoudnessMatchEnabled ? $" [{GetSlotCompensationDb(_activeSlot):+0.0;-0.0;0.0} dB]" : string.Empty;
        return $"{tag}{matchTag}  |  {Path.GetFileName(p)}";
    }

    private string? GetPathForSlot(AudioSlot slot) => slot switch
    {
        AudioSlot.OriginalA => _pathA,
        AudioSlot.Vexal48kB => _pathB,
        AudioSlot.MasterC => _pathC,
        _ => null,
    };

    private static ISampleProvider BuildCompatibleSourceChain(AudioFileReader reader, int targetSampleRate)
    {
        ISampleProvider chain = reader;
        if (chain.WaveFormat.Channels == 1)
            chain = new MonoToStereoSampleProvider(chain);
        if (chain.WaveFormat.SampleRate != targetSampleRate)
            chain = new WdlResamplingSampleProvider(chain, targetSampleRate);
        return chain;
    }

    private void EnqueueSynchronizedFrame(AudioAnalysisFrame frame, double offsetWithinReadMs)
    {
        double delayMs = Math.Max(0.0, _outputLatencyMs + offsetWithinReadMs);
        long due = Stopwatch.GetTimestamp() + (long)(delayMs * Stopwatch.Frequency / 1000.0);
        _presentQueue.Enqueue((due, frame));

        while (_presentQueue.Count > 24)
            _presentQueue.TryDequeue(out _);
    }

    private void DrainPresentationQueue(object? state)
    {
        if (_disposed) return;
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

    private void LoadSlotInternal(AudioSlot slot, TimeSpan seekPosition, bool resumePlayback)
    {
        lock (_lock)
        {
            StopAndReleaseInternal();
            _lastOutputNotice = null;
            string? path = GetPathForSlot(slot);
            if (string.IsNullOrWhiteSpace(path) || !File.Exists(path)) return;

            try
            {
                var reader = new AudioFileReader(path);
                if (seekPosition > TimeSpan.Zero && seekPosition < reader.TotalTime)
                    reader.CurrentTime = seekPosition;

                int nativeSr = reader.WaveFormat.SampleRate;
                int streamSr = (nativeSr < 48000 && (HasTrackB || HasTrackC)) ? 48000 : nativeSr;
                ISampleProvider chain = BuildCompatibleSourceChain(reader, streamSr);

                // Optional Secondary / Booth / Headphones Dual-Output buffer
                BufferedWaveProvider? secBuf = null;
                if (_routing.SecondaryEnabled)
                {
                    secBuf = new BufferedWaveProvider(WaveFormat.CreateIeeeFloatWaveFormat(streamSr, 2))
                    {
                        DiscardOnBufferOverflow = true,
                        ReadFully = true,
                        BufferDuration = TimeSpan.FromMilliseconds(240),
                    };
                }

                var dsp = new StudioMonitorSampleProvider(
                    reader,
                    chain,
                    streamSr,
                    _filterMode,
                    _volume,
                    GetSlotCompensationLinear(slot),
                    _routing.MasterMono,
                    _routing.SecondaryBypassClubSim,
                    secBuf,
                    _fftSize,
                    _tiltDbPerOct,
                    _floorDb,
                    _octaveSmoothMode,
                    _temporalSmooth,
                    _livePreviewParams,
                    _clubStageParams,
                    EnqueueSynchronizedFrame,
                    grDb => _lastPaGainReductionDb = grDb);

                dsp.ConfigureLoop(_isLoopEnabled, _loopStartSec, _loopEndSec);

                if (_activeClubPreset is not null && _clubPresetService is not null)
                {
                    var (irL, irR) = _clubPresetService.LoadStereoIr(_activeClubPreset, streamSr);
                    dsp.LoadClubStageIr(irL, irR);
                }

                // Initialize Primary Master Output according to DJ Audio Routing Config
                (IWavePlayer output, MMDevice? masterMm, int effLatency) = CreatePrimaryOutputInternal(dsp);
                output.PlaybackStopped += (_, _) => PlaybackStateChanged?.Invoke();

                // Initialize Optional Secondary Booth / Headphones Output
                IWavePlayer? secOut = null;
                MMDevice? secMm = null;
                SecondaryMonitorSampleProvider? secProv = null;
                if (secBuf is not null)
                {
                    try
                    {
                        secMm = AudioDeviceEnumeratorService.ResolveWasapiDevice(_routing.SecondaryDeviceId);
                        if (secMm is not null)
                        {
                            secProv = new SecondaryMonitorSampleProvider(secBuf.ToSampleProvider(), _routing.SecondaryVolume, _routing.SecondaryMono);
                            var secWasapi = new WasapiOut(secMm, AudioClientShareMode.Shared, true, Math.Max(25, _routing.LatencyMs));
                            secWasapi.Init(secProv);
                            secOut = secWasapi;
                        }
                    }
                    catch (Exception ex)
                    {
                        _lastOutputNotice = $"Không thể mở cổng phụ Booth/Cue: {ex.Message}";
                        try { secOut?.Dispose(); } catch { }
                        try { secMm?.Dispose(); } catch { }
                        secOut = null;
                        secMm = null;
                        secProv = null;
                        secBuf = null;
                        dsp.ClearSecondaryTap();
                    }
                }

                _dspProvider = dsp;
                _output = output;
                _masterMmDevice = masterMm;
                _outputLatencyMs = effLatency;
                _secondaryBuffer = secBuf;
                _secondaryProvider = secProv;
                _secondaryMmDevice = secMm;
                _secondaryOutput = secOut;

                if (resumePlayback)
                {
                    output.Play();
                    try { secOut?.Play(); } catch { }
                }
            }
            catch (Exception ex)
            {
                _lastOutputNotice = $"Lỗi mở thiết bị phát: {ex.Message}";
                StopAndReleaseInternal();
            }
        }
    }

    private (IWavePlayer Output, MMDevice? Device, int LatencyMs) CreatePrimaryOutputInternal(ISampleProvider dsp)
    {
        int lat = Math.Clamp(_routing.LatencyMs, 10, 150);

        // 1. ASIO Mode (Pioneer DDJ/CDJ, Focusrite, MOTU, FL Studio ASIO, ASIO4ALL...)
        if (_routing.DriverMode == AudioDriverMode.Asio && !string.IsNullOrWhiteSpace(_routing.AsioDriverName))
        {
            try
            {
                var asio = new AsioOut(_routing.AsioDriverName)
                {
                    ChannelOffset = Math.Max(0, _routing.AsioChannelOffset),
                };
                asio.Init(dsp);
                _activeMasterDeviceLabel = _routing.AsioDriverName;
                _activeDriverLabel = $"ASIO {_routing.AsioChannelOffset + 1}-{_routing.AsioChannelOffset + 2}";
                return (asio, null, Math.Max(10, lat));
            }
            catch (Exception ex)
            {
                _lastOutputNotice = $"ASIO [{_routing.AsioDriverName}] bận/không hỗ trợ ({ex.Message}) → chuyển về WASAPI Shared.";
            }
        }

        // 2. WASAPI Exclusive or Shared on chosen Windows Audio Endpoint
        MMDevice? mm = AudioDeviceEnumeratorService.ResolveWasapiDevice(_routing.MasterDeviceId);
        if (mm is not null)
        {
            _activeMasterDeviceLabel = mm.FriendlyName;
            if (_routing.DriverMode == AudioDriverMode.WasapiExclusive)
            {
                try
                {
                    var excl = new WasapiOut(mm, AudioClientShareMode.Exclusive, useEventSync: true, latency: lat);
                    excl.Init(dsp);
                    _activeDriverLabel = "WASAPI EX";
                    return (excl, mm, lat);
                }
                catch (Exception ex)
                {
                    _lastOutputNotice = $"WASAPI Exclusive không khả dụng ({ex.Message}) → tự chuyển về WASAPI Shared.";
                }
            }

            try
            {
                var shared = new WasapiOut(mm, AudioClientShareMode.Shared, useEventSync: true, latency: lat);
                shared.Init(dsp);
                _activeDriverLabel = "WASAPI";
                return (shared, mm, lat);
            }
            catch
            {
                mm.Dispose();
            }
        }

        // 3. Universal Fallback: Default Shared WASAPI -> WaveOutEvent
        try
        {
            var wasapi = new WasapiOut(AudioClientShareMode.Shared, useEventSync: true, latency: Math.Max(25, lat));
            wasapi.Init(dsp);
            _activeDriverLabel = "WASAPI";
            _activeMasterDeviceLabel = "System Default";
            return (wasapi, null, Math.Max(25, lat));
        }
        catch
        {
            var waveOut = new WaveOutEvent { DesiredLatency = Math.Max(48, lat), NumberOfBuffers = 3 };
            waveOut.Init(dsp);
            _activeDriverLabel = "WAVEOUT";
            _activeMasterDeviceLabel = "Windows WaveOut";
            return (waveOut, null, Math.Max(48, lat));
        }
    }

    private void StopAndReleaseInternal()
    {
        FlushPresentationQueue();
        try { _secondaryOutput?.Stop(); } catch { }
        try { _secondaryOutput?.Dispose(); } catch { }
        try { _secondaryMmDevice?.Dispose(); } catch { }
        try { _output?.Stop(); } catch { }
        try { _output?.Dispose(); } catch { }
        try { _masterMmDevice?.Dispose(); } catch { }
        try { _dspProvider?.Dispose(); } catch { }
        _secondaryOutput = null;
        _secondaryMmDevice = null;
        _secondaryBuffer = null;
        _secondaryProvider = null;
        _output = null;
        _masterMmDevice = null;
        _dspProvider = null;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _presentTimer.Dispose();
        lock (_lock) StopAndReleaseInternal();
    }

    private sealed class SecondaryMonitorSampleProvider : ISampleProvider
    {
        private readonly ISampleProvider _source;
        public volatile float Gain;
        public volatile bool IsMono;
        public WaveFormat WaveFormat => _source.WaveFormat;

        public SecondaryMonitorSampleProvider(ISampleProvider source, float gain, bool isMono)
        {
            _source = source;
            Gain = gain;
            IsMono = isMono;
        }

        public int Read(float[] buffer, int offset, int count)
        {
            int n = _source.Read(buffer, offset, count);
            float g = Gain;
            bool mono = IsMono;
            for (int i = 0; i < n; i += 2)
            {
                float l = buffer[offset + i] * g;
                float r = (i + 1 < n ? buffer[offset + i + 1] : l) * g;
                if (mono)
                {
                    float m = 0.5f * (l + r);
                    l = m;
                    r = m;
                }
                buffer[offset + i] = Math.Clamp(l, -1.5f, 1.5f);
                if (i + 1 < n) buffer[offset + i + 1] = Math.Clamp(r, -1.5f, 1.5f);
            }
            return n;
        }
    }

    private sealed class StereoTestToneSampleProvider : ISampleProvider
    {
        private readonly int _sr;
        private readonly int _totalFrames;
        private readonly int _leftFrames;
        private readonly int _gapFrames;
        private int _frame;

        public WaveFormat WaveFormat { get; }

        public StereoTestToneSampleProvider(int sampleRate)
        {
            _sr = sampleRate;
            WaveFormat = WaveFormat.CreateIeeeFloatWaveFormat(sampleRate, 2);
            _leftFrames = (int)(0.34 * sampleRate);
            _gapFrames = (int)(0.06 * sampleRate);
            _totalFrames = _leftFrames + _gapFrames + _leftFrames;
        }

        public int Read(float[] buffer, int offset, int count)
        {
            int reqFrames = count / 2;
            int outSamples = 0;
            const float amp = 0.20f; // -14 dBFS clean verification chirp
            int fade = Math.Max(32, (int)(0.015 * _sr));

            for (int i = 0; i < reqFrames && _frame < _totalFrames; i++, _frame++)
            {
                float l = 0f, r = 0f;
                if (_frame < _leftFrames)
                {
                    float env = CalcEnv(_frame, _leftFrames, fade);
                    l = amp * env * MathF.Sin(2f * MathF.PI * 440f * _frame / _sr);
                }
                else if (_frame >= _leftFrames + _gapFrames)
                {
                    int rf = _frame - (_leftFrames + _gapFrames);
                    float env = CalcEnv(rf, _leftFrames, fade);
                    r = amp * env * MathF.Sin(2f * MathF.PI * 587.33f * rf / _sr);
                }
                buffer[offset + outSamples++] = l;
                buffer[offset + outSamples++] = r;
            }
            return outSamples;
        }

        private static float CalcEnv(int pos, int len, int fade)
        {
            if (pos < fade) return 0.5f * (1f - MathF.Cos(MathF.PI * pos / fade));
            int rem = len - 1 - pos;
            if (rem < fade) return 0.5f * (1f - MathF.Cos(MathF.PI * rem / fade));
            return 1f;
        }
    }

    private sealed class StudioMonitorSampleProvider : ISampleProvider, IDisposable
    {
        private readonly object _sourceSwapLock = new();
        private AudioFileReader _activeReader;
        private ISampleProvider _activeSource;
        private AudioFileReader? _fadingReader;
        private ISampleProvider? _fadingSource;
        private float[] _xfadeScratch = new float[4096];

        // Optional Dual-Out Secondary Tap
        private BufferedWaveProvider? _secondaryTap;
        private float[] _secondaryPreScratch = Array.Empty<float>();
        private byte[] _secondaryByteScratch = Array.Empty<byte>();
        public volatile bool MasterMono;
        public volatile bool SecondaryBypassClubSim;

        // 15 ms Zero-Latency Slot Crossfade + Per-Slot Loudness Compensation
        private readonly int _xfadeFramesTotal;
        private int _xfadeFramePos;
        private float _fadingSlotCompLin = 1.0f;
        private float _curSlotCompLin;
        private float _targetSlotCompLin;
        private readonly float _gainSmoothCoeff;

        // A-B Drop Region Loop
        private volatile bool _loopEnabled;
        private double _loopStartSec;
        private double _loopEndSec = 16.0;

        private readonly Action<AudioAnalysisFrame, double> _onFrame;
        private readonly Action<float> _onPaGrDb;
        private readonly AudioDspAnalyzerCore _core;
        private readonly NativeLivePreviewHandle? _livePreview;
        private readonly NativeClubStageSimHandle? _clubSim;
        private readonly object _previewLock = new();
        private readonly object _clubLock = new();
        private volatile bool _livePreviewEnabled;
        private FfiClubStageParams _clubParamsManaged;
        private readonly int _sampleRate;

        // Lock-free cached playback time ticks so 40ms UI timer NEVER contends on _sourceSwapLock!
        private long _cachedCurrentTimeTicks;
        private long _cachedTotalTimeTicks;

        // Lock-free SPSC Ring Buffer decoupling WASAPI audio callback from 60 FPS FFT/STFT Analyzer Thread!
        // Power-of-two capacity: 16384 stereo frames (~341 ms @ 48 kHz), 0 GC allocation on audio callback.
        private const int TapRingCap = 16384;
        private const int TapRingMask = TapRingCap - 1;
        private readonly float[] _tapRawL = new float[TapRingCap];
        private readonly float[] _tapRawR = new float[TapRingCap];
        private readonly float[] _tapScopeL = new float[TapRingCap];
        private readonly float[] _tapScopeR = new float[TapRingCap];
        private long _tapWritePos;
        private long _tapReadPos;
        private readonly AutoResetEvent _analyzerSignal = new(false);
        private volatile bool _analyzerStop;
        private readonly Thread _analyzerThread;
        private readonly object _analyzerCoreLock = new();

        private readonly BiQuadFilter _hp10L1, _hp10L2, _hp10R1, _hp10R2;
        private readonly BiQuadFilter _hp16L1, _hp16L2, _hp16R1, _hp16R2;
        private readonly BiQuadFilter _lpShiftL1, _lpShiftL2, _lpShiftR1, _lpShiftR2;
        private readonly BiQuadFilter _subFallbackL, _subFallbackR;
        private double _oscPhase;
        private readonly double _oscStep;

        public volatile MonitorFilterMode FilterMode;
        public volatile float Gain;
        public WaveFormat WaveFormat { get; }

        public TimeSpan CurrentTime => TimeSpan.FromTicks(Volatile.Read(ref _cachedCurrentTimeTicks));

        public TimeSpan TotalTime => TimeSpan.FromTicks(Volatile.Read(ref _cachedTotalTimeTicks));

        public StudioMonitorSampleProvider(
            AudioFileReader initialReader,
            ISampleProvider initialSource,
            int sampleRate,
            MonitorFilterMode mode,
            float gain,
            float initialSlotCompLin,
            bool masterMono,
            bool secondaryBypassClubSim,
            BufferedWaveProvider? secondaryTap,
            int fftSize,
            float tiltDbPerOct,
            float floorDb,
            int octaveSmoothMode,
            float temporalSmooth,
            FfiLiveMasteringParams livePreviewParams,
            FfiClubStageParams clubStageParams,
            Action<AudioAnalysisFrame, double> onFrame,
            Action<float> onPaGrDb)
        {
            _activeReader = initialReader;
            _activeSource = initialSource;
            _sampleRate = sampleRate;
            Volatile.Write(ref _cachedCurrentTimeTicks, initialReader.CurrentTime.Ticks);
            Volatile.Write(ref _cachedTotalTimeTicks, initialReader.TotalTime.Ticks);
            WaveFormat = WaveFormat.CreateIeeeFloatWaveFormat(sampleRate, 2);

            FilterMode = mode;
            Gain = gain;
            MasterMono = masterMono;
            SecondaryBypassClubSim = secondaryBypassClubSim;
            _secondaryTap = secondaryTap;
            _curSlotCompLin = initialSlotCompLin;
            _targetSlotCompLin = initialSlotCompLin;
            _xfadeFramesTotal = Math.Max(64, (int)Math.Round(0.015 * sampleRate));
            _xfadeFramePos = _xfadeFramesTotal;
            _gainSmoothCoeff = (float)(1.0 - Math.Exp(-1.0 / (0.005 * sampleRate)));

            _onFrame = onFrame;
            _onPaGrDb = onPaGrDb;

            _core = new AudioDspAnalyzerCore(_sampleRate);
            _core.Configure(fftSize, tiltDbPerOct, floorDb, octaveSmoothMode, temporalSmooth);

            if (NativeDspInterop.IsAvailable)
            {
                var h = new NativeLivePreviewHandle(_sampleRate);
                if (!h.IsInvalid)
                {
                    _livePreview = h;
                    ConfigureLivePreview(livePreviewParams);
                }
                else
                {
                    h.Dispose();
                }

                var cs = new NativeClubStageSimHandle(_sampleRate);
                if (!cs.IsInvalid)
                {
                    _clubSim = cs;
                    ConfigureClubStageSim(clubStageParams);
                }
                else
                {
                    cs.Dispose();
                }
            }
            else
            {
                _clubParamsManaged = clubStageParams;
            }

            const float q1 = 0.5411961f;
            const float q2 = 1.3065630f;

            _hp10L1 = BiQuadFilter.HighPassFilter(_sampleRate, 10000f, q1);
            _hp10L2 = BiQuadFilter.HighPassFilter(_sampleRate, 10000f, q2);
            _hp10R1 = BiQuadFilter.HighPassFilter(_sampleRate, 10000f, q1);
            _hp10R2 = BiQuadFilter.HighPassFilter(_sampleRate, 10000f, q2);

            _hp16L1 = BiQuadFilter.HighPassFilter(_sampleRate, 16000f, q1);
            _hp16L2 = BiQuadFilter.HighPassFilter(_sampleRate, 16000f, q2);
            _hp16R1 = BiQuadFilter.HighPassFilter(_sampleRate, 16000f, q1);
            _hp16R2 = BiQuadFilter.HighPassFilter(_sampleRate, 16000f, q2);

            _lpShiftL1 = BiQuadFilter.LowPassFilter(_sampleRate, 10500f, q1);
            _lpShiftL2 = BiQuadFilter.LowPassFilter(_sampleRate, 10500f, q2);
            _lpShiftR1 = BiQuadFilter.LowPassFilter(_sampleRate, 10500f, q1);
            _lpShiftR2 = BiQuadFilter.LowPassFilter(_sampleRate, 10500f, q2);

            _subFallbackL = BiQuadFilter.LowPassFilter(_sampleRate, 150f, 0.7071f);
            _subFallbackR = BiQuadFilter.LowPassFilter(_sampleRate, 150f, 0.7071f);

            _oscStep = 2.0 * Math.PI * 12000.0 / _sampleRate;

            _analyzerThread = new Thread(AnalyzerWorkerLoop)
            {
                Name = "VexalAudioAnalyzer",
                IsBackground = true,
                Priority = ThreadPriority.BelowNormal,
            };
            _analyzerThread.Start();
        }

        private void AnalyzerWorkerLoop()
        {
            double msPerPair = 1000.0 / Math.Max(8000, _sampleRate);
            while (!_analyzerStop)
            {
                long w = Volatile.Read(ref _tapWritePos);
                long r = _tapReadPos;
                long avail = w - r;
                if (avail <= 0)
                {
                    _analyzerSignal.WaitOne(20);
                    continue;
                }
                // If analyzer falls far behind (e.g. debugger pause), jump forward cleanly
                if (avail > TapRingCap - 64)
                {
                    r = w - (TapRingCap / 2);
                    avail = w - r;
                }

                int batch = (int)Math.Min(avail, 4096);
                lock (_analyzerCoreLock)
                {
                    for (int k = 0; k < batch; k++)
                    {
                        int idx = (int)((r + k) & TapRingMask);
                        var frame = _core.PushSample(_tapRawL[idx], _tapRawR[idx], _tapScopeL[idx], _tapScopeR[idx]);
                        if (frame is not null)
                            _onFrame(frame, k * msPerPair);
                    }
                }
                Volatile.Write(ref _tapReadPos, r + batch);
            }
        }

        public void ClearSecondaryTap() => _secondaryTap = null;

        public void HotSwapSource(AudioFileReader newReader, ISampleProvider newSource, float newSlotCompLin)
        {
            AudioFileReader? staleReaderToDispose = null;
            lock (_sourceSwapLock)
            {
                staleReaderToDispose = _fadingReader;
                _fadingReader = _activeReader;
                _fadingSource = _activeSource;
                _fadingSlotCompLin = _curSlotCompLin;

                _activeReader = newReader;
                _activeSource = newSource;
                Volatile.Write(ref _cachedCurrentTimeTicks, newReader.CurrentTime.Ticks);
                Volatile.Write(ref _cachedTotalTimeTicks, newReader.TotalTime.Ticks);
                _curSlotCompLin = newSlotCompLin;
                _targetSlotCompLin = newSlotCompLin;
                _xfadeFramePos = 0;
            }
            try { staleReaderToDispose?.Dispose(); } catch { }
        }

        public void SetTargetSlotCompensationLinear(float targetLin)
        {
            lock (_sourceSwapLock)
                _targetSlotCompLin = Math.Clamp(targetLin, 0.01f, 4.0f);
        }

        public void ConfigureLoop(bool enabled, double startSec, double endSec)
        {
            _loopStartSec = startSec;
            _loopEndSec = endSec;
            _loopEnabled = enabled;
        }

        public void SeekTo(TimeSpan pos)
        {
            AudioFileReader? stale = null;
            lock (_sourceSwapLock)
            {
                if (pos >= TimeSpan.Zero && pos < _activeReader.TotalTime)
                    _activeReader.CurrentTime = pos;
                Volatile.Write(ref _cachedCurrentTimeTicks, _activeReader.CurrentTime.Ticks);
                stale = _fadingReader;
                _fadingReader = null;
                _fadingSource = null;
                _xfadeFramePos = _xfadeFramesTotal;
            }
            try { stale?.Dispose(); } catch { }
        }

        public void ConfigureAnalyzer(int fftSize, float tilt, float floor, int octaveSmoothMode, float temporalSmooth)
            => _core.Configure(fftSize, tilt, floor, octaveSmoothMode, temporalSmooth);

        public void ConfigureLivePreview(FfiLiveMasteringParams p)
        {
            _livePreviewEnabled = p.Enabled != 0;
            lock (_previewLock)
            {
                if (_livePreview is not null && !_livePreview.IsInvalid)
                    NativeDspInterop.live_preview_set_params(_livePreview.DangerousGetHandle(), p);
            }
        }

        public void ConfigureClubStageSim(FfiClubStageParams p)
        {
            _clubParamsManaged = p;
            lock (_clubLock)
            {
                if (_clubSim is not null && !_clubSim.IsInvalid)
                    NativeDspInterop.club_sim_set_params(_clubSim.DangerousGetHandle(), p);
            }
        }

        public unsafe void LoadClubStageIr(float[] irLeft, float[] irRight)
        {
            lock (_clubLock)
            {
                if (_clubSim is null || _clubSim.IsInvalid)
                    return;

                int frames = Math.Min(irLeft.Length, irRight.Length);
                if (frames <= 0)
                {
                    NativeDspInterop.club_sim_load_ir(_clubSim.DangerousGetHandle(), null, null, 0);
                    return;
                }

                fixed (float* pL = irLeft)
                fixed (float* pR = irRight)
                {
                    NativeDspInterop.club_sim_load_ir(_clubSim.DangerousGetHandle(), pL, pR, frames);
                }
            }
        }

        public void ResetClipLatch()
        {
            lock (_analyzerCoreLock)
                _core.ResetClipAndIntegrated();
        }

        public void ResetLoudnessWindows()
        {
            lock (_analyzerCoreLock)
                _core.ResetLoudnessWindows(resetIntegrated: false);
            lock (_previewLock)
            {
                if (_livePreview is not null && !_livePreview.IsInvalid)
                    NativeDspInterop.live_preview_reset(_livePreview.DangerousGetHandle());
            }
            lock (_clubLock)
            {
                if (_clubSim is not null && !_clubSim.IsInvalid)
                    NativeDspInterop.club_sim_reset(_clubSim.DangerousGetHandle());
            }
        }

        public void ResetPeakHold() => _core.ResetPeakHold();

        public void Dispose()
        {
            _secondaryTap = null;
            _analyzerStop = true;
            try { _analyzerSignal.Set(); } catch { }
            try { _analyzerThread.Join(300); } catch { }
            try { _analyzerSignal.Dispose(); } catch { }
            lock (_previewLock)
                _livePreview?.Dispose();
            lock (_clubLock)
                _clubSim?.Dispose();
            lock (_sourceSwapLock)
            {
                try { _fadingReader?.Dispose(); } catch { }
                try { _activeReader.Dispose(); } catch { }
                _fadingReader = null;
                _fadingSource = null;
            }
            lock (_analyzerCoreLock)
                _core.Dispose();
        }

        private void PushToSecondaryBuffer(float[] src, int srcOffset, int floatCount)
        {
            var tap = _secondaryTap;
            if (tap is null || floatCount <= 0) return;

            int bytes = floatCount * sizeof(float);
            if (_secondaryByteScratch.Length < bytes)
                _secondaryByteScratch = new byte[bytes];

            MemoryMarshal.AsBytes(src.AsSpan(srcOffset, floatCount)).CopyTo(_secondaryByteScratch);
            tap.AddSamples(_secondaryByteScratch, 0, bytes);
        }

        public unsafe int Read(float[] buffer, int offset, int count)
        {
            int read;
            AudioFileReader? finishedFadingReader = null;

            lock (_sourceSwapLock)
            {
                if (_loopEnabled && _loopEndSec > _loopStartSec + 0.5)
                {
                    double curSec = _activeReader.CurrentTime.TotalSeconds;
                    if (curSec >= _loopEndSec && _loopStartSec < _activeReader.TotalTime.TotalSeconds)
                    {
                        _activeReader.CurrentTime = TimeSpan.FromSeconds(_loopStartSec);
                    }
                }

                read = _activeSource.Read(buffer, offset, count);
                Volatile.Write(ref _cachedCurrentTimeTicks, _activeReader.CurrentTime.Ticks);
                if (read <= 0) return read;

                int framesRead = read / 2;

                if (_fadingSource is not null && _xfadeFramePos < _xfadeFramesTotal)
                {
                    if (_xfadeScratch.Length < read)
                        _xfadeScratch = new float[read];

                    int oldRead = _fadingSource.Read(_xfadeScratch, 0, read);
                    for (int f = 0; f < framesRead; f++)
                    {
                        int idx = offset + f * 2;
                        int oldIdx = f * 2;
                        float oL = (oldIdx < oldRead) ? _xfadeScratch[oldIdx] * _fadingSlotCompLin : 0f;
                        float oR = (oldIdx + 1 < oldRead) ? _xfadeScratch[oldIdx + 1] * _fadingSlotCompLin : oL;

                        float nL = buffer[idx] * _curSlotCompLin;
                        float nR = (idx + 1 < offset + read) ? buffer[idx + 1] * _curSlotCompLin : nL;

                        if (_xfadeFramePos < _xfadeFramesTotal)
                        {
                            float alpha = (float)_xfadeFramePos / _xfadeFramesTotal;
                            float wNew = 0.5f * (1.0f - MathF.Cos(MathF.PI * alpha));
                            float wOld = 1.0f - wNew;
                            buffer[idx] = oL * wOld + nL * wNew;
                            if (idx + 1 < offset + read)
                                buffer[idx + 1] = oR * wOld + nR * wNew;
                            _xfadeFramePos++;
                        }
                        else
                        {
                            buffer[idx] = nL;
                            if (idx + 1 < offset + read)
                                buffer[idx + 1] = nR;
                        }
                    }

                    if (_xfadeFramePos >= _xfadeFramesTotal)
                    {
                        finishedFadingReader = _fadingReader;
                        _fadingReader = null;
                        _fadingSource = null;
                    }
                }
                else
                {
                    bool needGainApply = MathF.Abs(_curSlotCompLin - 1.0f) > 1e-4f || MathF.Abs(_targetSlotCompLin - 1.0f) > 1e-4f;
                    if (needGainApply)
                    {
                        float sc = _gainSmoothCoeff;
                        float target = _targetSlotCompLin;
                        for (int f = 0; f < framesRead; f++)
                        {
                            _curSlotCompLin += sc * (target - _curSlotCompLin);
                            int idx = offset + f * 2;
                            buffer[idx] *= _curSlotCompLin;
                            if (idx + 1 < offset + read)
                                buffer[idx + 1] *= _curSlotCompLin;
                        }
                    }
                }
            }

            if (finishedFadingReader is not null)
            {
                try { finishedFadingReader.Dispose(); } catch { }
            }

            int totalFrames = read / 2;

            // 1. Optional Rust Real-Time Mastering Preview
            if (_livePreviewEnabled && _livePreview is not null && !_livePreview.IsInvalid && totalFrames > 0)
            {
                lock (_previewLock)
                {
                    if (!_livePreview.IsInvalid)
                    {
                        fixed (float* ptr = &buffer[offset])
                        {
                            NativeDspInterop.live_preview_process_interleaved(
                                _livePreview.DangerousGetHandle(), ptr, totalFrames);
                        }
                    }
                }
            }

            // Optional Pre-Club-Sim Clean Cue Tap for Booth / Headphones Dual-Output!
            bool tapPreClub = _secondaryTap is not null && SecondaryBypassClubSim;
            if (tapPreClub)
            {
                if (_secondaryPreScratch.Length < read)
                    _secondaryPreScratch = new float[read];
                Array.Copy(buffer, offset, _secondaryPreScratch, 0, read);
                PushToSecondaryBuffer(_secondaryPreScratch, 0, read);
            }

            // 2. Real-Time Club & Stage Acoustic Speaker Simulator + Diagnostic Monitor Filters
            if (_clubSim is not null && !_clubSim.IsInvalid && totalFrames > 0)
            {
                float grDb = 0f;
                lock (_clubLock)
                {
                    if (!_clubSim.IsInvalid)
                    {
                        fixed (float* ptr = &buffer[offset])
                        {
                            grDb = NativeDspInterop.club_sim_process_interleaved(
                                _clubSim.DangerousGetHandle(), ptr, totalFrames);
                        }
                    }
                }
                _onPaGrDb(grDb);
            }
            else if (_clubParamsManaged.DiagnosticMode != 0)
            {
                int dMode = _clubParamsManaged.DiagnosticMode;
                for (int i = 0; i < read; i += 2)
                {
                    float l = buffer[offset + i];
                    float r = (i + 1 < read) ? buffer[offset + i + 1] : l;
                    switch (dMode)
                    {
                        case 1:
                        case 2:
                            l = _subFallbackL.Transform(l);
                            r = _subFallbackR.Transform(r);
                            break;
                        case 4:
                        case 5:
                            float m = 0.5f * (l + r);
                            l = m;
                            r = m;
                            break;
                        case 6:
                            float s = 0.5f * (l - r);
                            l = s;
                            r = -s;
                            break;
                    }
                    buffer[offset + i] = l;
                    if (i + 1 < read) buffer[offset + i + 1] = r;
                }
            }

            // Post-Club-Sim Tap for Booth / Headphones Dual-Output (mirrors Master speakers!)
            if (_secondaryTap is not null && !tapPreClub)
            {
                PushToSecondaryBuffer(buffer, offset, read);
            }

            var mode = FilterMode;
            float gain = Gain;
            bool masterMono = MasterMono;
            long tapW = _tapWritePos;

            for (int i = 0; i < read; i += 2)
            {
                float rawL = buffer[offset + i];
                float rawR = (i + 1 < read) ? buffer[offset + i + 1] : rawL;

                float outL = rawL, outR = rawR;
                switch (mode)
                {
                    case MonitorFilterMode.HighPass10k:
                        outL = _hp10L2.Transform(_hp10L1.Transform(rawL)) * 2.2f;
                        outR = _hp10R2.Transform(_hp10R1.Transform(rawR)) * 2.2f;
                        break;
                    case MonitorFilterMode.HighPass16k:
                        outL = _hp16L2.Transform(_hp16L1.Transform(rawL)) * 4.0f;
                        outR = _hp16R2.Transform(_hp16R1.Transform(rawR)) * 4.0f;
                        break;
                    case MonitorFilterMode.OctaveDown16k:
                        float hiL = _hp16L2.Transform(_hp16L1.Transform(rawL));
                        float hiR = _hp16R2.Transform(_hp16R1.Transform(rawR));
                        float carrier = (float)(2.0 * Math.Cos(_oscPhase));
                        _oscPhase += _oscStep;
                        if (_oscPhase > 2.0 * Math.PI) _oscPhase -= 2.0 * Math.PI;
                        outL = _lpShiftL2.Transform(_lpShiftL1.Transform(hiL * carrier)) * 5.0f;
                        outR = _lpShiftR2.Transform(_lpShiftR1.Transform(hiR * carrier)) * 5.0f;
                        break;
                }

                float scopeL = (mode is MonitorFilterMode.HighPass10k or MonitorFilterMode.HighPass16k) ? Math.Clamp(outL, -1.5f, 1.5f) : rawL;
                float scopeR = (mode is MonitorFilterMode.HighPass10k or MonitorFilterMode.HighPass16k) ? Math.Clamp(outR, -1.5f, 1.5f) : rawR;

                // Zero-allocation lock-free SPSC tap write (FFT & EBU run off-thread on VexalAudioAnalyzer!)
                int tapIdx = (int)(tapW & TapRingMask);
                _tapRawL[tapIdx] = rawL;
                _tapRawR[tapIdx] = rawR;
                _tapScopeL[tapIdx] = scopeL;
                _tapScopeR[tapIdx] = scopeR;
                tapW++;

                if (masterMono)
                {
                    float m = 0.5f * (outL + outR);
                    outL = m;
                    outR = m;
                }

                float sL = outL * gain;
                float sR = outR * gain;
                if (mode == MonitorFilterMode.Full)
                {
                    // Final output safety: never hand > 0 dBFS to WASAPI/ASIO (avoids Windows
                    // CAudioLimiter / DAC hard-clip). Transparent below -0.9 dBFS.
                    buffer[offset + i] = SoftSafetyClip(sL);
                    if (i + 1 < read)
                        buffer[offset + i + 1] = SoftSafetyClip(sR);
                }
                else
                {
                    buffer[offset + i] = MathF.Tanh(sL);
                    if (i + 1 < read)
                        buffer[offset + i + 1] = MathF.Tanh(sR);
                }
            }

            Volatile.Write(ref _tapWritePos, tapW);
            _analyzerSignal.Set();

            return read;
        }

        /// <summary>Soft-knee output guard: identity up to 0.90, smooth tanh knee to an absolute 1.0 ceiling.</summary>
        private static float SoftSafetyClip(float x)
        {
            float a = MathF.Abs(x);
            if (a <= 0.90f) return x;
            float y = 0.90f + 0.10f * MathF.Tanh((a - 0.90f) / 0.10f);
            return x < 0f ? -y : y;
        }
    }
}

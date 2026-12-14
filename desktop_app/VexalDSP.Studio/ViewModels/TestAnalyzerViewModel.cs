using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.IO;
using System.Threading.Tasks;
using Avalonia.Threading;
using VexalDSP.Studio.Models;
using VexalDSP.Studio.Services;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;

namespace VexalDSP.Studio.ViewModels;

public sealed partial class TestAnalyzerViewModel : ObservableObject
{
    public MainWindowViewModel Root { get; }

    // Input Source Mode: File (A/B/C) vs Live Windows WASAPI System Loopback
    [ObservableProperty] private bool _isLiveSystemAudio;
    [ObservableProperty] private string _sourceStatusText = "FILE MODE — Kéo thả WAV/FLAC/MP3 hoặc bật LIVE SYSTEM AUDIO để đo & tắt Stem trực tiếp";
    [ObservableProperty] private string _errorText = string.Empty;

    // =========================================================================
    // MODULE 1: REALTIME LIVE STEMS DIRECTLY ON CURRENT PLAYBACK DEVICE
    // =========================================================================
    [ObservableProperty] private bool _isLiveStemsEnabled;
    [ObservableProperty] private bool _isLiveStemsConnecting;
    [ObservableProperty] private int _liveStemModeIndex; // 0=Native DirectML <100ms, 1=Native CPU INT8, 2=Native Passthrough, 3=Legacy 4-Stem HTDemucs, 4=Legacy 2-Stem MDX
    public IReadOnlyList<string> LiveStemModeOptions { get; } = new[]
    {
        "4-STEM HYBRID HQ (~148ms • MDX-HQ3 + Band-SCNet)",
        "2-STEM HQ FAST (~135ms • MDX-HQ3 Native FP16)",
        "ULTRA-LOW (<60ms • Band-SCNet 2.6M DirectML)",
        "ULTRA-LOW CPU (<65ms • Band-SCNet INT8)",
        "LEGACY PYTHON GPU (~400ms • HTDemucs)",
    };

    // Per-Process Audio Source Picker (System All vs Spotify / Chrome / Edge / VLC...)
    public ObservableCollection<AudioSourceAppItem> LiveSourceApps { get; } = new() { AudioSourceSessionEnumerator.SystemAllItem };
    [ObservableProperty] private AudioSourceAppItem? _selectedLiveSourceApp = AudioSourceSessionEnumerator.SystemAllItem;

    // Active (ON = true, Muted = false) + Solo toggles for the 4 Live Stem pads
    [ObservableProperty] private bool _isVocalsOn = true;
    [ObservableProperty] private bool _isDrumsOn = true;
    [ObservableProperty] private bool _isBassOn = true;
    [ObservableProperty] private bool _isOtherOn = true;

    [ObservableProperty] private bool _isVocalsSolo;
    [ObservableProperty] private bool _isDrumsSolo;
    [ObservableProperty] private bool _isBassSolo;
    [ObservableProperty] private bool _isOtherSolo;

    // Per-stem 60 FPS peak levels (0..1) for live LED bar meters
    [ObservableProperty] private double _vocalsPeakLevel;
    [ObservableProperty] private double _drumsPeakLevel;
    [ObservableProperty] private double _bassPeakLevel;
    [ObservableProperty] private double _otherPeakLevel;

    // Direct Same-Device Output (ON by default -> controls the user's current speakers/headphones directly!)
    [ObservableProperty] private bool _isDirectAudioOut = true;
    [ObservableProperty] private double _directOutputTrimDb;
    [ObservableProperty] private string _liveStemTelemetryText = "HYBRID HQ READY • MDX-HQ3 + Band-SCNet 2.60M (DirectML FP16)";

    public bool IsNativeLiveMode => LiveStemModeIndex <= 3;
    public bool IsLive4StemMode => LiveStemModeIndex != 1;
    public string Stem1PadLabel => IsLive4StemMode ? "DRUMS" : "INST";
    public string DirectTrimLabel => $"{DirectOutputTrimDb:+0.0;-0.0;0.0} dB";
    public string LiveStemsToggleLabel => IsLiveStemsConnecting
        ? "LOADING GPU..."
        : (IsLiveStemsEnabled ? "LIVE STEMS: ON" : "LIVE STEMS: OFF");

    // Layout & Freeze
    [ObservableProperty] private bool _isStripMode = true;
    [ObservableProperty] private bool _isFrozen;
    [ObservableProperty] private bool _showSpectrogramGrid = true;

    // 1. Spectrogram Settings (Locked Linear 0-24 kHz; Inferno & Viridis palettes)
    [ObservableProperty] private int _spectrogramPaletteIndex; // 0=Inferno, 1=Viridis
    public IReadOnlyList<string> PaletteOptions { get; } = new[] { "Inferno", "Viridis" };

    // 2. MiniMeters-Grade Spectrum Settings
    [ObservableProperty] private int _spectrumChannelIndex; // 0=Stereo, 1=Mid/Side, 2=Left/Right
    public IReadOnlyList<string> SpectrumChannelOptions { get; } = new[] { "Stereo", "Mid/Side", "L / R" };

    // 3. LUFS / Loudness Meter Mode
    [ObservableProperty] private int _loudnessMode = 1; // 0=Short-Term 3s, 1=Momentary 400ms, 2=Integrated, 3=RMS Fast 300ms
    public IReadOnlyList<string> LoudnessModeOptions { get; } = new[] { "ST (3.0s)", "MOM (400ms • MM)", "INT (Gated)", "RMS (300ms)" };

    // 4. Oscilloscope Settings
    [ObservableProperty] private bool _oscStereoDualTrace;
    [ObservableProperty] private int _oscZoomIndex; // 0=1x, 1=2x, 2=4x
    public IReadOnlyList<string> OscZoomOptions { get; } = new[] { "Zoom 1×", "Zoom 2×", "Zoom 4×" };
    public int OscZoomFactor => OscZoomIndex switch { 1 => 2, 2 => 4, _ => 1 };

    // 5. Stereometer / Vectorscope Settings
    [ObservableProperty] private bool _vectorDotMode;
    [ObservableProperty] private int _persistenceIndex = 1; // 0=3, 1=5, 2=9
    public IReadOnlyList<string> PersistenceOptions { get; } = new[] { "Trail Short", "Trail Med", "Trail Long" };
    public int VectorPersistenceFrames => PersistenceIndex switch { 0 => 3, 2 => 9, _ => 5 };

    // 6. Multiband Scrolling Waveform Settings
    [ObservableProperty] private int _waveColorMode; // 0=MiniMeters, 1=7 Color, 2=Mono
    public IReadOnlyList<string> WaveColorOptions { get; } = new[] { "MiniMeters", "7 Color", "Mono" };
    [ObservableProperty] private bool _waveStereoSplit = true;

    public bool IsGridMode => !IsStripMode;
    public bool IsFileMode => !IsLiveSystemAudio;

    private long _lastMeterUiTicks;

    public TestAnalyzerViewModel(MainWindowViewModel root)
    {
        Root = root;
        PushAnalyzerConfig();
        Root.Loopback.LiveStems.StatusUpdated += OnLiveStemStatusUpdated;
        Root.Loopback.NativeLiveStems.TelemetryUpdated += OnNativeLiveTelemetryUpdated;
        RefreshLiveSourceApps();
    }

    private void OnNativeLiveTelemetryUpdated(NativeLiveTelemetrySnapshot snap)
    {
        Dispatcher.UIThread.Post(() =>
        {
            if (!string.IsNullOrWhiteSpace(snap.Error))
            {
                ErrorText = snap.Error;
                LiveStemTelemetryText = "ERROR";
                return;
            }
            if (!snap.IsActive) return;

            string driftStr = $"{snap.DriftPpm:+0.0;-0.0;0.0}ppm";
            string gpuPart = snap.EngineMode switch
            {
                2 => $"MDX {snap.MdxInferMs:F1}ms + SCNet {snap.ScnetInferMs:F1}ms ({snap.EpName})",
                1 => $"MDX {snap.MdxInferMs:F1}ms ({snap.EpName})",
                _ => $"{snap.InferMsAvg:F1}ms {snap.EpName}",
            };
            LiveStemTelemetryText =
                $"~{snap.E2eLatencyMs:F0}ms E2E • {gpuPart} • {driftStr} • {snap.ThrottleTag} • {snap.IsolationTag}";

            if (snap.StemPeaks.Length >= 4)
            {
                VocalsPeakLevel = Math.Clamp(snap.StemPeaks[0], 0.0, 1.0);
                DrumsPeakLevel = Math.Clamp(snap.StemPeaks[1], 0.0, 1.0);
                BassPeakLevel = Math.Clamp(snap.StemPeaks[2], 0.0, 1.0);
                OtherPeakLevel = Math.Clamp(snap.StemPeaks[3], 0.0, 1.0);
            }
        }, DispatcherPriority.Background);
    }

    [RelayCommand]
    private void RefreshLiveSourceApps()
    {
        uint prevPid = SelectedLiveSourceApp?.TargetRootPid ?? 0;
        var items = AudioSourceSessionEnumerator.EnumerateActiveAudioApps();
        LiveSourceApps.Clear();
        AudioSourceAppItem? match = null;
        foreach (var item in items)
        {
            LiveSourceApps.Add(item);
            if (item.TargetRootPid == prevPid)
                match = item;
        }
        SelectedLiveSourceApp = match ?? LiveSourceApps[0];
    }

    private void OnLiveStemStatusUpdated(LiveStemStatusSnapshot snap)
    {
        long now = Environment.TickCount64;
        if (string.IsNullOrEmpty(snap.Error) && now - _lastMeterUiTicks < 33)
            return;
        _lastMeterUiTicks = now;

        Dispatcher.UIThread.Post(() =>
        {
            if (!string.IsNullOrWhiteSpace(snap.Error))
            {
                ErrorText = snap.Error;
                LiveStemTelemetryText = "ERROR";
                if (!snap.IsActive)
                {
                    IsLiveStemsEnabled = false;
                    IsLiveStemsConnecting = false;
                }
                return;
            }

            if (snap.IsActive)
            {
                string modeTag = Root.Loopback.LiveStems.IsDirectAudioEnabled
                    ? $"{Root.Loopback.LiveStems.IsolationModeTag} → {Root.Loopback.LiveStems.DirectDeviceName}"
                    : "VISUAL METERS ONLY";
                LiveStemTelemetryText = snap.InferenceMs > 0.1
                    ? $"{modeTag} • GPU {snap.InferenceMs:F0}ms • ~{snap.LatencyMs:F0}ms"
                    : $"{modeTag} • READY (~{snap.LatencyMs:F0}ms)";
                if (snap.StemPeaks.Length >= 4)
                {
                    VocalsPeakLevel = Math.Clamp(snap.StemPeaks[0], 0.0, 1.0);
                    DrumsPeakLevel = Math.Clamp(snap.StemPeaks[1], 0.0, 1.0);
                    BassPeakLevel = Math.Clamp(snap.StemPeaks[2], 0.0, 1.0);
                    OtherPeakLevel = Math.Clamp(snap.StemPeaks[3], 0.0, 1.0);
                }
            }
        }, DispatcherPriority.Background);
    }

    partial void OnIsStripModeChanged(bool value) => OnPropertyChanged(nameof(IsGridMode));
    partial void OnIsLiveSystemAudioChanged(bool value) => OnPropertyChanged(nameof(IsFileMode));
    partial void OnOscZoomIndexChanged(int value) => OnPropertyChanged(nameof(OscZoomFactor));
    partial void OnPersistenceIndexChanged(int value) => OnPropertyChanged(nameof(VectorPersistenceFrames));
    partial void OnIsLiveStemsEnabledChanged(bool value) => OnPropertyChanged(nameof(LiveStemsToggleLabel));
    partial void OnIsLiveStemsConnectingChanged(bool value) => OnPropertyChanged(nameof(LiveStemsToggleLabel));

    partial void OnDirectOutputTrimDbChanged(double value)
    {
        OnPropertyChanged(nameof(DirectTrimLabel));
        Root.Loopback.LiveStems.SetOutputTrimDb(value);
        Root.Loopback.NativeLiveStems.SetOutputTrimDb(value);
    }

    partial void OnIsDirectAudioOutChanged(bool value)
    {
        if (IsLiveStemsEnabled && !IsNativeLiveMode)
        {
            Root.Loopback.LiveStems.SetDirectAudioEnabled(
                value,
                Root.Loopback.IsSelfExcludedLoopback,
                Root.Loopback.RecentPreDuckRms);
        }
    }

    partial void OnLiveStemModeIndexChanged(int value)
    {
        OnPropertyChanged(nameof(IsNativeLiveMode));
        OnPropertyChanged(nameof(IsLive4StemMode));
        OnPropertyChanged(nameof(Stem1PadLabel));
        if (IsLiveStemsEnabled)
        {
            if (IsNativeLiveMode)
            {
                _ = RestartNativeLiveStemsAsync();
            }
            else if (Root.Loopback.LiveStems.IsActive)
            {
                _ = Root.Loopback.LiveStems.SwitchModeAsync("4stem_htdemucs");
                PushLiveStemChannelsToMixer();
            }
        }
    }

    private async Task RestartNativeLiveStemsAsync()
    {
        StopLiveStemsInternal();
        await ToggleLiveStemsAsync();
    }

    partial void OnIsVocalsOnChanged(bool value) => PushLiveStemChannelsToMixer();
    partial void OnIsDrumsOnChanged(bool value) => PushLiveStemChannelsToMixer();
    partial void OnIsBassOnChanged(bool value) => PushLiveStemChannelsToMixer();
    partial void OnIsOtherOnChanged(bool value) => PushLiveStemChannelsToMixer();
    partial void OnIsVocalsSoloChanged(bool value) => PushLiveStemChannelsToMixer();
    partial void OnIsDrumsSoloChanged(bool value) => PushLiveStemChannelsToMixer();
    partial void OnIsBassSoloChanged(bool value) => PushLiveStemChannelsToMixer();
    partial void OnIsOtherSoloChanged(bool value) => PushLiveStemChannelsToMixer();

    private void PushLiveStemChannelsToMixer()
    {
        var ls = Root.Loopback.LiveStems;
        ls.SetChannelState(0, muted: !IsVocalsOn, solo: IsVocalsSolo);
        ls.SetChannelState(1, muted: !IsDrumsOn, solo: IsDrumsSolo);
        ls.SetChannelState(2, muted: !IsBassOn, solo: IsBassSolo);
        ls.SetChannelState(3, muted: !IsOtherOn, solo: IsOtherSolo);

        var nat = Root.Loopback.NativeLiveStems;
        nat.SetChannelState(0, muted: !IsVocalsOn, solo: IsVocalsSolo);
        nat.SetChannelState(1, muted: !IsDrumsOn, solo: IsDrumsSolo);
        nat.SetChannelState(2, muted: !IsBassOn, solo: IsBassSolo);
        nat.SetChannelState(3, muted: !IsOtherOn, solo: IsOtherSolo);
    }

    private void PushAnalyzerConfig()
    {
        Root.ConfigureAnalyzers(
            fftSize: 65536,
            tiltDbPerOct: 0.0f,
            floorDb: -96.0f,
            octaveSmoothMode: 0,
            temporalSmooth: 0.25f);
    }

    [RelayCommand]
    private void SelectFileSource()
    {
        ErrorText = string.Empty;
        StopLiveStemsInternal();
        if (Root.Loopback.IsCapturing)
            Root.Loopback.Stop();
        IsLiveSystemAudio = false;
        Root.SyncPlayerUiState();
        SourceStatusText = Root.Player.ActiveTrackPath is { Length: > 0 } p
            ? $"FILE MODE • {Path.GetFileName(p)}"
            : "FILE MODE — Chọn file test hoặc dùng nguồn A / B / C đang nạp";
    }

    [RelayCommand]
    private void SelectLiveSystemAudio()
    {
        ErrorText = string.Empty;
        try
        {
            if (Root.Player.IsPlaying)
                Root.Player.Stop();
            PushAnalyzerConfig();
            Root.Loopback.SetFilterMode(Root.Player.FilterMode);
            Root.Loopback.Start();
            IsLiveSystemAudio = true;
            Root.ActiveBpmLcd = "--.-";
            Root.SyncPlayerUiState();
            SourceStatusText = $"LIVE MODE • {Root.Loopback.DeviceInfo} • Real-Time 60 FPS";
            Root.StatusBannerMessage = "TEST LAB: Đang bắt LIVE SYSTEM AUDIO — Bật LIVE STEMS để tắt/mở Vocals, Drums, Bass, Other trực tiếp trên loa/tai nghe đang dùng!";
        }
        catch (Exception ex)
        {
            IsLiveSystemAudio = false;
            ErrorText = $"Không thể mở WASAPI Loopback: {ex.Message}";
        }
    }

    [RelayCommand]
    private async Task ToggleLiveStemsAsync()
    {
        ErrorText = string.Empty;

        if (IsLiveStemsEnabled || IsLiveStemsConnecting)
        {
            StopLiveStemsInternal();
            Root.StatusBannerMessage = "LIVE STEMS: Đã tắt & khôi phục nguyên bản âm lượng các ứng dụng.";
            return;
        }

        if (!IsLiveSystemAudio || !Root.Loopback.IsCapturing)
            SelectLiveSystemAudio();
        if (!Root.Loopback.IsCapturing)
            return;

        IsLiveStemsConnecting = true;
        try
        {
            if (IsNativeLiveMode)
            {
                (int hybridMode, int epMode, string modeBadge) = LiveStemModeIndex switch
                {
                    0 => (2, 0, "HYBRID HQ 4-STEM (~148ms)"),
                    1 => (1, 0, "2-STEM HQ FAST (~135ms)"),
                    2 => (0, 0, "ULTRA-LOW (<60ms)"),
                    _ => (0, 3, "ULTRA-LOW CPU (<65ms)"),
                };
                LiveStemTelemetryText = $"INIT {modeBadge} (DirectML)...";
                uint targetPid = SelectedLiveSourceApp?.IsSystemAll == false
                    ? SelectedLiveSourceApp.TargetRootPid
                    : 0u;

                Root.Loopback.NativeLiveStems.SetOutputTrimDb(DirectOutputTrimDb);
                PushLiveStemChannelsToMixer();

                string? startErr = null;
                bool ok = await Task.Run(() => Root.Loopback.NativeLiveStems.Start(
                    Root.Loopback.CaptureSampleRate,
                    targetPid,
                    epMode,
                    hybridMode,
                    directAudioEnabled: IsDirectAudioOut,
                    hasSelfExcludedLoopback: Root.Loopback.IsSelfExcludedLoopback,
                    preDuckReferenceRms: Root.Loopback.RecentPreDuckRms,
                    routingConfig: Root.Player.Routing,
                    out startErr));

                if (!ok)
                {
                    ErrorText = startErr ?? $"Không thể khởi chạy {modeBadge}.";
                    LiveStemTelemetryText = "NATIVE INIT FAILED";
                    return;
                }

                PushLiveStemChannelsToMixer();
                IsLiveStemsEnabled = true;
                string srcTag = targetPid > 0 ? $"APP PID {targetPid}" : "SYSTEM AUDIO";
                SourceStatusText = $"{modeBadge} • {srcTag} → {Root.Loopback.NativeLiveStems.DirectDeviceName}";
                Root.StatusBannerMessage = $"{modeBadge} ĐANG CHẠY ({srcTag}): 100% Rust Native + DirectML, không cần Python sidecar!";
                return;
            }

            LiveStemTelemetryText = "WARMING UP PYTHON GPU SIDECAR...";
            if (!Root.IsEngineOnline && !await Root.WaitForEngineReadyAsync())
            {
                ErrorText = "Python GPU Sidecar chưa sẵn sàng để chạy Legacy Live Stems.";
                LiveStemTelemetryText = "SIDECAR OFFLINE";
                return;
            }

            string modeKey = "4stem_htdemucs";
            Root.Loopback.LiveStems.SetOutputTrimDb(DirectOutputTrimDb);
            PushLiveStemChannelsToMixer();

            await Root.Loopback.LiveStems.StartAsync(
                Root.Sidecar.WebSocketBaseUrl,
                modeKey,
                Root.Loopback.CaptureSampleRate,
                directAudioEnabled: IsDirectAudioOut,
                hasSelfExcludedLoopback: Root.Loopback.IsSelfExcludedLoopback,
                preDuckReferenceRms: Root.Loopback.RecentPreDuckRms,
                routingConfig: Root.Player.Routing);
            PushLiveStemChannelsToMixer();

            IsLiveStemsEnabled = true;
            SourceStatusText = $"LIVE STEMS ({(IsLive4StemMode ? "4-STEM HTDemucs" : "2-STEM MDX-HQ3")}) • DIRECT ON {Root.Loopback.LiveStems.DirectDeviceName}";
            Root.StatusBannerMessage = $"LIVE STEMS TRỰC TIẾP TRÊN {Root.Loopback.LiveStems.DirectDeviceName}: Bấm VOCALS / DRUMS / BASS / OTHER (hoặc phím 1-4) để tắt/bật ngay!";
        }
        catch (Exception ex)
        {
            IsLiveStemsEnabled = false;
            ErrorText = $"Không thể bật Live Stems: {ex.Message}";
            LiveStemTelemetryText = "FAILED";
        }
        finally
        {
            IsLiveStemsConnecting = false;
        }
    }

    [RelayCommand]
    private void ResetDirectTrim() => DirectOutputTrimDb = 0.0;

    [RelayCommand]
    private void ToggleStemActive(string indexStr)
    {
        if (!int.TryParse(indexStr, out int idx)) return;
        switch (idx)
        {
            case 0: IsVocalsOn = !IsVocalsOn; break;
            case 1: IsDrumsOn = !IsDrumsOn; break;
            case 2: IsBassOn = !IsBassOn; break;
            case 3: IsOtherOn = !IsOtherOn; break;
        }
    }

    [RelayCommand]
    private void ToggleStemSolo(string indexStr)
    {
        if (!int.TryParse(indexStr, out int idx)) return;
        switch (idx)
        {
            case 0: IsVocalsSolo = !IsVocalsSolo; break;
            case 1: IsDrumsSolo = !IsDrumsSolo; break;
            case 2: IsBassSolo = !IsBassSolo; break;
            case 3: IsOtherSolo = !IsOtherSolo; break;
        }
    }

    [RelayCommand]
    private void PresetKaraoke()
    {
        IsVocalsSolo = false;
        IsDrumsSolo = false;
        IsBassSolo = false;
        IsOtherSolo = false;
        IsVocalsOn = false;
        IsDrumsOn = true;
        IsBassOn = true;
        IsOtherOn = true;
        PushLiveStemChannelsToMixer();
    }

    [RelayCommand]
    private void PresetDrumsBass()
    {
        IsVocalsOn = true;
        IsDrumsOn = true;
        IsBassOn = true;
        IsOtherOn = true;
        IsVocalsSolo = false;
        IsDrumsSolo = true;
        IsBassSolo = true;
        IsOtherSolo = false;
        PushLiveStemChannelsToMixer();
    }

    [RelayCommand]
    private void PresetCleanVocal()
    {
        IsVocalsOn = true;
        IsDrumsOn = true;
        IsBassOn = true;
        IsOtherOn = true;
        IsVocalsSolo = true;
        IsDrumsSolo = false;
        IsBassSolo = false;
        IsOtherSolo = false;
        PushLiveStemChannelsToMixer();
    }

    [RelayCommand]
    private void ResetLiveStems()
    {
        IsVocalsOn = true;
        IsDrumsOn = true;
        IsBassOn = true;
        IsOtherOn = true;
        IsVocalsSolo = false;
        IsDrumsSolo = false;
        IsBassSolo = false;
        IsOtherSolo = false;
        Root.Loopback.LiveStems.ResetAllUnmuted();
        Root.Loopback.NativeLiveStems.ResetAllUnmuted();
    }

    private void StopLiveStemsInternal()
    {
        IsLiveStemsEnabled = false;
        IsLiveStemsConnecting = false;
        VocalsPeakLevel = 0;
        DrumsPeakLevel = 0;
        BassPeakLevel = 0;
        OtherPeakLevel = 0;
        LiveStemTelemetryText = "HYBRID HQ READY • MDX-HQ3 + Band-SCNet 2.60M (DirectML FP16)";
        Root.Loopback.LiveStems.Stop();
        Root.Loopback.NativeLiveStems.Stop();
    }

    [RelayCommand] private void SetStripMode() => IsStripMode = true;
    [RelayCommand] private void SetGridMode() => IsStripMode = false;
    [RelayCommand] private void ToggleFreeze() => IsFrozen = !IsFrozen;
    [RelayCommand] private void ResetMeters() => Root.ResetMeterClip();

    public async Task LoadTestFileAsync(string path)
    {
        if (string.IsNullOrWhiteSpace(path) || !File.Exists(path))
            return;

        SelectFileSource();
        string fullPath = Path.GetFullPath(path);
        string name = Path.GetFileName(fullPath);
        SourceStatusText = $"FILE MODE • {name}";

        Root.LoadComparisonTracks(trackA: fullPath, autoSelect: AudioSlot.OriginalA);
        if (!Root.Player.IsPlaying)
            Root.Player.TogglePlayPause();

        if (Root.IsEngineOnline || await Root.WaitForEngineReadyAsync())
        {
            if (!string.Equals(Root.Player.ActiveTrackPath, fullPath, StringComparison.OrdinalIgnoreCase))
                return;
            try
            {
                var ins = await Root.Api.InspectLocalAsync(fullPath);
                if (!string.Equals(Root.Player.ActiveTrackPath, fullPath, StringComparison.OrdinalIgnoreCase))
                    return;
                Root.UpdateAnalyzerMarkers(inputCutoffHz: ins.Specs.TrueCeilingHz);
                Root.LoadComparisonTracks(trackA: fullPath, peaks: ins.WaveformPeaks);
                Root.ActiveBpmLcd = ins.Tempo.PrimaryBpm > 0 ? $"{ins.Tempo.PrimaryBpm:F1}" : "--.-";
                SourceStatusText = $"FILE MODE • {name} • {ins.Specs.SampleRateKhz} • Ceiling {ins.Specs.TrueCeilingKhz} • {ins.Tempo.PrimaryBpm:F1} BPM";
            }
            catch
            {
                // Native NAudio playback still runs cleanly
            }
        }
    }
}

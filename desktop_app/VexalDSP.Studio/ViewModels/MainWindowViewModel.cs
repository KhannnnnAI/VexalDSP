using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.Threading;
using System.Threading.Tasks;
using Avalonia.Threading;
using VexalDSP.Studio.Interop;
using VexalDSP.Studio.Models;
using VexalDSP.Studio.Services;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;

namespace VexalDSP.Studio.ViewModels;

public sealed partial class MainWindowViewModel : ObservableObject, IAsyncDisposable
{
    public PythonSidecarService Sidecar { get; }
    public VexalApiClient Api { get; }
    public StudioAudioPlayer Player { get; }
    public SystemLoopbackService Loopback { get; }

    public FullPipelineViewModel FullPipeline { get; }
    public HybridFusionViewModel HybridFusion { get; }
    public StandaloneMasterViewModel StandaloneMaster { get; }
    public TestAnalyzerViewModel TestLab { get; }
    public ClubStageTestViewModel ClubStage { get; }
    public StemExtractorViewModel StemExtractor { get; }
    public AudioOutputRoutingViewModel AudioRouting { get; }
    public EngineConsoleViewModel EngineConsole { get; }
    public MiniBarViewModel MiniBar { get; }

    public event Action<bool>? MiniBarModeRequested;
    public event Action? ExitAppRequested;

    [ObservableProperty] private bool _isMiniBarMode;

    private readonly DispatcherTimer _playbackTimer;
    private readonly DispatcherTimer _healthTimer;

    [ObservableProperty] private int _selectedTabIndex;
    [ObservableProperty] private bool _isBlindModeActive;

    // Engine & Hardware Topbar Telemetry
    [ObservableProperty] private string _engineStateText = "BOOTING AI SIDECAR...";
    [ObservableProperty] private bool _isEngineOnline;
    [ObservableProperty] private bool _isEngineStarting = true;
    [ObservableProperty] private string? _engineStartupError;
    [ObservableProperty] private string _gpuBadgeText = "GPU: DETECTING...";
    [ObservableProperty] private string _igpuBadgeText = "iGPU: --";
    [ObservableProperty] private string _igpuTooltip = "Click để làm tươi / kích hoạt lại Intel UHD iGPU (Dual-GPU)";
    [ObservableProperty] private string _rustBadgeText = NativeDspInterop.IsAvailable ? "RUST AVX2+FMA" : "C# FALLBACK";
    private CancellationTokenSource? _displayChangeCts;
    [ObservableProperty] private string _rustEngineTooltip = NativeDspInterop.EngineInfo;
    [ObservableProperty] private bool _isLiveMasteringPreview;
    [ObservableProperty] private string _vramBadgeText = "VRAM --";
    [ObservableProperty] private string _statusBannerMessage = "Khởi động Python Dual-GPU AI/DSP Sidecar...";

    private Task<bool>? _engineStartupTask;

    // Integrated DAW Topbar Transport & LCD Readouts
    [ObservableProperty] private bool _isPlaying;
    [ObservableProperty] private string _activeTrackLabel = "NO SOURCE LOADED";
    [ObservableProperty] private string _currentTimecode = "00:00.000";
    [ObservableProperty] private string _totalTimeText = "00:00";
    [ObservableProperty] private string _activeBpmLcd = "--.-";
    [ObservableProperty] private double _playbackProgress;
    [ObservableProperty] private double _volumePercent = 100.0;

    [ObservableProperty] private bool _hasTrackA;
    [ObservableProperty] private bool _hasTrackB;
    [ObservableProperty] private bool _hasTrackC;
    [ObservableProperty] private bool _isSlotA = true;
    [ObservableProperty] private bool _isSlotB;
    [ObservableProperty] private bool _isSlotC;

    [ObservableProperty] private bool _isFilterFull = true;
    [ObservableProperty] private bool _isFilter10k;
    [ObservableProperty] private bool _isFilter16k;
    [ObservableProperty] private bool _isFilterOctaveDown;

    // Unified 42 FPS Multi-Analyzer Feed (RTA, Meter Bridge, and 6 MiniMeters Scopes!)
    [ObservableProperty] private AudioAnalysisFrame _liveAnalysis = AudioAnalysisFrame.Empty;
    [ObservableProperty] private IReadOnlyList<float>? _waveformPeaks;
    [ObservableProperty] private StereoWaveformData? _stereoWaveform;
    [ObservableProperty] private double _analyzerInputCutoffHz = 15200.0;
    [ObservableProperty] private double _analyzerGenreLpfHz = 19800.0;

    private readonly Dictionary<string, StereoWaveformData> _stereoWaveCache = new(StringComparer.OrdinalIgnoreCase);
    private CancellationTokenSource? _stereoWaveCts;

    public ObservableCollection<GenreProfileDto> GenreProfiles { get; } = new();

    public bool IsTabFullPipeline => SelectedTabIndex == 0;
    public bool IsTabHybrid => SelectedTabIndex == 1;
    public bool IsTabMaster => SelectedTabIndex == 2;
    public bool IsTabTestLab => SelectedTabIndex == 3;
    public bool IsTabClubStage => SelectedTabIndex == 4;
    public bool IsTabConsole => SelectedTabIndex == 5;
    public bool IsTabSamples => SelectedTabIndex == 6;

    public MainWindowViewModel()
    {
        Sidecar = new PythonSidecarService();
        Api = new VexalApiClient(Sidecar);
        Player = new StudioAudioPlayer();
        Loopback = new SystemLoopbackService();

        FullPipeline = new FullPipelineViewModel(this);
        HybridFusion = new HybridFusionViewModel(this);
        StandaloneMaster = new StandaloneMasterViewModel(this);
        TestLab = new TestAnalyzerViewModel(this);
        ClubStage = new ClubStageTestViewModel(this);
        StemExtractor = new StemExtractorViewModel(this);
        AudioRouting = new AudioOutputRoutingViewModel(this);
        EngineConsole = new EngineConsoleViewModel(this);
        MiniBar = new MiniBarViewModel(this);
        MiniBar.RestoreFullStudioRequested += ExitMiniBarMode;
        MiniBar.ExitApplicationRequested += () => ExitAppRequested?.Invoke();

        Player.AnalysisUpdated += frame =>
        {
            if (!Loopback.IsCapturing)
                Dispatcher.UIThread.Post(() => LiveAnalysis = frame, DispatcherPriority.Render);
        };
        Loopback.AnalysisUpdated += frame =>
        {
            if (Loopback.IsCapturing)
                Dispatcher.UIThread.Post(() => LiveAnalysis = frame, DispatcherPriority.Render);
        };
        Player.PlaybackStateChanged += () =>
        {
            Dispatcher.UIThread.Post(SyncPlayerUiState);
        };

        _playbackTimer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(40) };
        _playbackTimer.Tick += (_, _) =>
        {
            if (Loopback.IsCapturing)
            {
                IsPlaying = !TestLab.IsFrozen;
                CurrentTimecode = FormatTimecode(Loopback.ElapsedTime);
                ActiveTrackLabel = $"LIVE  |  {Loopback.DeviceInfo}";
                if (LiveAnalysis.LiveBpm > 40f)
                    ActiveBpmLcd = $"{LiveAnalysis.LiveBpm:F1}";
            }
            else if (Player.IsPlaying)
            {
                PlaybackProgress = Player.ProgressRatio;
                CurrentTimecode = FormatTimecode(Player.CurrentTime);
                TotalTimeText = DesktopHelpers.FormatTime(Player.TotalTime);
            }

            if (IsTabClubStage)
                ClubStage.PollRealtimeTelemetry();
        };
        _playbackTimer.Start();

        _healthTimer = new DispatcherTimer { Interval = TimeSpan.FromSeconds(6) };
        _healthTimer.Tick += async (_, _) =>
        {
            if (IsEngineOnline)
                await RefreshHealthSilentAsync();
        };
        _healthTimer.Start();
    }

    partial void OnSelectedTabIndexChanged(int value)
    {
        OnPropertyChanged(nameof(IsTabFullPipeline));
        OnPropertyChanged(nameof(IsTabHybrid));
        OnPropertyChanged(nameof(IsTabMaster));
        OnPropertyChanged(nameof(IsTabTestLab));
        OnPropertyChanged(nameof(IsTabClubStage));
        OnPropertyChanged(nameof(IsTabConsole));
        OnPropertyChanged(nameof(IsTabSamples));

        ClubStage.SetTabActive(value == 4);

        if (value == 6 && IsEngineOnline)
        {
            _ = StemExtractor.RefreshUvrInventoryAsync();
        }

        if (value == 4 && (Player.HasTrackA || Player.HasTrackB || Player.HasTrackC) && !ClubStage.HasQcReport && !ClubStage.IsScanningQc && IsEngineOnline)
        {
            _ = ClubStage.RunQcScanAsync();
        }
    }

    partial void OnVolumePercentChanged(double value)
    {
        Player.Volume = (float)(Math.Clamp(value, 0.0, 100.0) / 100.0);
    }

    public Task InitializeAsync()
    {
        if (_engineStartupTask is { IsCompleted: false })
            return _engineStartupTask;

        _engineStartupTask = StartEngineCoreAsync(restart: false, CancellationToken.None);
        return _engineStartupTask;
    }

    public Task<bool> RestartEngineAsync(CancellationToken ct = default)
    {
        _engineStartupTask = StartEngineCoreAsync(restart: true, ct);
        return _engineStartupTask;
    }

    public async Task<bool> WaitForEngineReadyAsync(CancellationToken ct = default)
    {
        if (IsEngineOnline && Sidecar.IsRunning)
            return true;

        Task<bool>? pending = _engineStartupTask;
        if (pending is not null && !pending.IsCompleted)
        {
            return await pending.WaitAsync(ct);
        }

        if (!IsEngineOnline && !Sidecar.IsRunning)
        {
            _engineStartupTask = StartEngineCoreAsync(restart: false, ct);
            return await _engineStartupTask.WaitAsync(ct);
        }

        return IsEngineOnline;
    }

    private async Task<bool> StartEngineCoreAsync(bool restart, CancellationToken ct)
    {
        IsEngineStarting = true;
        EngineStartupError = null;
        try
        {
            EngineStateText = restart ? "RESTARTING PYTHON SIDECAR..." : "STARTING PYTHON SIDECAR...";
            if (restart)
                await Sidecar.RestartAsync(ct);
            else
                await Sidecar.StartAsync(ct);

            IsEngineOnline = true;
            EngineStateText = $"ONLINE :{Sidecar.Port}";

            await RefreshHealthSilentAsync();
            await LoadGenreProfilesAsync();
            StatusBannerMessage = restart
                ? "Đã khởi động lại Python AI/DSP Sidecar thành công."
                : "STUDIO READY — Kéo thả audio vào bất kỳ đâu để phân tích & xử lý Zero-Copy.";

            _ = FullPipeline.OnEngineBecameOnlineAsync();
            _ = StemExtractor.RefreshUvrInventoryAsync();
            ClubStage.ReloadPresetLibrary();
            return true;
        }
        catch (Exception ex)
        {
            IsEngineOnline = false;
            EngineStartupError = ex.Message;
            EngineStateText = "SIDECAR ERROR";
            StatusBannerMessage = $"Lỗi Sidecar: {ex.Message}";
            return false;
        }
        finally
        {
            IsEngineStarting = false;
        }
    }

    partial void OnAnalyzerGenreLpfHzChanged(double value)
    {
        if (IsLiveMasteringPreview)
            ApplyLiveMasteringPreview();
    }

    [RelayCommand]
    private void ToggleLiveMasteringPreview()
    {
        IsLiveMasteringPreview = !IsLiveMasteringPreview;
        ApplyLiveMasteringPreview();
        StatusBannerMessage = IsLiveMasteringPreview
            ? $"RUST LIVE DSP PREVIEW ON (LPF {AnalyzerGenreLpfHz / 1000.0:F1} kHz | Sub-Mono 110 Hz | Soft-Clip < 5 ms)"
            : "RUST LIVE DSP PREVIEW OFF (Bit-Clean Passthrough)";
    }

    private void ApplyLiveMasteringPreview()
    {
        Player.ConfigureLivePreview(new FfiLiveMasteringParams
        {
            Enabled = IsLiveMasteringPreview ? 1 : 0,
            HighLpfHz = Math.Clamp(AnalyzerGenreLpfHz, 6000.0, 24000.0),
            DeharshDb = -1.6,
            MidHpfHz = 30.0,
            SideHpfHz = 110.0,
            DriveDb = 1.5,
            CeilingDb = -0.3,
            SoftClip = 1,
        });
    }

    public async Task RefreshHealthSilentAsync()
    {
        try
        {
            var h = await Api.GetHealthAsync();
            IsEngineOnline = true;
            GpuBadgeText = h.CudaAvailable ? ShortenGpuName(h.DeviceName) : "CPU";
            IgpuBadgeText = h.IgpuStatus switch
            {
                "ready" when h.IgpuMode == "headless_turbo" => "DUAL-GPU: HEADLESS TURBO",
                "ready" when h.IgpuMode == "extend_balanced" => "DUAL-GPU: EXTEND",
                "ready" => "DUAL-GPU: ON",
                "warming" => "iGPU: WARMING...",
                "recycling" => "iGPU: RECYCLING...",
                "circuit_open" => "CUDA SAFE (iGPU BYPASSED)",
                _ => h.IgpuAvailable ? "DUAL-GPU: ON" : "CUDA ONLY",
            };
            string dispInfo = string.IsNullOrWhiteSpace(h.DisplaySummary) ? "" : $"\nMàn hình: {h.DisplaySummary}";
            string reasonInfo = string.IsNullOrWhiteSpace(h.IgpuReason) ? "" : $"\nTrạng thái: {h.IgpuReason}";
            IgpuTooltip = $"Click để làm tươi / kích hoạt lại Intel UHD iGPU{dispInfo}{reasonInfo}";
            VramBadgeText = h.CudaAvailable
                ? $"{h.VramAllocatedMb:F0} / {h.VramTotalMb:F0} MB"
                : "N/A";
            EngineConsole.UpdateHealth(h);
        }
        catch
        {
            if (!Sidecar.IsRunning)
            {
                IsEngineOnline = false;
                EngineStateText = "OFFLINE";
            }
        }
    }

    public async Task LoadGenreProfilesAsync()
    {
        var resp = await Api.GetGenreProfilesAsync();
        GenreProfiles.Clear();
        foreach (var p in resp.Profiles)
            GenreProfiles.Add(p);

        FullPipeline.SetGenreProfiles(resp.Profiles, resp.DefaultGenre);
        HybridFusion.SetGenreProfiles(resp.Profiles, resp.DefaultGenre);
        StandaloneMaster.SetGenreProfiles(resp.Profiles, resp.DefaultGenre);
    }

    public void UpdateAnalyzerMarkers(double? inputCutoffHz = null, double? genreLpfHz = null)
    {
        if (inputCutoffHz.HasValue && inputCutoffHz.Value > 1000)
            AnalyzerInputCutoffHz = inputCutoffHz.Value;
        if (genreLpfHz.HasValue && genreLpfHz.Value > 10000)
            AnalyzerGenreLpfHz = genreLpfHz.Value;
    }

    public void LoadComparisonTracks(
        string? trackA = null,
        string? trackB = null,
        string? trackC = null,
        AudioSlot? autoSelect = null,
        IReadOnlyList<float>? peaks = null)
    {
        Player.SetTracks(trackA, trackB, trackC, autoSelect);
        if (peaks is not null && peaks.Count > 0)
            WaveformPeaks = peaks;
        SyncPlayerUiState();
        RefreshActiveStereoWaveform();
    }

    public async Task HandleGlobalFileDropAsync(string path)
    {
        if (IsTabTestLab)
            await TestLab.LoadTestFileAsync(path);
        else if (IsTabSamples)
            StemExtractor.SetInputFile(path);
        else if (IsTabClubStage)
            await ClubStage.LoadSlotFileAndScanAsync(path, !Player.HasTrackA ? AudioSlot.OriginalA : AudioSlot.MasterC);
        else
            await FullPipeline.LoadAndInspectFileAsync(path);
    }

    public void SeekFromControl(double ratio)
    {
        Player.SeekRatio(ratio);
        PlaybackProgress = Player.ProgressRatio;
        CurrentTimecode = FormatTimecode(Player.CurrentTime);
    }

    public void ResetMeterClip()
    {
        Player.ResetClip();
        Loopback.ResetClipAndIntegrated();
    }

    public void ResetSpectrumPeakHold()
    {
        Player.ResetPeakHold();
        Loopback.ResetPeakHold();
    }

    public void ConfigureAnalyzers(int fftSize, float tiltDbPerOct, float floorDb, int octaveSmoothMode = 2, float temporalSmooth = 0.55f)
    {
        Player.ConfigureAnalyzer(fftSize, tiltDbPerOct, floorDb, octaveSmoothMode, temporalSmooth);
        Loopback.Configure(fftSize, tiltDbPerOct, floorDb, octaveSmoothMode, temporalSmooth);
    }

    [RelayCommand]
    private void SelectTab(string tabIndexStr)
    {
        if (int.TryParse(tabIndexStr, out int idx))
            SelectedTabIndex = idx;
    }

    [RelayCommand]
    private void ToggleMiniBarMode()
    {
        if (IsMiniBarMode)
            ExitMiniBarMode();
        else
            EnterMiniBarMode();
    }

    [RelayCommand]
    private void EnterMiniBarMode()
    {
        if (MiniBar.AutoEnableLoopbackIfIdle &&
            !Loopback.IsCapturing &&
            !Player.IsPlaying &&
            !Player.HasTrackA &&
            !Player.HasTrackB &&
            !Player.HasTrackC)
        {
            TestLab.SelectLiveSystemAudioCommand.Execute(null);
        }

        IsMiniBarMode = true;
        MiniBarModeRequested?.Invoke(true);
    }

    [RelayCommand]
    private void ExitMiniBarMode()
    {
        IsMiniBarMode = false;
        MiniBarModeRequested?.Invoke(false);
    }

    [RelayCommand]
    private void TogglePlayPause()
    {
        if (TestLab.IsLiveSystemAudio && Loopback.IsCapturing)
        {
            TestLab.IsFrozen = !TestLab.IsFrozen;
            IsPlaying = !TestLab.IsFrozen;
            return;
        }
        Player.TogglePlayPause();
        SyncPlayerUiState();
    }

    [RelayCommand]
    private void StopPlayback()
    {
        if (TestLab.IsLiveSystemAudio && Loopback.IsCapturing)
        {
            ResetMeterClip();
            Loopback.ResetClock();
            CurrentTimecode = FormatTimecode(TimeSpan.Zero);
            ActiveBpmLcd = "--.-";
            return;
        }
        Player.Stop();
        SyncPlayerUiState();
    }

    [RelayCommand]
    private void SwitchAudioSlot(string slotName)
    {
        AudioSlot slot = slotName switch
        {
            "B" => AudioSlot.Vexal48kB,
            "C" => AudioSlot.MasterC,
            _ => AudioSlot.OriginalA,
        };
        Player.SwitchSlot(slot);
        SyncPlayerUiState();
        RefreshActiveStereoWaveform();
    }

    private void RefreshActiveStereoWaveform()
    {
        string? path = Player.ActiveTrackPath;
        if (string.IsNullOrWhiteSpace(path))
            return;

        if (_stereoWaveCache.TryGetValue(path, out var cached))
        {
            StereoWaveform = cached;
            return;
        }

        _stereoWaveCts?.Cancel();
        _stereoWaveCts = new CancellationTokenSource();
        var ct = _stereoWaveCts.Token;

        _ = Task.Run(async () =>
        {
            var data = await StereoWaveformAnalyzer.ComputeAsync(path, bins: 2048, ct);
            if (data is not null && !ct.IsCancellationRequested)
            {
                Dispatcher.UIThread.Post(() =>
                {
                    _stereoWaveCache[path] = data;
                    if (string.Equals(Player.ActiveTrackPath, path, StringComparison.OrdinalIgnoreCase))
                        StereoWaveform = data;
                });
            }
        }, ct);
    }

    [RelayCommand]
    private void SelectFilterMode(string modeName)
    {
        MonitorFilterMode mode = modeName switch
        {
            "10k" => MonitorFilterMode.HighPass10k,
            "16k" => MonitorFilterMode.HighPass16k,
            "octave" => MonitorFilterMode.OctaveDown16k,
            _ => MonitorFilterMode.Full,
        };
        Player.SetFilterMode(mode);
        Loopback.SetFilterMode(mode);
        SyncPlayerUiState();
    }

    public void NotifyDisplayChangedDebounced()
    {
        if (!IsEngineOnline)
            return;

        _displayChangeCts?.Cancel();
        var cts = new CancellationTokenSource();
        _displayChangeCts = cts;

        _ = Task.Run(async () =>
        {
            try
            {
                await Task.Delay(1500, cts.Token).ConfigureAwait(false);
                Dispatcher.UIThread.Post(() =>
                {
                    IgpuBadgeText = "iGPU: RECYCLING...";
                    StatusBannerMessage = "Phát hiện đổi màn hình — đang tự động làm tươi Dual-GPU OpenVINO context...";
                });
                await Api.NotifyDisplayChangedAsync(cts.Token).ConfigureAwait(false);
                await RefreshHealthSilentAsync().ConfigureAwait(false);
                Dispatcher.UIThread.Post(() =>
                {
                    StatusBannerMessage = $"Đã đồng bộ lại GPU cho cấu hình màn hình mới ({IgpuBadgeText}).";
                });
            }
            catch (OperationCanceledException)
            {
            }
            catch
            {
                await RefreshHealthSilentAsync().ConfigureAwait(false);
            }
        });
    }

    [RelayCommand]
    private async Task ResetIgpuAsync(CancellationToken ct)
    {
        if (!IsEngineOnline) return;
        IgpuBadgeText = "iGPU: RECYCLING...";
        StatusBannerMessage = "Đang khởi tạo lại Intel UHD iGPU OpenVINO worker...";
        try
        {
            await Api.ResetIgpuAsync(ct);
            await RefreshHealthSilentAsync();
            StatusBannerMessage = $"Hoàn tất làm tươi GPU: {IgpuBadgeText}";
        }
        catch (Exception ex)
        {
            StatusBannerMessage = $"Chạy an toàn trên RTX CUDA-Only ({ex.Message})";
            await RefreshHealthSilentAsync();
        }
    }

    [RelayCommand]
    private async Task ClearVramAsync(CancellationToken ct)
    {
        if (!IsEngineOnline) return;
        try
        {
            var res = await Api.ClearVramAsync(unloadCpu: false, ct);
            VramBadgeText = $"{res.VramAllocatedMb:F0} MB";
            StatusBannerMessage = "Đã giải phóng GPU VRAM an toàn (offload sang CPU RAM).";
            await RefreshHealthSilentAsync();
        }
        catch (Exception ex)
        {
            StatusBannerMessage = $"Không thể xóa VRAM: {ex.Message}";
        }
    }

    [RelayCommand]
    private void OpenOutputDirectory()
    {
        if (!string.IsNullOrWhiteSpace(Sidecar.OutputDirectory))
            DesktopHelpers.RevealInExplorer(Sidecar.OutputDirectory);
    }

    public void SyncPlayerUiState()
    {
        if (Loopback.IsCapturing)
        {
            IsPlaying = !TestLab.IsFrozen;
            HasTrackA = Player.HasTrackA;
            HasTrackB = Player.HasTrackB;
            HasTrackC = Player.HasTrackC;
            IsSlotA = Player.ActiveSlot == AudioSlot.OriginalA;
            IsSlotB = Player.ActiveSlot == AudioSlot.Vexal48kB;
            IsSlotC = Player.ActiveSlot == AudioSlot.MasterC;
            IsFilterFull = Player.FilterMode == MonitorFilterMode.Full;
            IsFilter10k = Player.FilterMode == MonitorFilterMode.HighPass10k;
            IsFilter16k = Player.FilterMode == MonitorFilterMode.HighPass16k;
            IsFilterOctaveDown = Player.FilterMode == MonitorFilterMode.OctaveDown16k;
            ActiveTrackLabel = $"LIVE  |  {Loopback.DeviceInfo}";
            CurrentTimecode = FormatTimecode(Loopback.ElapsedTime);
            return;
        }

        IsPlaying = Player.IsPlaying;
        HasTrackA = Player.HasTrackA;
        HasTrackB = Player.HasTrackB;
        HasTrackC = Player.HasTrackC;
        IsSlotA = Player.ActiveSlot == AudioSlot.OriginalA;
        IsSlotB = Player.ActiveSlot == AudioSlot.Vexal48kB;
        IsSlotC = Player.ActiveSlot == AudioSlot.MasterC;
        IsFilterFull = Player.FilterMode == MonitorFilterMode.Full;
        IsFilter10k = Player.FilterMode == MonitorFilterMode.HighPass10k;
        IsFilter16k = Player.FilterMode == MonitorFilterMode.HighPass16k;
        IsFilterOctaveDown = Player.FilterMode == MonitorFilterMode.OctaveDown16k;
        ActiveTrackLabel = Player.GetActiveTrackDisplayName();
        CurrentTimecode = FormatTimecode(Player.CurrentTime);
        TotalTimeText = DesktopHelpers.FormatTime(Player.TotalTime);
        PlaybackProgress = Player.ProgressRatio;
    }

    private static string FormatTimecode(TimeSpan ts)
        => $"{(int)ts.TotalMinutes:00}:{ts.Seconds:00}.{ts.Milliseconds:000}";

    private static string ShortenGpuName(string name)
        => name.Replace("NVIDIA GeForce ", string.Empty, StringComparison.OrdinalIgnoreCase)
               .Replace(" Laptop GPU", " Laptop", StringComparison.OrdinalIgnoreCase);

    private int _disposedFlag;

    public void DisposeSync()
    {
        if (Interlocked.Exchange(ref _disposedFlag, 1) != 0)
            return;
        try { _playbackTimer.Stop(); } catch { }
        try { _healthTimer.Stop(); } catch { }
        try { _stereoWaveCts?.Cancel(); } catch { }
        try { _displayChangeCts?.Cancel(); } catch { }
        try { AudioRouting.Dispose(); } catch { }
        try { Loopback.Dispose(); } catch { }
        try { StemExtractor.Dispose(); } catch { }
        try { Player.Dispose(); } catch { }
        try { Api.Dispose(); } catch { }
        try { Sidecar.ShutdownSync(); } catch { }
    }

    public ValueTask DisposeAsync()
    {
        DisposeSync();
        return ValueTask.CompletedTask;
    }
}

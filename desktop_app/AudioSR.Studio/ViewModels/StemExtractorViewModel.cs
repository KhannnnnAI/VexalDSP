using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Avalonia.Media;
using Avalonia.Threading;
using AudioSR.Studio.Interop;
using AudioSR.Studio.Models;
using AudioSR.Studio.Services;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;

namespace AudioSR.Studio.ViewModels;

public sealed partial class StemLaneViewModel : ObservableObject
{
    private readonly Action<StemLaneViewModel> _onStateChanged;
    private readonly Func<StemLaneViewModel, Task> _onExportStem;
    private readonly Func<StemLaneViewModel, Task> _onSendToMastering;
    private readonly Action<StemLaneViewModel> _onSelectSliceTarget;

    public int Index { get; }
    public string Id { get; }
    public string Name { get; }
    public string AccentHex { get; }
    public IBrush AccentBrush { get; }

    [ObservableProperty] private string _filePath = string.Empty;
    [ObservableProperty] private bool _isActive = true;
    [ObservableProperty] private bool _isSolo;
    [ObservableProperty] private double _gainDb;
    [ObservableProperty] private double _pan;
    [ObservableProperty] private double _livePeakLevel;
    [ObservableProperty] private string _metricsText = "-- dB";
    [ObservableProperty] private IReadOnlyList<float>? _peaks;
    [ObservableProperty] private bool _isSliceTarget;

    public string GainLabel => GainDb <= -59.5 ? "-∞ dB" : $"{GainDb:+0.0;-0.0;0.0} dB";

    public StemLaneViewModel(
        int index,
        string id,
        string name,
        string accentHex,
        Action<StemLaneViewModel> onStateChanged,
        Func<StemLaneViewModel, Task> onExportStem,
        Func<StemLaneViewModel, Task> onSendToMastering,
        Action<StemLaneViewModel> onSelectSliceTarget)
    {
        Index = index;
        Id = id;
        Name = name;
        AccentHex = accentHex;
        AccentBrush = SolidColorBrush.Parse(accentHex);
        _onStateChanged = onStateChanged;
        _onExportStem = onExportStem;
        _onSendToMastering = onSendToMastering;
        _onSelectSliceTarget = onSelectSliceTarget;
    }

    partial void OnIsActiveChanged(bool value) => _onStateChanged(this);
    partial void OnIsSoloChanged(bool value) => _onStateChanged(this);
    partial void OnGainDbChanged(double value)
    {
        OnPropertyChanged(nameof(GainLabel));
        _onStateChanged(this);
    }
    partial void OnPanChanged(double value) => _onStateChanged(this);

    [RelayCommand] private void ResetGain() { GainDb = 0.0; Pan = 0.0; }
    [RelayCommand] private Task ExportStemAsync() => _onExportStem(this);
    [RelayCommand] private Task SendToMasteringAsync() => _onSendToMastering(this);
    [RelayCommand] private void SelectAsSliceTarget() => _onSelectSliceTarget(this);
}

public sealed partial class SampleSlicePadViewModel : ObservableObject
{
    private readonly Action<SampleSlicePadViewModel> _onAudition;
    private readonly Func<SampleSlicePadViewModel, Task> _onExport;

    public int Index { get; }
    public string Label { get; }
    public double StartSec { get; }
    public double EndSec { get; }
    public double DurationMs { get; }
    public double PeakDb { get; }
    public double RmsDb { get; }

    [ObservableProperty] private bool _isSelected = true;

    public string TimeRangeText => $"{StartSec:F2}s – {EndSec:F2}s ({DurationMs:F0} ms)";
    public string MetricsText => $"PK {PeakDb:F1} dB • RMS {RmsDb:F1} dB";

    public SampleSlicePadViewModel(
        DetectedSampleSlice dto,
        Action<SampleSlicePadViewModel> onAudition,
        Func<SampleSlicePadViewModel, Task> onExport)
    {
        Index = dto.Index;
        Label = dto.Label;
        StartSec = dto.StartSec;
        EndSec = dto.EndSec;
        DurationMs = dto.DurationMs;
        PeakDb = dto.PeakDb;
        RmsDb = dto.RmsDb;
        _onAudition = onAudition;
        _onExport = onExport;
    }

    public DetectedSampleSlice ToDto() => new()
    {
        Index = Index,
        Label = Label,
        StartSec = StartSec,
        EndSec = EndSec,
        DurationMs = DurationMs,
        PeakDb = PeakDb,
        RmsDb = RmsDb,
    };

    [RelayCommand] private void Audition() => _onAudition(this);
    [RelayCommand] private Task ExportSingleAsync() => _onExport(this);
}

public sealed partial class StemExtractorViewModel : ObservableObject, IDisposable
{
    public MainWindowViewModel Root { get; }
    public MultiStemAudioPlayer StemPlayer { get; } = new();

    private readonly DispatcherTimer _uiTimer;
    private CancellationTokenSource? _sepCts;
    private StemSeparationResponse? _lastResponse;
    private long _lastMeterTick;
    private string? _lastExportDir;

    // Input & Model Preset
    [ObservableProperty] private string _inputFilePath = string.Empty;
    [ObservableProperty] private string _inputFileName = "Chưa chọn bài nhạc — Kéo thả WAV/FLAC/MP3 hoặc bấm LOAD TRACK";
    [ObservableProperty] private string _uvrStatusText = "Đang kiểm tra kho model UVR...";
    [ObservableProperty] private int _selectedPresetIndex;
    public IReadOnlyList<string> PresetOptions { get; } = new[]
    {
        "HTDemucs v4 — 4 Stems Fast (Vocals / Drums / Bass / Other)",
        "HQ Hybrid — MDX-HQ3 Vocal + HTDemucs Inst (4 Stems Pro)",
        "MDX-Net Inst HQ3 — 2 Stems Instant (Vocals / Instrumental)",
    };

    private static readonly string[] PresetIds = { "fast_4stem", "hq_hybrid_4stem", "vocal_2stem_hq" };

    [ObservableProperty] private bool _useProgressive = true;
    [ObservableProperty] private bool _useResidual = true;
    [ObservableProperty] private bool _isSeparating;
    [ObservableProperty] private double _separationProgress;
    [ObservableProperty] private string _separationStageText = "Sẵn sàng tách Stem & trích xuất Sample Pack bằng GPU RTX 4060.";
    [ObservableProperty] private string _errorText = string.Empty;
    [ObservableProperty] private string _exportStatusText = string.Empty;

    // Transport & Multi-Stem State
    [ObservableProperty] private bool _hasStemsLoaded;
    [ObservableProperty] private bool _isPlaying;
    [ObservableProperty] private double _playbackProgress;
    [ObservableProperty] private double _readyProgress;
    [ObservableProperty] private string _currentTimeText = "00:00.0";
    [ObservableProperty] private string _totalTimeText = "00:00.0";
    [ObservableProperty] private double _detectedBpm = 128.0;
    [ObservableProperty] private string _trackMetaSummary = "48.0 kHz • -- BPM";

    // A-B Region & Sample Slicer
    [ObservableProperty] private bool _isLoopEnabled;
    [ObservableProperty] private double _loopStartSec;
    [ObservableProperty] private double _loopEndSec = 8.0;
    [ObservableProperty] private int _sliceTargetIndex = 1; // Default Drums when 4-stem
    [ObservableProperty] private int _sliceModeIndex; // 0 = Transients, 1 = BPM Bars
    [ObservableProperty] private double _sliceSensitivity = 0.55;
    [ObservableProperty] private int _barsPerSliceIndex = 2; // 0=1, 1=2, 2=4, 3=8
    [ObservableProperty] private int _exportFormatIndex; // 0=WAV 24-bit, 1=WAV 32-bit Float, 2=FLAC 24-bit
    [ObservableProperty] private bool _normalizeExport = true;
    [ObservableProperty] private bool _isSlicing;
    [ObservableProperty] private bool _isExporting;

    public IReadOnlyList<string> SliceModeOptions { get; } = new[]
    {
        "Auto Transients (One-Shot Hits)",
        "BPM Bar Grid (Synced Loops)",
    };
    public IReadOnlyList<string> BarsPerSliceOptions { get; } = new[] { "1 Bar", "2 Bars", "4 Bars", "8 Bars" };
    public IReadOnlyList<string> ExportFormatOptions { get; } = new[] { "WAV 24-bit", "WAV 32-bit Float", "FLAC 24-bit" };
    private static readonly string[] ExportFormatKeys = { "wav24", "wav32f", "flac" };
    private static readonly int[] BarsPerSliceValues = { 1, 2, 4, 8 };

    public ObservableCollection<StemLaneViewModel> Stems { get; } = new();
    public ObservableCollection<SampleSlicePadViewModel> DetectedSlices { get; } = new();

    public bool IsTransientMode => SliceModeIndex == 0;
    public bool IsBarMode => SliceModeIndex == 1;
    public bool HasSlices => DetectedSlices.Count > 0;
    public bool HasExportDir => !string.IsNullOrWhiteSpace(_lastExportDir) && Directory.Exists(_lastExportDir);
    public string LoopRangeText => $"A: {LoopStartSec:F2}s  →  B: {LoopEndSec:F2}s  ({Math.Max(0, LoopEndSec - LoopStartSec):F2}s)";

    public StemExtractorViewModel(MainWindowViewModel root)
    {
        Root = root;
        StemPlayer.MetersUpdated += OnStemMetersUpdated;
        StemPlayer.PlaybackStateChanged += () => Dispatcher.UIThread.Post(SyncTransportUi);

        _uiTimer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(40) };
        _uiTimer.Tick += (_, _) => SyncTransportUi();
        _uiTimer.Start();
    }

    public async Task RefreshUvrInventoryAsync()
    {
        try
        {
            var inv = await Root.Api.GetStemModelsAsync();
            int avail = inv.Models.Count(m => m.Available);
            string gpu = inv.CudaAvailable ? $"{inv.DeviceName} (CUDA + {(inv.OnnxCuda ? "ONNX-GPU" : "ONNX-CPU")})" : "CPU";
            UvrStatusText = $"UVR Models: {avail} sẵn sàng • {gpu}";
        }
        catch (Exception ex)
        {
            UvrStatusText = $"UVR Models chưa kết nối: {ex.Message}";
        }
    }

    private unsafe void OnStemMetersUpdated(FfiStemMixerMeters meters)
    {
        long now = Environment.TickCount64;
        if (now - _lastMeterTick < 33) return;
        _lastMeterTick = now;

        int n = Math.Min(Stems.Count, 8);
        var vals = new double[n];
        for (int i = 0; i < n; i++)
            vals[i] = Math.Clamp(MathF.Max(meters.PeakL[i], meters.PeakR[i]), 0f, 1f);

        Dispatcher.UIThread.Post(() =>
        {
            for (int i = 0; i < vals.Length && i < Stems.Count; i++)
                Stems[i].LivePeakLevel = vals[i];
        }, DispatcherPriority.Background);
    }

    private void SyncTransportUi()
    {
        IsPlaying = StemPlayer.IsPlaying;
        HasStemsLoaded = StemPlayer.IsLoaded;
        PlaybackProgress = StemPlayer.ProgressRatio;
        ReadyProgress = StemPlayer.ReadyRatio;
        CurrentTimeText = FormatSec(StemPlayer.CurrentTime.TotalSeconds);
        TotalTimeText = FormatSec(StemPlayer.TotalTime.TotalSeconds);
        if (!IsPlaying)
        {
            foreach (var s in Stems)
                if (s.LivePeakLevel > 0.001) s.LivePeakLevel *= 0.7;
        }
    }

    partial void OnSliceModeIndexChanged(int value)
    {
        OnPropertyChanged(nameof(IsTransientMode));
        OnPropertyChanged(nameof(IsBarMode));
    }

    partial void OnUseResidualChanged(bool value) => StemPlayer.SetResidualMode(value ? 1 : 0);
    partial void OnIsLoopEnabledChanged(bool value) => StemPlayer.SetLoop(value, LoopStartSec, LoopEndSec);

    partial void OnLoopStartSecChanged(double value)
    {
        OnPropertyChanged(nameof(LoopRangeText));
        if (IsLoopEnabled) StemPlayer.SetLoop(true, LoopStartSec, LoopEndSec);
    }

    partial void OnLoopEndSecChanged(double value)
    {
        OnPropertyChanged(nameof(LoopRangeText));
        if (IsLoopEnabled) StemPlayer.SetLoop(true, LoopStartSec, LoopEndSec);
    }

    public void SetInputFile(string path)
    {
        if (string.IsNullOrWhiteSpace(path) || !File.Exists(path)) return;
        InputFilePath = Path.GetFullPath(path);
        InputFileName = Path.GetFileName(InputFilePath);
        ErrorText = string.Empty;
        SeparationStageText = $"Đã nạp: {InputFileName} — Bấm EXTRACT STEMS để tách bằng model UVR.";
    }

    [RelayCommand]
    private void UseCurrentStudioTrack()
    {
        string? p = Root.Player.ActiveTrackPath ?? Root.Player.TrackAPath;
        if (!string.IsNullOrWhiteSpace(p) && File.Exists(p))
            SetInputFile(p);
        else
            ErrorText = "Chưa có bài nhạc nào đang nạp trong AudioSR Studio.";
    }

    [RelayCommand]
    private async Task ExtractStemsAsync()
    {
        if (IsSeparating) return;
        if (string.IsNullOrWhiteSpace(InputFilePath) || !File.Exists(InputFilePath))
        {
            ErrorText = "Hãy chọn hoặc kéo thả một file âm thanh (WAV/FLAC/MP3) trước khi tách.";
            return;
        }

        ErrorText = string.Empty;
        ExportStatusText = string.Empty;
        IsSeparating = true;
        SeparationProgress = 0.02;
        SeparationStageText = "Đang khởi động GPU tách Stem (UVR Models)...";

        // Pause main studio player & loopback so only Stem Player plays
        if (Root.Player.IsPlaying) Root.Player.TogglePlayPause();
        if (Root.Loopback.IsCapturing) Root.Loopback.Stop();

        _sepCts?.Cancel();
        _sepCts = new CancellationTokenSource();
        var ct = _sepCts.Token;

        try
        {
            if (!Root.IsEngineOnline && !await Root.WaitForEngineReadyAsync(ct))
            {
                ErrorText = "Python GPU Sidecar chưa sẵn sàng.";
                return;
            }

            string presetId = PresetIds[Math.Clamp(SelectedPresetIndex, 0, PresetIds.Length - 1)];
            string jobId = Guid.NewGuid().ToString("N")[..12];
            string[] expectedIds = presetId == "vocal_2stem_hq"
                ? new[] { "vocals", "instrumental" }
                : new[] { "vocals", "drums", "bass", "other" };

            bool progressiveSessionStarted = false;
            DetectedSlices.Clear();
            OnPropertyChanged(nameof(HasSlices));

            // Pre-populate lanes so user can already see & prepare Mute/Solo during chunk streaming!
            RebuildStemLanes(expectedIds, null);

            var wsTask = Root.Api.ListenStemProgressWebSocketAsync(jobId, ev =>
            {
                Dispatcher.UIThread.Post(() =>
                {
                    SeparationProgress = Math.Clamp(ev.Progress, 0.0, 1.0);
                    if (!string.IsNullOrWhiteSpace(ev.Message))
                        SeparationStageText = ev.Message;

                    if (ev.Type == "chunk_ready" && ev.ChunkStems is not null)
                    {
                        if (!progressiveSessionStarted)
                        {
                            progressiveSessionStarted = true;
                            StemPlayer.BeginProgressiveSession(
                                ev.SampleRate > 0 ? ev.SampleRate : 48000,
                                ev.TotalDurationSec > 0 ? ev.TotalDurationSec : 180.0,
                                expectedIds,
                                Root.Player.Routing);
                            StemPlayer.SetResidualMode(UseResidual ? 1 : 0);
                            PushAllLaneStates();
                        }

                        var chunkMap = ev.ChunkStems;
                        var resChunk = ev.ChunkResidual;
                        bool firstChunk = ev.ChunkIndex == 0;
                        _ = Task.Run(() =>
                        {
                            StemPlayer.AppendChunkFiles(chunkMap, resChunk);
                            if (firstChunk)
                                StemPlayer.Play();
                        });
                    }
                });
            }, ct);

            var req = new LocalStemSeparateRequest
            {
                FilePath = InputFilePath,
                Preset = presetId,
                JobId = jobId,
                Progressive = UseProgressive,
                ChunkSec = 10.0,
                UseResidual = UseResidual,
                Shifts = 0,
            };

            var res = await Root.Api.SeparateStemsLocalAsync(req, ct);
            _lastResponse = res;
            DetectedBpm = res.Bpm > 40 ? res.Bpm : 128.0;
            TrackMetaSummary = $"{res.SampleRate / 1000.0:F1} kHz • {DetectedBpm:F1} BPM • {res.ElapsedSec:F1}s GPU";

            // Default A-B region to 4 bars from start
            double fourBarsSec = (60.0 / Math.Max(40.0, DetectedBpm)) * 16.0;
            LoopStartSec = 0.0;
            LoopEndSec = Math.Min(res.DurationSec, Math.Max(2.0, fourBarsSec));

            RebuildStemLanes(res.Stems.Select(s => s.Id).ToArray(), res.Stems);
            await StemPlayer.LoadFinalStemsAsync(res, Root.Player.Routing, autoPlay: !progressiveSessionStarted);
            StemPlayer.SetResidualMode(UseResidual ? 1 : 0);
            PushAllLaneStates();

            SeparationProgress = 1.0;
            SeparationStageText = $"Hoàn tất tách {res.Stems.Count} stems trong {res.ElapsedSec:F2}s — Bật/tắt 0 ms & cắt Sample sẵn sàng!";
            Root.StatusBannerMessage = $"SAMPLES: Đã tách {res.Stems.Count} stems cho {InputFileName} ({res.ElapsedSec:F2}s GPU).";

            try { await wsTask; } catch { }
        }
        catch (OperationCanceledException)
        {
            SeparationStageText = "Đã hủy tác vụ tách stem.";
        }
        catch (Exception ex)
        {
            ErrorText = $"Lỗi tách stem: {ex.Message}";
            SeparationStageText = "Tách stem thất bại.";
        }
        finally
        {
            IsSeparating = false;
        }
    }

    private void RebuildStemLanes(string[] stemIds, List<StemFileInfo>? infos)
    {
        // Preserve active/solo states if same lane count
        var prev = Stems.ToDictionary(s => s.Id, s => (s.IsActive, s.IsSolo, s.GainDb, s.Pan));
        Stems.Clear();

        for (int i = 0; i < stemIds.Length; i++)
        {
            string id = stemIds[i];
            var info = infos?.FirstOrDefault(x => string.Equals(x.Id, id, StringComparison.OrdinalIgnoreCase));
            (string displayName, string accent) = id.ToLowerInvariant() switch
            {
                "vocals" => ("VOCALS", "#EC4899"),
                "drums" => ("DRUMS", "#F59E0B"),
                "bass" => ("BASS", "#06B6D4"),
                "other" => ("OTHER / SYNTH", "#10B981"),
                "instrumental" => ("INSTRUMENTAL", "#38BDF8"),
                _ => (id.ToUpperInvariant(), "#A855F7"),
            };

            var lane = new StemLaneViewModel(
                i,
                id,
                displayName,
                accent,
                OnLaneStateChanged,
                ExportSingleFullStemAsync,
                SendLaneToMasteringAsync,
                SelectLaneAsSliceTarget);

            if (prev.TryGetValue(id, out var st))
            {
                lane.IsActive = st.IsActive;
                lane.IsSolo = st.IsSolo;
                lane.GainDb = st.GainDb;
                lane.Pan = st.Pan;
            }
            if (info is not null)
            {
                lane.FilePath = info.Path;
                lane.MetricsText = $"PK {info.PeakDb:F1} dB • RMS {info.RmsDb:F1} dB";
                lane.Peaks = info.Peaks;
            }
            Stems.Add(lane);
        }

        int defaultTarget = Stems.Count > 1 ? 1 : 0;
        if (SliceTargetIndex < 0 || SliceTargetIndex >= Stems.Count)
            SliceTargetIndex = defaultTarget;
        UpdateSliceTargetHighlights();
    }

    private void OnLaneStateChanged(StemLaneViewModel lane)
    {
        StemPlayer.SetChannelState(
            lane.Index,
            muted: !lane.IsActive,
            solo: lane.IsSolo,
            kill: false,
            gainDb: (float)lane.GainDb,
            pan: (float)lane.Pan);
    }

    private void PushAllLaneStates()
    {
        foreach (var lane in Stems)
            OnLaneStateChanged(lane);
    }

    private void SelectLaneAsSliceTarget(StemLaneViewModel lane)
    {
        SliceTargetIndex = lane.Index;
        UpdateSliceTargetHighlights();
    }

    private void UpdateSliceTargetHighlights()
    {
        for (int i = 0; i < Stems.Count; i++)
            Stems[i].IsSliceTarget = i == SliceTargetIndex;
    }

    [RelayCommand]
    private void TogglePlayPause()
    {
        if (Root.Player.IsPlaying) Root.Player.TogglePlayPause();
        StemPlayer.TogglePlayPause();
    }

    [RelayCommand]
    private void StopPlayback() => StemPlayer.Stop();

    public void SeekFromTimeline(double ratio) => StemPlayer.SeekRatio(ratio);

    [RelayCommand]
    private void ResetAllStems()
    {
        foreach (var lane in Stems)
        {
            lane.IsActive = true;
            lane.IsSolo = false;
            lane.GainDb = 0.0;
            lane.Pan = 0.0;
        }
    }

    [RelayCommand]
    private void SetLoopA()
    {
        double cur = StemPlayer.CurrentTime.TotalSeconds;
        LoopStartSec = Math.Round(cur, 2);
        if (LoopEndSec <= LoopStartSec + 0.25)
            LoopEndSec = Math.Round(Math.Min(StemPlayer.TotalTime.TotalSeconds, LoopStartSec + 4.0), 2);
    }

    [RelayCommand]
    private void SetLoopB()
    {
        double cur = StemPlayer.CurrentTime.TotalSeconds;
        if (cur > LoopStartSec + 0.15)
            LoopEndSec = Math.Round(cur, 2);
    }

    [RelayCommand]
    private void SnapLoopBars(string barsStr)
    {
        if (!int.TryParse(barsStr, out int bars) || bars <= 0) return;
        double barSec = (60.0 / Math.Max(40.0, DetectedBpm)) * 4.0;
        double start = Math.Round(StemPlayer.CurrentTime.TotalSeconds, 2);
        double end = Math.Min(StemPlayer.TotalTime.TotalSeconds, start + barSec * bars);
        if (end <= start + 0.2) start = 0.0;
        LoopStartSec = Math.Round(start, 2);
        LoopEndSec = Math.Round(Math.Min(StemPlayer.TotalTime.TotalSeconds, start + barSec * bars), 2);
        IsLoopEnabled = true;
    }

    [RelayCommand]
    private async Task DetectSlicesAsync()
    {
        if (IsSlicing || Stems.Count == 0) return;
        int idx = Math.Clamp(SliceTargetIndex, 0, Stems.Count - 1);
        var lane = Stems[idx];
        if (string.IsNullOrWhiteSpace(lane.FilePath) || !File.Exists(lane.FilePath))
        {
            ErrorText = "Hãy chờ quá trình tách stem hoàn tất trước khi Auto-Slice.";
            return;
        }

        ErrorText = string.Empty;
        IsSlicing = true;
        try
        {
            int bars = BarsPerSliceValues[Math.Clamp(BarsPerSliceIndex, 0, BarsPerSliceValues.Length - 1)];
            var req = new DetectSlicesRequest
            {
                StemPath = lane.FilePath,
                Mode = IsBarMode ? "bars" : "transients",
                Sensitivity = SliceSensitivity,
                MinSliceMs = 130.0,
                MaxSlices = 32,
                Bpm = DetectedBpm,
                BarsPerSlice = bars,
                StartSec = IsLoopEnabled ? LoopStartSec : 0.0,
                EndSec = IsLoopEnabled ? LoopEndSec : 0.0,
            };

            var resp = await Root.Api.DetectSlicesAsync(req);
            DetectedSlices.Clear();
            foreach (var s in resp.Slices)
            {
                DetectedSlices.Add(new SampleSlicePadViewModel(
                    s,
                    AuditionSlicePad,
                    ExportSingleSlicePadAsync));
            }
            OnPropertyChanged(nameof(HasSlices));
            ExportStatusText = $"Đã tìm thấy {DetectedSlices.Count} sample slices trên stem {lane.Name} — Click pad để nghe thử tức thì!";
        }
        catch (Exception ex)
        {
            ErrorText = $"Lỗi dò slice: {ex.Message}";
        }
        finally
        {
            IsSlicing = false;
        }
    }

    private void AuditionSlicePad(SampleSlicePadViewModel pad)
    {
        if (Root.Player.IsPlaying) Root.Player.TogglePlayPause();
        int idx = Math.Clamp(SliceTargetIndex, 0, Math.Max(0, Stems.Count - 1));
        StemPlayer.AuditionSlice(idx, pad.StartSec, pad.EndSec);
    }

    private async Task ExportSingleSlicePadAsync(SampleSlicePadViewModel pad)
    {
        await ExportSliceListAsync(new List<DetectedSampleSlice> { pad.ToDto() }, useCurrentMix: false);
    }

    [RelayCommand]
    private async Task ExportSelectedSlicesAsync()
    {
        var chosen = DetectedSlices.Where(p => p.IsSelected).Select(p => p.ToDto()).ToList();
        if (chosen.Count == 0)
        {
            ErrorText = "Chưa có sample pad nào được chọn để xuất.";
            return;
        }
        await ExportSliceListAsync(chosen, useCurrentMix: false);
    }

    [RelayCommand]
    private async Task ExportAbRegionAsync()
    {
        if (_lastResponse is null || Stems.Count == 0) return;
        double start = Math.Max(0.0, LoopStartSec);
        double end = Math.Max(start + 0.2, LoopEndSec);
        var slice = new DetectedSampleSlice
        {
            Index = 1,
            Label = $"Region_{start:F1}s_{end:F1}s",
            StartSec = start,
            EndSec = end,
            DurationMs = (end - start) * 1000.0,
        };
        await ExportSliceListAsync(new List<DetectedSampleSlice> { slice }, useCurrentMix: true);
    }

    [RelayCommand]
    private async Task ExportLiveMixAsync()
    {
        if (_lastResponse is null || Stems.Count == 0) return;
        var full = new DetectedSampleSlice
        {
            Index = 1,
            Label = "CustomStemMix",
            StartSec = 0.0,
            EndSec = _lastResponse.DurationSec,
            DurationMs = _lastResponse.DurationSec * 1000.0,
        };
        await ExportSliceListAsync(new List<DetectedSampleSlice> { full }, useCurrentMix: true);
    }

    private async Task ExportSingleFullStemAsync(StemLaneViewModel lane)
    {
        if (_lastResponse is null || string.IsNullOrWhiteSpace(lane.FilePath)) return;
        int prev = SliceTargetIndex;
        SliceTargetIndex = lane.Index;
        var full = new DetectedSampleSlice
        {
            Index = 1,
            Label = "FullStem",
            StartSec = 0.0,
            EndSec = _lastResponse.DurationSec,
            DurationMs = _lastResponse.DurationSec * 1000.0,
        };
        await ExportSliceListAsync(new List<DetectedSampleSlice> { full }, useCurrentMix: false);
        SliceTargetIndex = prev;
    }

    private async Task ExportSliceListAsync(List<DetectedSampleSlice> slices, bool useCurrentMix)
    {
        if (IsExporting || _lastResponse is null || Stems.Count == 0) return;
        ErrorText = string.Empty;
        IsExporting = true;
        try
        {
            var paths = new List<string>();
            var gains = new List<double>();
            string label;
            string? resPath = null;
            double resGain = 0.0;

            if (useCurrentMix)
            {
                bool anySolo = Stems.Any(s => s.IsSolo);
                var activeNames = new List<string>();
                double linSum = 0.0;
                foreach (var s in Stems)
                {
                    bool on = anySolo ? (s.IsSolo && s.IsActive) : s.IsActive;
                    if (!on || string.IsNullOrWhiteSpace(s.FilePath)) continue;
                    paths.Add(s.FilePath);
                    gains.Add(s.GainDb);
                    activeNames.Add(s.Id);
                    linSum += Math.Min(1.0, Math.Pow(10.0, s.GainDb / 20.0));
                }
                if (paths.Count == 0)
                {
                    ErrorText = "Không có stem nào đang bật để xuất Mix.";
                    return;
                }
                label = string.Join("_", activeNames);
                if (UseResidual && !string.IsNullOrWhiteSpace(_lastResponse.ResidualPath))
                {
                    resPath = _lastResponse.ResidualPath;
                    resGain = Math.Clamp(linSum / Stems.Count, 0.0, 1.0);
                }
            }
            else
            {
                int idx = Math.Clamp(SliceTargetIndex, 0, Stems.Count - 1);
                var lane = Stems[idx];
                if (string.IsNullOrWhiteSpace(lane.FilePath)) return;
                paths.Add(lane.FilePath);
                gains.Add(0.0);
                label = lane.Id;
            }

            string fmtKey = ExportFormatKeys[Math.Clamp(ExportFormatIndex, 0, ExportFormatKeys.Length - 1)];
            var req = new ExportSamplesRequest
            {
                SourceName = Path.GetFileNameWithoutExtension(InputFilePath),
                StemLabel = label,
                StemPaths = paths,
                StemGainsDb = gains,
                ResidualPath = resPath,
                ResidualGain = resGain,
                Slices = slices,
                Format = fmtKey,
                FadeMs = 3.0,
                NormalizePeakDb = NormalizeExport ? -0.5 : null,
                Bpm = DetectedBpm,
            };

            var resp = await Root.Api.ExportSamplesAsync(req);
            _lastExportDir = resp.OutputDir;
            OnPropertyChanged(nameof(HasExportDir));
            ExportStatusText = $"Đã xuất {resp.Count} sample ({fmtKey.ToUpperInvariant()}) → {resp.OutputDir}";
            Root.StatusBannerMessage = ExportStatusText;
        }
        catch (Exception ex)
        {
            ErrorText = $"Lỗi xuất sample: {ex.Message}";
        }
        finally
        {
            IsExporting = false;
        }
    }

    [RelayCommand]
    private void OpenExportFolder()
    {
        if (HasExportDir && _lastExportDir is not null)
            DesktopHelpers.RevealInExplorer(_lastExportDir);
    }

    private async Task SendLaneToMasteringAsync(StemLaneViewModel lane)
    {
        if (string.IsNullOrWhiteSpace(lane.FilePath) || !File.Exists(lane.FilePath)) return;
        StemPlayer.Pause();
        Root.SelectedTabIndex = 0; // MASTERING tab
        await Root.FullPipeline.LoadAndInspectFileAsync(lane.FilePath);
        Root.StatusBannerMessage = $"Đã chuyển stem [{lane.Name}] sang tab MASTERING / AudioSR để phục hồi tần số cao 48 kHz!";
    }

    private static string FormatSec(double sec)
    {
        var ts = TimeSpan.FromSeconds(Math.Max(0.0, sec));
        return $"{(int)ts.TotalMinutes:00}:{ts.Seconds:00}.{ts.Milliseconds / 100}";
    }

    public void Dispose()
    {
        try { _uiTimer.Stop(); } catch { }
        try { _sepCts?.Cancel(); } catch { }
        try { StemPlayer.Dispose(); } catch { }
    }
}

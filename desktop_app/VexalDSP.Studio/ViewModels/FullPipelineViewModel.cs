using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Avalonia.Threading;
using VexalDSP.Studio.Models;
using VexalDSP.Studio.Services;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;

namespace VexalDSP.Studio.ViewModels;

public sealed partial class FullPipelineViewModel : ObservableObject
{
    private const string DefaultIdleStage = "IDLE — Sẵn sàng chạy Dual-GPU VexalDSP + Studio Mastering";
    public MainWindowViewModel Root { get; }
    private bool _suppressLpfManualFlag;
    private CancellationTokenSource? _inspectCts;

    public FullPipelineViewModel(MainWindowViewModel root)
    {
        Root = root;
    }

    // Hero Stage & Right Deck Sub-Tabs
    [ObservableProperty] private int _stageViewMode; // 0=Split, 1=RTA, 2=Waveform
    [ObservableProperty] private int _rightDeckTab;  // 0=AI Progress, 1=QC Report

    public bool IsStageSplit => StageViewMode == 0;
    public bool IsStageRta => StageViewMode == 1;
    public bool IsStageWave => StageViewMode == 2;
    public bool IsDeckProgress => RightDeckTab == 0;
    public bool IsDeckQc => RightDeckTab == 1;

    partial void OnStageViewModeChanged(int value)
    {
        OnPropertyChanged(nameof(IsStageSplit));
        OnPropertyChanged(nameof(IsStageRta));
        OnPropertyChanged(nameof(IsStageWave));
    }

    partial void OnRightDeckTabChanged(int value)
    {
        OnPropertyChanged(nameof(IsDeckProgress));
        OnPropertyChanged(nameof(IsDeckQc));
    }

    [RelayCommand] private void SetStageMode(string mode) { if (int.TryParse(mode, out int m)) StageViewMode = m; }
    [RelayCommand] private void SetRightDeckTab(string tab) { if (int.TryParse(tab, out int t)) RightDeckTab = t; }

    // Input & Deep Inspection
    [ObservableProperty] private string _inputFilePath = string.Empty;
    [ObservableProperty] private string _inputFileName = "DROP AUDIO HERE";
    [ObservableProperty] private bool _hasInputFile;
    [ObservableProperty] private bool _isInspecting;
    [ObservableProperty] private bool _hasInspection;

    [ObservableProperty] private string _specSampleRate = "--";
    [ObservableProperty] private string _specBitrate = "--";
    [ObservableProperty] private string _specSpectralCeiling = "--";
    [ObservableProperty] private string _specQualityVerdict = string.Empty;
    [ObservableProperty] private string _specBpmHeadline = "-- BPM";
    [ObservableProperty] private string _specTempoDetail = "Kéo thả WAV / FLAC / MP3 / MP4 để quét tự động.";

    // Genre Preset Selector & BPM Suggestion
    public ObservableCollection<GenreCardItem> GenreCards { get; } = new();
    [ObservableProperty] private string _selectedGenreId = "melodic_techno";
    [ObservableProperty] private string _selectedGenreShort = "Melodic Techno";
    [ObservableProperty] private string _selectedGenreTelemetry = "LPF 19.5 kHz (12dB/oct) • Sub Mono <130 Hz • Club DJ -8.5 LUFS • ≤ -1.0 dBTP • 48k/24b";
    [ObservableProperty] private string _selectedMasteringStandard = "club";

    [ObservableProperty] private bool _hasGenreSuggestion;
    [ObservableProperty] private string _suggestedGenreId = string.Empty;
    [ObservableProperty] private string _suggestedGenreBannerText = string.Empty;

    // Phase 1 Settings (Bound to Rotary Knobs & Hardware Toggles)
    [ObservableProperty] private bool _enableTempoSync = true;
    [ObservableProperty] private string _targetBpmText = string.Empty;
    [ObservableProperty] private string _modelName = "basic";
    [ObservableProperty] private double _ddimSteps = 30.0;
    [ObservableProperty] private double _guidanceScale = 2.1;
    [ObservableProperty] private bool _hybridDualGpu = true;
    [ObservableProperty] private int _chunkBatchSize = 6;
    [ObservableProperty] private string _samplerType = "ddim";
    [ObservableProperty] private string _vocoderPrecision = "fp16_hybrid";

    public IReadOnlyList<string> ModelOptions { get; } = new[] { "basic", "speech" };
    public IReadOnlyList<int> BatchSizeOptions { get; } = new[] { 1, 2, 4, 6, 8 };
    public IReadOnlyList<string> SamplerOptions { get; } = new[] { "ddim", "dpmpp_2m" };
    public IReadOnlyList<string> VocoderOptions { get; } = new[] { "fp16_hybrid", "bf16_hybrid", "fp32" };

    // Phase 2 Settings
    [ObservableProperty] private bool _enableEdmMastering = true;
    [ObservableProperty] private double _targetLufs = -8.5;
    [ObservableProperty] private double _highLpfKhz = 19.5;
    [ObservableProperty] private double _genreDefaultLpfKhz = 19.5;
    [ObservableProperty] private double _genreDefaultLufs = -8.5;
    [ObservableProperty] private double _genreDefaultGuidance = 2.1;
    [ObservableProperty] private double _genreDefaultSteps = 30.0;
    [ObservableProperty] private bool _isLpfManuallyOverridden;
    [ObservableProperty] private bool _autoCrossover = true;
    [ObservableProperty] private double _crossoverFreqHz = 10000.0;
    [ObservableProperty] private int _exportFormatIndex; // 0 = 48 kHz / 24-bit WAV, 1 = 44.1 kHz / 16-bit + TPDF Dither
    [ObservableProperty] private bool _trimTrailingSilence = true;

    public IReadOnlyList<string> ExportFormatOptions { get; } = new[]
    {
        "48 kHz / 24-bit WAV (Master)",
        "44.1 kHz / 16-bit + Dither (CD)",
    };

    // Execution & Live Telemetry
    [ObservableProperty] private bool _isProcessing;
    [ObservableProperty] private string _progressStage = "IDLE — Sẵn sàng chạy Dual-GPU VexalDSP + Studio Mastering";
    [ObservableProperty] private double _overallProgressPct;
    [ObservableProperty] private int _currentDdimStep;
    [ObservableProperty] private int _totalDdimSteps = 30;
    [ObservableProperty] private string _chunkProgressText = "Chunk: 0 / 0";
    [ObservableProperty] private string _speedEtaText = "Speed: -- step/s  •  ETA: --";
    [ObservableProperty] private string _dualGpuSplitText = "RTX CUDA: 0  •  Intel iGPU: 0";
    [ObservableProperty] private string _errorMessage = string.Empty;

    // Outputs & QC DataGrid
    [ObservableProperty] private bool _hasOutput;
    [ObservableProperty] private string? _srOutputPath;
    [ObservableProperty] private string _srOutputFilename = string.Empty;
    [ObservableProperty] private string? _masterOutputPath;
    [ObservableProperty] private string _masterOutputFilename = string.Empty;
    [ObservableProperty] private string _qcSummaryTitle = "QC INSPECTOR";
    public ObservableCollection<QcMetricRow> QcRows { get; } = new();

    // Signal Chain Display Readouts
    public string ChainLpfText => $"{HighLpfKhz:F1} kHz";
    public string ChainLufsText => EnableEdmMastering ? $"{TargetLufs:F1} LUFS" : "BYPASSED";
    public string ChainCrossoverText => AutoCrossover ? "AUTO FIR" : $"{CrossoverFreqHz / 1000.0:F1} kHz";
    public string ChainAiText => $"{(int)Math.Round(DdimSteps)}st • {ModelName.ToUpperInvariant()}";
    public string ChainTempoText => EnableTempoSync ? (string.IsNullOrWhiteSpace(TargetBpmText) ? SpecBpmHeadline : $"{TargetBpmText} BPM") : "BYPASSED";

    partial void OnHighLpfKhzChanged(double value)
    {
        if (!_suppressLpfManualFlag)
            IsLpfManuallyOverridden = true;
        Root.UpdateAnalyzerMarkers(genreLpfHz: value * 1000.0);
        OnPropertyChanged(nameof(ChainLpfText));
    }

    partial void OnTargetLufsChanged(double value) => OnPropertyChanged(nameof(ChainLufsText));
    partial void OnEnableEdmMasteringChanged(bool value) => OnPropertyChanged(nameof(ChainLufsText));
    partial void OnAutoCrossoverChanged(bool value) => OnPropertyChanged(nameof(ChainCrossoverText));
    partial void OnCrossoverFreqHzChanged(double value) => OnPropertyChanged(nameof(ChainCrossoverText));
    partial void OnModelNameChanged(string value) => OnPropertyChanged(nameof(ChainAiText));
    partial void OnEnableTempoSyncChanged(bool value) => OnPropertyChanged(nameof(ChainTempoText));
    partial void OnTargetBpmTextChanged(string value) => OnPropertyChanged(nameof(ChainTempoText));

    partial void OnDdimStepsChanged(double value)
    {
        if (!IsProcessing)
            TotalDdimSteps = Math.Clamp((int)Math.Round(value), 10, 100);
        OnPropertyChanged(nameof(ChainAiText));
    }

    public void SetGenreProfiles(IReadOnlyList<GenreProfileDto> profiles, string defaultId)
    {
        GenreCards.Clear();
        foreach (var p in profiles)
            GenreCards.Add(new GenreCardItem(p, p.Id == defaultId));

        var def = profiles.FirstOrDefault(p => p.Id == defaultId) ?? profiles.FirstOrDefault();
        if (def is not null)
            ApplyGenreProfile(def);
    }

    [RelayCommand]
    private void SelectGenre(string genreId)
    {
        var card = GenreCards.FirstOrDefault(c => c.Id == genreId);
        if (card is not null)
            ApplyGenreProfile(card.Profile);
    }

    [RelayCommand]
    private void ApplySuggestedGenre()
    {
        if (!string.IsNullOrWhiteSpace(SuggestedGenreId))
            SelectGenre(SuggestedGenreId);
        HasGenreSuggestion = false;
    }

    private void ApplyGenreProfile(GenreProfileDto p)
    {
        foreach (var c in GenreCards)
            c.IsSelected = c.Id == p.Id;

        SelectedGenreId = p.Id;
        SelectedGenreShort = p.ShortName;
        SelectedGenreTelemetry = p.DspTelemetrySummary;
        SelectedMasteringStandard = string.IsNullOrWhiteSpace(p.MasteringStandard) ? "club" : p.MasteringStandard;

        GenreDefaultLpfKhz = p.HighLpfKhz;
        GenreDefaultLufs = p.TargetLufs;
        GenreDefaultGuidance = p.GuidanceScale;
        GenreDefaultSteps = p.DdimSteps;

        _suppressLpfManualFlag = true;
        HighLpfKhz = p.HighLpfKhz;
        _suppressLpfManualFlag = false;
        IsLpfManuallyOverridden = false;

        TargetLufs = p.TargetLufs;
        GuidanceScale = p.GuidanceScale;
        DdimSteps = p.DdimSteps;
        TotalDdimSteps = p.DdimSteps;
        ModelName = p.ModelName;
        Root.UpdateAnalyzerMarkers(genreLpfHz: p.HighLpfCutoff);
        Root.SyncLivePreviewFromGenre(p, SelectedMasteringStandard);
    }

    public async Task OnEngineBecameOnlineAsync()
    {
        if (ErrorMessage.Contains("Sidecar", StringComparison.OrdinalIgnoreCase))
            ErrorMessage = string.Empty;

        if (HasInputFile && !HasInspection && !IsInspecting && File.Exists(InputFilePath))
            await LoadAndInspectFileAsync(InputFilePath);
    }

    public async Task LoadAndInspectFileAsync(string path, CancellationToken ct = default)
    {
        if (string.IsNullOrWhiteSpace(path) || !File.Exists(path))
            return;

        _inspectCts?.Cancel();
        _inspectCts?.Dispose();
        _inspectCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
        var linkedCt = _inspectCts.Token;

        string fullPath = Path.GetFullPath(path);
        InputFilePath = fullPath;
        InputFileName = Path.GetFileName(fullPath);
        HasInputFile = true;
        HasInspection = false;
        ErrorMessage = string.Empty;

        Root.LoadComparisonTracks(trackA: InputFilePath, autoSelect: AudioSlot.OriginalA);

        IsInspecting = true;
        try
        {
            if (!Root.IsEngineOnline)
            {
                SpecTempoDetail = "Đang chờ Python AI Sidecar khởi động để quét thông số...";
                if (!IsProcessing)
                    ProgressStage = "Đang chờ Python AI Sidecar khởi động (tự động phân tích ngay khi sẵn sàng)...";

                bool ready = await Root.WaitForEngineReadyAsync(linkedCt);
                if (!ready || !Root.IsEngineOnline)
                {
                    ErrorMessage = string.IsNullOrWhiteSpace(Root.EngineStartupError)
                        ? "Python AI Sidecar chưa sẵn sàng. Kiểm tra tab Engine Console hoặc bấm Restart Sidecar."
                        : $"Python AI Sidecar lỗi khởi động: {Root.EngineStartupError}";
                    if (!IsProcessing)
                        ProgressStage = DefaultIdleStage;
                    return;
                }
            }

            if (!string.Equals(InputFilePath, fullPath, StringComparison.OrdinalIgnoreCase))
                return;

            if (!IsProcessing)
                ProgressStage = $"Đang quét phổ & phân tích BPM cho {InputFileName}...";

            var res = await Root.Api.InspectLocalAsync(fullPath, linkedCt);
            if (!string.Equals(InputFilePath, fullPath, StringComparison.OrdinalIgnoreCase))
                return;

            SpecSampleRate = res.Specs.SampleRateKhz;
            SpecBitrate = res.Specs.BitrateStr;
            SpecSpectralCeiling = res.Specs.TrueCeilingKhz;
            SpecQualityVerdict = res.Specs.QualityVerdict;
            SpecBpmHeadline = $"{res.Tempo.PrimaryBpm:F1} BPM";
            SpecTempoDetail = $"{res.Specs.SampleRateKhz} • {res.Specs.BitrateStr} • Ceiling {res.Specs.TrueCeilingKhz} • {res.Tempo.DriftDescription}";
            TargetBpmText = res.Tempo.TargetBpm > 0 ? $"{res.Tempo.TargetBpm:F1}" : string.Empty;
            Root.ActiveBpmLcd = res.Tempo.PrimaryBpm > 0 ? $"{res.Tempo.PrimaryBpm:F1}" : "--.-";
            HasInspection = true;
            ErrorMessage = string.Empty;
            OnPropertyChanged(nameof(ChainTempoText));

            Root.UpdateAnalyzerMarkers(inputCutoffHz: res.Specs.TrueCeilingHz, genreLpfHz: HighLpfKhz * 1000.0);
            Root.LoadComparisonTracks(trackA: fullPath, autoSelect: AudioSlot.OriginalA, peaks: res.WaveformPeaks);

            if (res.SuggestedGenre is not null && !string.IsNullOrWhiteSpace(res.SuggestedGenre.GenreId))
            {
                SuggestedGenreId = res.SuggestedGenre.GenreId;
                SuggestedGenreBannerText = $"Gợi ý theo BPM: {res.SuggestedGenre.GenreName} — {res.SuggestedGenre.Reason}";
                HasGenreSuggestion = res.SuggestedGenre.GenreId != SelectedGenreId;
            }
            else
            {
                HasGenreSuggestion = false;
            }

            if (!IsProcessing)
                ProgressStage = DefaultIdleStage;

            Root.StatusBannerMessage = $"LOADED: {InputFileName} ({res.Specs.SampleRateKhz}, Ceiling {res.Specs.TrueCeilingKhz}, {res.Tempo.PrimaryBpm:F1} BPM)";
        }
        catch (OperationCanceledException)
        {
            // Superseded by a newer file drop or cancellation
        }
        catch (Exception ex)
        {
            ErrorMessage = $"Lỗi phân tích file: {ex.Message}";
            if (!IsProcessing)
                ProgressStage = DefaultIdleStage;
        }
        finally
        {
            if (string.Equals(InputFilePath, fullPath, StringComparison.OrdinalIgnoreCase))
                IsInspecting = false;
        }
    }

    [RelayCommand(IncludeCancelCommand = true)]
    private async Task RunUpscaleAsync(CancellationToken ct)
    {
        if (!HasInputFile || !File.Exists(InputFilePath))
        {
            ErrorMessage = "Kéo thả hoặc chọn file âm thanh đầu vào trước khi Render.";
            return;
        }
        if (!Root.IsEngineOnline)
        {
            ProgressStage = "Đang chờ Python AI Sidecar sẵn sàng...";
            ErrorMessage = string.Empty;
            bool ready = await Root.WaitForEngineReadyAsync(ct);
            if (!ready || !Root.IsEngineOnline)
            {
                ErrorMessage = string.IsNullOrWhiteSpace(Root.EngineStartupError)
                    ? "Python AI Sidecar đang offline. Kiểm tra tab Engine Console để Restart."
                    : $"Python AI Sidecar lỗi khởi động: {Root.EngineStartupError}";
                ProgressStage = DefaultIdleStage;
                return;
            }
        }

        IsProcessing = true;
        RightDeckTab = 0;
        ErrorMessage = string.Empty;
        OverallProgressPct = 0;
        CurrentDdimStep = 0;
        int stepsInt = Math.Clamp((int)Math.Round(DdimSteps), 10, 100);
        TotalDdimSteps = stepsInt;
        ProgressStage = "Khởi tạo Pipeline Dual-GPU Zero-Copy...";

        string jobId = Guid.NewGuid().ToString("N")[..12];
        using var wsCts = CancellationTokenSource.CreateLinkedTokenSource(ct);

        Task wsTask = Root.Api.ListenProgressWebSocketAsync(jobId, telemetry =>
        {
            Dispatcher.UIThread.Post(() => ApplyTelemetry(telemetry));
        }, wsCts.Token);

        try
        {
            var req = new LocalUpscaleRequest
            {
                FilePath = InputFilePath,
                ModelName = ModelName,
                GuidanceScale = GuidanceScale,
                DdimSteps = stepsInt,
                EnableEdm = EnableEdmMastering,
                TargetLufs = TargetLufs,
                CrossoverFreq = CrossoverFreqHz,
                AutoCrossover = AutoCrossover,
                EnableTempoSync = EnableTempoSync,
                TargetBpm = TargetBpmText.Trim(),
                HybridDualGpu = HybridDualGpu,
                ChunkBatchSize = ChunkBatchSize,
                SamplerType = SamplerType,
                VocoderPrecision = VocoderPrecision,
                GenreProfile = SelectedGenreId,
                HighLpfCutoff = IsLpfManuallyOverridden ? HighLpfKhz * 1000.0 : null,
                MasteringStandard = SelectedMasteringStandard,
                ExportSr = ExportFormatIndex == 1 ? 44100 : 48000,
                ExportSubtype = ExportFormatIndex == 1 ? "PCM_16" : "PCM_24",
                TrimSilence = TrimTrailingSilence,
                JobId = jobId,
            };

            var res = await Root.Api.UpscaleLocalAsync(req, ct);
            wsCts.Cancel();

            SrOutputPath = res.SrFilePath;
            SrOutputFilename = res.SrFilename ?? string.Empty;
            MasterOutputPath = res.MasterFilePath;
            MasterOutputFilename = res.MasterFilename ?? string.Empty;
            HasOutput = !string.IsNullOrWhiteSpace(SrOutputPath) || !string.IsNullOrWhiteSpace(MasterOutputPath);

            OverallProgressPct = 100;
            CurrentDdimStep = TotalDdimSteps;
            ProgressStage = $"HOÀN TẤT [{SelectedGenreShort}] — Sẵn sàng so sánh A / B / C!";

            QcRows.Clear();
            if (res.QcMetrics is not null)
            {
                foreach (var row in res.QcMetrics.ToDisplayRows())
                    QcRows.Add(row);
                QcSummaryTitle = $"QC • {res.QcMetrics.GenreName ?? SelectedGenreShort} (LPF {(res.QcMetrics.TargetLpfKhz ?? HighLpfKhz):F1}k)";
            }

            AudioSlot preferredSlot = !string.IsNullOrWhiteSpace(MasterOutputPath)
                ? AudioSlot.MasterC
                : AudioSlot.Vexal48kB;
            Root.LoadComparisonTracks(
                trackA: InputFilePath,
                trackB: SrOutputPath,
                trackC: MasterOutputPath,
                autoSelect: preferredSlot,
                peaks: res.OutputPeaks.Count > 0 ? res.OutputPeaks : null);

            Root.UpdateSlotLoudnessFromRender(res.OrigIntegratedLufs, res.SrIntegratedLufs, res.MasterIntegratedLufs);
            Root.StatusBannerMessage = "RENDER COMPLETE — Đã nạp A (Orig) / B (48k SR) / C (Master) • Bật MATCH LUFS trên Topbar để A/B công bằng!";
            await Root.RefreshHealthSilentAsync();
        }
        catch (OperationCanceledException)
        {
            ProgressStage = "Đã hủy tác vụ Render.";
        }
        catch (Exception ex)
        {
            ErrorMessage = ex.Message;
            ProgressStage = $"Lỗi xử lý: {ex.Message}";
        }
        finally
        {
            wsCts.Cancel();
            try { await wsTask; } catch { }
            IsProcessing = false;
        }
    }

    private void ApplyTelemetry(ProgressTelemetryDto t)
    {
        if (!string.IsNullOrWhiteSpace(t.Stage))
            ProgressStage = t.Stage;
        OverallProgressPct = Math.Clamp(t.OverallPct, 0, 100);
        CurrentDdimStep = t.DdimStep;
        if (t.DdimTotal > 0)
            TotalDdimSteps = t.DdimTotal;
        ChunkProgressText = $"Chunk {t.ChunkIdx}/{t.ChunkTotal} (Batch ×{Math.Max(1, t.ActiveBatchSize)})";
        string etaStr = t.EtaSec.HasValue && t.EtaSec.Value > 0 ? $"{t.EtaSec.Value:F0}s" : "--";
        SpeedEtaText = $"{t.StepsPerSec:F2} step/s  •  {t.ElapsedSec:F0}s elapsed  •  ETA {etaStr}";
        DualGpuSplitText = t.HybridActive
            ? $"DUAL-GPU  •  RTX: {t.DgpuChunks} chunks  •  iGPU: {t.IgpuChunks} chunks"
            : $"RTX CUDA  •  {t.DgpuChunks} chunks";
        if (t.VramAllocatedMb > 0)
            Root.VramBadgeText = $"{t.VramAllocatedMb:F0} MB";
    }

    [RelayCommand]
    private void PlaySrOutput()
    {
        if (!string.IsNullOrWhiteSpace(SrOutputPath))
        {
            Root.LoadComparisonTracks(trackB: SrOutputPath, autoSelect: AudioSlot.Vexal48kB);
            if (!Root.Player.IsPlaying) Root.Player.TogglePlayPause();
        }
    }

    [RelayCommand]
    private void PlayMasterOutput()
    {
        if (!string.IsNullOrWhiteSpace(MasterOutputPath))
        {
            Root.LoadComparisonTracks(trackC: MasterOutputPath, autoSelect: AudioSlot.MasterC);
            if (!Root.Player.IsPlaying) Root.Player.TogglePlayPause();
        }
    }

    [RelayCommand] private void RevealSrFile() => DesktopHelpers.RevealInExplorer(SrOutputPath);
    [RelayCommand] private void RevealMasterFile() => DesktopHelpers.RevealInExplorer(MasterOutputPath);
}

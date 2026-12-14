using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Avalonia.Threading;
using VexalDSP.Studio.Models;
using VexalDSP.Studio.Services;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;

namespace VexalDSP.Studio.ViewModels;

public sealed partial class HybridFusionViewModel : ObservableObject
{
    private readonly MainWindowViewModel _root;
    private bool _suppressLpfManual;

    public HybridFusionViewModel(MainWindowViewModel root)
    {
        _root = root;
    }

    [ObservableProperty] private string _hqFilePath = string.Empty;
    [ObservableProperty] private string _hqFileName = "Chưa chọn Nguồn A (Nhạc Gốc HQ: WAV / FLAC / 320k)";
    [ObservableProperty] private string _visualFilePath = string.Empty;
    [ObservableProperty] private string _visualFileName = "Chưa chọn Nguồn B (Audio / Video MP4 có Visual SFX)";

    [ObservableProperty] private bool _isInspecting;
    [ObservableProperty] private string _previewSummary = "Chọn cả Nguồn A và Nguồn B rồi bấm 'Quét Khớp Tempo & Bắt SFX' để xem độ lệch thời gian và vùng hiệu ứng.";

    // Genre & Mastering Controls
    public ObservableCollection<GenreProfileDto> GenreProfiles { get; } = new();
    [ObservableProperty] private GenreProfileDto? _selectedGenre;
    [ObservableProperty] private double _highLpfKhz = 19.8;
    [ObservableProperty] private bool _isLpfManuallyOverridden;
    [ObservableProperty] private double _targetLufs = -5.0;
    [ObservableProperty] private bool _enableEdmMastering = true;

    // Hybrid Fusion DSP Controls
    [ObservableProperty] private double _sfxSensitivity = 0.65;
    [ObservableProperty] private double _sfxGainDb = 0.0;
    [ObservableProperty] private double _unmaskDepth = 0.18;
    [ObservableProperty] private string _subPolicy = "smart_breakdown";
    [ObservableProperty] private bool _upscaleHqIfLossy = true;
    [ObservableProperty] private bool _enableTempoSync = true;
    [ObservableProperty] private string _targetBpmText = string.Empty;
    [ObservableProperty] private int _ddimSteps = 30;
    [ObservableProperty] private double _guidanceScale = 2.1;

    public IReadOnlyList<string> SubPolicyOptions { get; } = new[] { "smart_breakdown", "always_hq", "visual_drops" };

    // Live Progress & Outputs
    [ObservableProperty] private bool _isProcessing;
    [ObservableProperty] private string _progressStage = "Sẵn sàng Hợp Nhất Đa Nguồn (Zero-Copy Local)";
    [ObservableProperty] private double _overallProgressPct;
    [ObservableProperty] private string _errorMessage = string.Empty;

    [ObservableProperty] private bool _hasOutput;
    [ObservableProperty] private string? _stemSfxPath;
    [ObservableProperty] private string? _hybridSrPath;
    [ObservableProperty] private string? _masterPath;
    [ObservableProperty] private string? _videoMasterPath;
    public ObservableCollection<QcMetricRow> QcRows { get; } = new();

    public string HighLpfDisplay => $"{HighLpfKhz:F1} kHz";
    public string TargetLufsDisplay => $"{TargetLufs:F1} LUFS";
    public string SfxSensitivityDisplay => $"{SfxSensitivity:F2}";
    public string SfxGainDisplay => $"{SfxGainDb:+0.0;-0.0;0.0} dB";
    public string UnmaskDisplay => $"{UnmaskDepth:P0}";

    partial void OnSelectedGenreChanged(GenreProfileDto? value)
    {
        if (value is null) return;
        _suppressLpfManual = true;
        HighLpfKhz = value.HighLpfKhz;
        _suppressLpfManual = false;
        IsLpfManuallyOverridden = false;
        TargetLufs = value.TargetLufs;
        GuidanceScale = value.GuidanceScale;
        DdimSteps = value.DdimSteps;
        _root.UpdateAnalyzerMarkers(genreLpfHz: value.HighLpfCutoff);
    }

    partial void OnHighLpfKhzChanged(double value)
    {
        OnPropertyChanged(nameof(HighLpfDisplay));
        if (!_suppressLpfManual)
            IsLpfManuallyOverridden = true;
        _root.UpdateAnalyzerMarkers(genreLpfHz: value * 1000.0);
    }

    partial void OnTargetLufsChanged(double value) => OnPropertyChanged(nameof(TargetLufsDisplay));
    partial void OnSfxSensitivityChanged(double value) => OnPropertyChanged(nameof(SfxSensitivityDisplay));
    partial void OnSfxGainDbChanged(double value) => OnPropertyChanged(nameof(SfxGainDisplay));
    partial void OnUnmaskDepthChanged(double value) => OnPropertyChanged(nameof(UnmaskDisplay));

    public void SetGenreProfiles(IReadOnlyList<GenreProfileDto> profiles, string defaultId)
    {
        GenreProfiles.Clear();
        foreach (var p in profiles)
            GenreProfiles.Add(p);
        SelectedGenre = profiles.FirstOrDefault(p => p.Id == defaultId) ?? profiles.FirstOrDefault();
    }

    public void SetHqFile(string path)
    {
        if (!File.Exists(path)) return;
        HqFilePath = Path.GetFullPath(path);
        HqFileName = Path.GetFileName(HqFilePath);
        _root.LoadComparisonTracks(trackA: HqFilePath);
    }

    public void SetVisualFile(string path)
    {
        if (!File.Exists(path)) return;
        VisualFilePath = Path.GetFullPath(path);
        VisualFileName = Path.GetFileName(VisualFilePath);
    }

    [RelayCommand]
    private async Task InspectPairAsync(CancellationToken ct)
    {
        if (!File.Exists(HqFilePath) || !File.Exists(VisualFilePath))
        {
            ErrorMessage = "Vui lòng chọn đầy đủ cả Nguồn A (HQ) và Nguồn B (Visual).";
            return;
        }
        if (!_root.IsEngineOnline && !await _root.WaitForEngineReadyAsync(ct))
        {
            ErrorMessage = _root.EngineStartupError is { Length: > 0 } err
                ? $"Python AI Sidecar lỗi khởi động: {err}"
                : "Python AI Sidecar đang offline.";
            return;
        }
        IsInspecting = true;
        ErrorMessage = string.Empty;
        try
        {
            using JsonDocument doc = await _root.Api.InspectHybridLocalAsync(new LocalHybridInspectRequest
            {
                HqPath = HqFilePath,
                VisualPath = VisualFilePath,
                TargetBpm = TargetBpmText.Trim(),
            }, ct);

            var root = doc.RootElement;
            string alignOffset = root.TryGetProperty("alignment", out var al) && al.TryGetProperty("offset_sec", out var off)
                ? $"{off.GetDouble():+0.000;-0.000;0.000}s"
                : "--";
            string conf = root.TryGetProperty("alignment", out var al2) && al2.TryGetProperty("confidence", out var cf)
                ? $"{cf.GetDouble():P1}"
                : "--";
            string sfxRatio = root.TryGetProperty("sfx_preview", out var sp) && sp.TryGetProperty("sfx_active_pct", out var pct)
                ? $"{pct.GetDouble():F1}%"
                : "--";

            PreviewSummary = $"Khớp pha thành công  •  Độ lệch Offset: {alignOffset}  •  Độ tin cậy: {conf}  •  Vùng chứa SFX Visual: {sfxRatio}";
            _root.StatusBannerMessage = PreviewSummary;
        }
        catch (Exception ex)
        {
            ErrorMessage = $"Lỗi kiểm tra cặp Hybrid: {ex.Message}";
        }
        finally
        {
            IsInspecting = false;
        }
    }

    [RelayCommand(IncludeCancelCommand = true)]
    private async Task RunHybridFusionAsync(CancellationToken ct)
    {
        if (!File.Exists(HqFilePath) || !File.Exists(VisualFilePath))
        {
            ErrorMessage = "Vui lòng chọn đầy đủ Nguồn A (HQ) và Nguồn B (Visual).";
            return;
        }
        if (!_root.IsEngineOnline && !await _root.WaitForEngineReadyAsync(ct))
        {
            ErrorMessage = _root.EngineStartupError is { Length: > 0 } err
                ? $"Python AI Sidecar lỗi khởi động: {err}"
                : "Python AI Sidecar đang offline.";
            return;
        }

        IsProcessing = true;
        ErrorMessage = string.Empty;
        OverallProgressPct = 0;
        ProgressStage = "Đang chạy 6-Stage Hybrid Visual-Audio Fusion...";

        string jobId = Guid.NewGuid().ToString("N")[..12];
        using var wsCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
        Task wsTask = _root.Api.ListenProgressWebSocketAsync(jobId, t =>
        {
            Dispatcher.UIThread.Post(() =>
            {
                if (!string.IsNullOrWhiteSpace(t.Stage)) ProgressStage = t.Stage;
                OverallProgressPct = Math.Clamp(t.OverallPct, 0, 100);
            });
        }, wsCts.Token);

        try
        {
            var res = await _root.Api.HybridLocalAsync(new LocalHybridRequest
            {
                HqPath = HqFilePath,
                VisualPath = VisualFilePath,
                ModelName = SelectedGenre?.ModelName ?? "basic",
                GuidanceScale = GuidanceScale,
                DdimSteps = DdimSteps,
                SfxSensitivity = SfxSensitivity,
                SfxGainDb = SfxGainDb,
                UnmaskDepth = UnmaskDepth,
                SubPolicy = SubPolicy,
                UpscaleHqIfLossy = UpscaleHqIfLossy,
                EnableTempoSync = EnableTempoSync,
                TargetBpm = TargetBpmText.Trim(),
                EnableEdm = EnableEdmMastering,
                TargetLufs = TargetLufs,
                GenreProfile = SelectedGenre?.Id ?? "melodic_techno",
                HighLpfCutoff = IsLpfManuallyOverridden ? HighLpfKhz * 1000.0 : null,
                JobId = jobId,
            }, ct);

            wsCts.Cancel();
            StemSfxPath = res.StemSfxPath;
            HybridSrPath = res.HybridSrPath;
            MasterPath = res.MasterFilePath;
            VideoMasterPath = res.VideoMasterPath;
            HasOutput = !string.IsNullOrWhiteSpace(HybridSrPath) || !string.IsNullOrWhiteSpace(MasterPath);
            OverallProgressPct = 100;
            ProgressStage = "Hoàn tất Hợp Nhất HQ + Visual SFX!";

            QcRows.Clear();
            if (res.QcMetrics is not null)
            {
                foreach (var r in res.QcMetrics.ToDisplayRows())
                    QcRows.Add(r);
            }

            _root.LoadComparisonTracks(
                trackA: StemSfxPath ?? HqFilePath,
                trackB: HybridSrPath,
                trackC: MasterPath,
                autoSelect: !string.IsNullOrWhiteSpace(MasterPath) ? AudioSlot.MasterC : AudioSlot.Vexal48kB);
            _root.StatusBannerMessage = "Hoàn tất Hybrid Fusion! Đã nạp Stem SFX (A) / Hybrid 48k (B) / Master (C).";
        }
        catch (OperationCanceledException)
        {
            ProgressStage = "Đã hủy tác vụ Hybrid Fusion.";
        }
        catch (Exception ex)
        {
            ErrorMessage = ex.Message;
            ProgressStage = $"Lỗi Hybrid Fusion: {ex.Message}";
        }
        finally
        {
            wsCts.Cancel();
            try { await wsTask; } catch { }
            IsProcessing = false;
        }
    }

    [RelayCommand] private void PlaySfxStem() => PlaySlotFile(StemSfxPath, AudioSlot.OriginalA);
    [RelayCommand] private void PlayHybridSr() => PlaySlotFile(HybridSrPath, AudioSlot.Vexal48kB);
    [RelayCommand] private void PlayHybridMaster() => PlaySlotFile(MasterPath, AudioSlot.MasterC);
    [RelayCommand] private void RevealHybridMaster() => DesktopHelpers.RevealInExplorer(MasterPath ?? HybridSrPath);
    [RelayCommand] private void RevealVideoMaster() => DesktopHelpers.RevealInExplorer(VideoMasterPath);

    private void PlaySlotFile(string? path, AudioSlot slot)
    {
        if (string.IsNullOrWhiteSpace(path) || !File.Exists(path)) return;
        _root.LoadComparisonTracks(
            trackA: slot == AudioSlot.OriginalA ? path : null,
            trackB: slot == AudioSlot.Vexal48kB ? path : null,
            trackC: slot == AudioSlot.MasterC ? path : null,
            autoSelect: slot);
        if (!_root.Player.IsPlaying)
            _root.Player.TogglePlayPause();
    }
}

using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using VexalDSP.Studio.Models;
using VexalDSP.Studio.Services;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;

namespace VexalDSP.Studio.ViewModels;

public sealed partial class StandaloneMasterViewModel : ObservableObject
{
    private readonly MainWindowViewModel _root;
    private bool _suppressLpfManual;

    public StandaloneMasterViewModel(MainWindowViewModel root)
    {
        _root = root;
    }

    [ObservableProperty] private string _origFilePath = string.Empty;
    [ObservableProperty] private string _origFileName = "Chưa chọn File Gốc (giữ Low-Mid chuẩn pha < Crossover)";
    [ObservableProperty] private string _srFilePath = string.Empty;
    [ObservableProperty] private string _srFileName = "Chưa chọn File VexalDSP 48 kHz (ghép High-Air > Crossover)";

    public ObservableCollection<GenreProfileDto> GenreProfiles { get; } = new();
    [ObservableProperty] private GenreProfileDto? _selectedGenre;
    [ObservableProperty] private double _highLpfKhz = 19.5;
    [ObservableProperty] private bool _isLpfManuallyOverridden;
    [ObservableProperty] private double _crossoverFreqHz = 14300.0;
    [ObservableProperty] private double _targetLufs = -8.5;
    [ObservableProperty] private bool _enableLimiting = true;
    [ObservableProperty] private int _masteringStandardIndex; // 0=club, 1=stage, 2=streaming_loud, 3=streaming_norm
    [ObservableProperty] private int _exportFormatIndex;       // 0=48k/24b, 1=44.1k/16b+Dither
    [ObservableProperty] private bool _trimTrailingSilence = true;

    public IReadOnlyList<string> MasteringStandardOptions { get; } = new[]
    {
        "CLUB DJ STD (-8.5 LUFS • ≤ -1.0 dBTP • Crest ≥ 6 dB)",
        "STAGE / FEST STD (-5.0 LUFS • ≤ -0.38 dBTP)",
        "STREAMING LOUD / BEATPORT (-9.0 LUFS • ≤ -1.0 dBTP)",
        "STREAMING NORM (-14.0 LUFS • Spotify/Apple/YT • ≤ -1.0 dBTP)",
    };

    public IReadOnlyList<string> ExportFormatOptions { get; } = new[]
    {
        "48 kHz / 24-bit WAV (Club DJ Master)",
        "44.1 kHz / 16-bit WAV + TPDF Dither (Legacy CDJ)",
    };

    private string ActiveMasteringStandard => MasteringStandardIndex switch
    {
        1 => "stage",
        2 => "streaming_loud",
        3 => "streaming_norm",
        _ => "club",
    };

    [ObservableProperty] private bool _isProcessing;
    [ObservableProperty] private string _statusText = "Sẵn sàng chạy Phase 2 Studio Mastering (Zero-Copy Local)";
    [ObservableProperty] private string _errorMessage = string.Empty;

    [ObservableProperty] private bool _hasOutput;
    [ObservableProperty] private string? _masterOutputPath;
    [ObservableProperty] private string _masterOutputFilename = string.Empty;
    public ObservableCollection<QcMetricRow> QcRows { get; } = new();

    public string HighLpfDisplay => $"{HighLpfKhz:F1} kHz";
    public string CrossoverDisplay => $"{CrossoverFreqHz / 1000.0:F1} kHz";
    public string TargetLufsDisplay => $"{TargetLufs:F1} LUFS";

    partial void OnSelectedGenreChanged(GenreProfileDto? value)
    {
        if (value is null) return;
        _suppressLpfManual = true;
        HighLpfKhz = value.HighLpfKhz;
        _suppressLpfManual = false;
        IsLpfManuallyOverridden = false;
        MasteringStandardIndex = value.MasteringStandard?.ToLowerInvariant() switch
        {
            "stage" or "festival" => 1,
            "streaming" or "streaming_loud" => 2,
            "streaming_norm" or "spotify" or "apple" => 3,
            _ => 0,
        };
        TargetLufs = value.TargetLufs;
        _root.UpdateAnalyzerMarkers(genreLpfHz: value.HighLpfCutoff);
        _root.SyncLivePreviewFromGenre(value, ActiveMasteringStandard);
    }

    partial void OnMasteringStandardIndexChanged(int value)
    {
        TargetLufs = value switch
        {
            1 => -5.0,
            2 => -9.0,
            3 => -14.0,
            _ => -8.5,
        };
        _root.SyncLivePreviewFromGenre(SelectedGenre, ActiveMasteringStandard);
    }

    partial void OnHighLpfKhzChanged(double value)
    {
        OnPropertyChanged(nameof(HighLpfDisplay));
        if (!_suppressLpfManual)
            IsLpfManuallyOverridden = true;
        _root.UpdateAnalyzerMarkers(genreLpfHz: value * 1000.0);
    }

    partial void OnCrossoverFreqHzChanged(double value) => OnPropertyChanged(nameof(CrossoverDisplay));
    partial void OnTargetLufsChanged(double value) => OnPropertyChanged(nameof(TargetLufsDisplay));

    public void SetGenreProfiles(IReadOnlyList<GenreProfileDto> profiles, string defaultId)
    {
        GenreProfiles.Clear();
        foreach (var p in profiles)
            GenreProfiles.Add(p);
        SelectedGenre = profiles.FirstOrDefault(p => p.Id == defaultId) ?? profiles.FirstOrDefault();
    }

    public void SetOrigFile(string path)
    {
        if (!File.Exists(path)) return;
        OrigFilePath = Path.GetFullPath(path);
        OrigFileName = Path.GetFileName(OrigFilePath);
        _root.LoadComparisonTracks(trackA: OrigFilePath);
    }

    public void SetSrFile(string path)
    {
        if (!File.Exists(path)) return;
        SrFilePath = Path.GetFullPath(path);
        SrFileName = Path.GetFileName(SrFilePath);
        _root.LoadComparisonTracks(trackB: SrFilePath);
    }

    [RelayCommand]
    private async Task RunMasteringAsync(CancellationToken ct)
    {
        if (!File.Exists(OrigFilePath) || !File.Exists(SrFilePath))
        {
            ErrorMessage = "Vui lòng chọn cả File Gốc và File VexalDSP 48 kHz trước khi chạy Mastering.";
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
        StatusText = "Đang ghép pha tuyến tính FIR 1025-tap & Mastering theo hồ sơ thể loại...";

        try
        {
            var res = await _root.Api.MasterLocalAsync(new LocalMasterRequest
            {
                OrigPath = OrigFilePath,
                SrPath = SrFilePath,
                CrossoverFreq = CrossoverFreqHz,
                TargetLufs = TargetLufs,
                EnableLimiting = EnableLimiting,
                GenreProfile = SelectedGenre?.Id ?? "melodic_techno",
                HighLpfCutoff = IsLpfManuallyOverridden ? HighLpfKhz * 1000.0 : null,
                MasteringStandard = ActiveMasteringStandard,
                ExportSr = ExportFormatIndex == 1 ? 44100 : 48000,
                ExportSubtype = ExportFormatIndex == 1 ? "PCM_16" : "PCM_24",
                TrimSilence = TrimTrailingSilence,
            }, ct);

            MasterOutputPath = res.MasterFilePath;
            MasterOutputFilename = res.MasterFilename ?? string.Empty;
            HasOutput = !string.IsNullOrWhiteSpace(MasterOutputPath);
            StatusText = $"Hoàn tất Studio Master: {MasterOutputFilename}";

            QcRows.Clear();
            if (res.QcMetrics is not null)
            {
                foreach (var r in res.QcMetrics.ToDisplayRows())
                    QcRows.Add(r);
            }

            _root.LoadComparisonTracks(
                trackA: OrigFilePath,
                trackB: SrFilePath,
                trackC: MasterOutputPath,
                autoSelect: AudioSlot.MasterC,
                peaks: res.OutputPeaks.Count > 0 ? res.OutputPeaks : null);

            _root.UpdateSlotLoudnessFromRender(res.OrigIntegratedLufs, res.SrIntegratedLufs, res.MasterIntegratedLufs);
            _root.StatusBannerMessage = $"Hoàn tất Standalone Mastering [{SelectedGenre?.ShortName}] — Sẵn sàng so sánh A/B/C!";
        }
        catch (Exception ex)
        {
            ErrorMessage = ex.Message;
            StatusText = $"Lỗi Mastering: {ex.Message}";
        }
        finally
        {
            IsProcessing = false;
        }
    }

    [RelayCommand]
    private void PlayMaster()
    {
        if (string.IsNullOrWhiteSpace(MasterOutputPath)) return;
        _root.LoadComparisonTracks(trackC: MasterOutputPath, autoSelect: AudioSlot.MasterC);
        if (!_root.Player.IsPlaying)
            _root.Player.TogglePlayPause();
    }

    [RelayCommand]
    private void RevealMaster() => DesktopHelpers.RevealInExplorer(MasterOutputPath);
}

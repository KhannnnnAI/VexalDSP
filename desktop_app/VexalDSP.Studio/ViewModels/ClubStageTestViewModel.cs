using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Threading;
using System.Threading.Tasks;
using Avalonia.Threading;
using VexalDSP.Studio.Interop;
using VexalDSP.Studio.Models;
using VexalDSP.Studio.Services;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;

namespace VexalDSP.Studio.ViewModels;

public sealed partial class SpeakerPadItemViewModel : ObservableObject
{
    public ClubStagePresetDto Preset { get; }
    private readonly Action<SpeakerPadItemViewModel> _onSelect;

    [ObservableProperty] private bool _isSelected;

    public string ShortName => Preset.ShortName;
    public string Name => Preset.Name;
    public string Subtitle => Preset.Subtitle;
    public string Rt60Badge => Preset.Rt60Badge;
    public bool IsStudio => Preset.IsStudioCategory;
    public bool IsClub => Preset.IsClubCategory;
    public bool IsStage => Preset.IsStageCategory;
    public bool IsSelectedStudio => IsSelected && IsStudio;
    public bool IsSelectedStage => IsSelected && IsStage;
    public bool IsSelectedClub => IsSelected && !IsStudio && !IsStage;

    partial void OnIsSelectedChanged(bool value)
    {
        OnPropertyChanged(nameof(IsSelectedStudio));
        OnPropertyChanged(nameof(IsSelectedStage));
        OnPropertyChanged(nameof(IsSelectedClub));
    }

    public SpeakerPadItemViewModel(ClubStagePresetDto preset, Action<SpeakerPadItemViewModel> onSelect)
    {
        Preset = preset;
        _onSelect = onSelect;
    }

    [RelayCommand]
    private void Select() => _onSelect(this);
}

public sealed partial class QcWarningCardViewModel : ObservableObject
{
    public ClubQcWarningDto Warning { get; }
    private readonly Action<ClubQcWarningDto> _onTestNow;

    public string Code => Warning.Code;
    public string Message => Warning.Message;
    public bool IsCritical => Warning.IsCritical;
    public bool IsWarningOnly => !Warning.IsCritical;

    public QcWarningCardViewModel(ClubQcWarningDto warning, Action<ClubQcWarningDto> onTestNow)
    {
        Warning = warning;
        _onTestNow = onTestNow;
    }

    [RelayCommand]
    private void TestNow() => _onTestNow(Warning);
}

public sealed partial class ClubStageTestViewModel : ObservableObject
{
    public MainWindowViewModel Root { get; }
    public ClubStagePresetService PresetService { get; } = new();

    public ObservableCollection<SpeakerPadItemViewModel> Environments { get; } = new();
    public ObservableCollection<ClubQcRowDto> QcRows { get; } = new();
    public ObservableCollection<DualFileComparisonRowDto> ComparisonRows { get; } = new();
    public ObservableCollection<QcWarningCardViewModel> QcWarnings { get; } = new();
    public ObservableCollection<BlindTestRoundResult> BlindHistory { get; } = new();

    private ClubStagePresetDto? _activePreset;
    private ClubStagePresetDto? _customPreset;
    private ClubQcReportDto? _lastReport;
    private bool _suppressTrimPush;

    // Monitoring Environment State (RAW BYPASS = bit-clean, otherwise STUDIO / STAGE / CLUB)
    [ObservableProperty] private bool _isStudioBypass = true;
    [ObservableProperty] private bool _hasCustomIr;
    [ObservableProperty] private bool _isCustomIrActive;
    [ObservableProperty] private string _customIrButtonLabel = "CUSTOM IR";
    [ObservableProperty] private string _activeSpeakerTitle = "RAW BYPASS (BIT-CLEAN)";
    [ObservableProperty] private string _activeSpeakerSubtitle = "0% DSP — Chọn STUDIO / STAGE / CLUB bên dưới để kiểm âm";
    [ObservableProperty] private string _activeSpeakerDescription = "Tín hiệu gốc không xử lý (chỉ có Safe Headroom chung để A/B công bằng).";

    // Output Monitoring
    [ObservableProperty] private bool _isHeadphoneMode = true;   // false = loudspeakers (crossfeed off)
    [ObservableProperty] private bool _isSafeHeadroom = true;    // -3 dB shared pad (bypass + sim)
    private bool _isTabActive;
    public const float SafeHeadroomDb = -4.5f;
    public const float OutputSafetyCeilingDb = -0.5f;
    public bool IsSpeakerMode => !IsHeadphoneMode;

    // Continuous Acoustic Trims
    [ObservableProperty] private double _wetPercent = 18.0;
    [ObservableProperty] private double _distanceMeters = 10.0;
    [ObservableProperty] private double _toneTrimDb;
    [ObservableProperty] private bool _isPaLimiterEnabled;
    [ObservableProperty] private double _paDriveDb = 2.0;
    [ObservableProperty] private double _activeAirLpfHz = 22000.0;
    [ObservableProperty] private double _activeAirShelfDb;
    [ObservableProperty] private string _wetPercentText = "18%";
    [ObservableProperty] private string _distanceAirText = "10m • -0.6 dB";
    [ObservableProperty] private string _toneTrimText = "NEUTRAL";
    [ObservableProperty] private string _paDriveText = "+2.0 dB";
    [ObservableProperty] private string _paGrReadout = "0.0 dB";
    [ObservableProperty] private double _paGrBarRatio; // [0..1] for 0..-9 dB GR meter

    // High-Res Multiband Spectrum Channel Mode (matching TEST tab: 0=Stereo, 1=Mid/Side, 2=L / R)
    [ObservableProperty] private int _spectrumChannelIndex;
    public IReadOnlyList<string> SpectrumChannelOptions { get; } = new[] { "Stereo", "Mid/Side", "L / R" };

    // Diagnostic Monitor Solos (15 ms Clickless Crossfade)
    [ObservableProperty] private DiagnosticSoloMode _diagnosticMode = DiagnosticSoloMode.Full;
    public bool IsDiagFull => DiagnosticMode == DiagnosticSoloMode.Full;
    public bool IsDiagSub150 => DiagnosticMode == DiagnosticSoloMode.SoloSub150;
    public bool IsDiagKickSub => DiagnosticMode == DiagnosticSoloMode.KickSub30To120;
    public bool IsDiagHarshness => DiagnosticMode == DiagnosticSoloMode.HarshnessFocus;
    public bool IsDiagMono => DiagnosticMode == DiagnosticSoloMode.MonoSum;
    public bool IsDiagMid => DiagnosticMode == DiagnosticSoloMode.MidOnly;
    public bool IsDiagSide => DiagnosticMode == DiagnosticSoloMode.SideOnly;

    // Loudness Matching & Drop Loop State
    [ObservableProperty] private bool _isLoudnessMatchLocked = true;
    [ObservableProperty] private float _gainADb;
    [ObservableProperty] private float _gainBDb;
    [ObservableProperty] private float _gainCDb;
    [ObservableProperty] private string _loudnessMatchBadge = "AUTO-GAIN READY (SCAN QC ĐỂ CÂN BẰNG ±0.1 LU)";

    [ObservableProperty] private bool _isDropLoopActive;
    [ObservableProperty] private double _dropStartSec;
    [ObservableProperty] private double _dropEndSec = 16.0;
    [ObservableProperty] private string _dropLoopLabel = "LOOP DROP (16s)";

    // Direct 2-File Telemetry Comparison State (No subjective pass/fail grading)
    [ObservableProperty] private bool _isStageBenchmark;
    public bool IsClubBenchmark => !IsStageBenchmark;
    [ObservableProperty] private bool _isScanningQc;
    [ObservableProperty] private bool _isAutoFixingQc;
    [ObservableProperty] private bool _hasQcReport;
    [ObservableProperty] private bool _hasNoWarnings = true;
    public bool ShowAllClearBadge => HasQcReport && HasNoWarnings;
    public bool CanRunAutoFix => !IsScanningQc && !IsAutoFixingQc;
    public bool ShowAutoFixButton => HasQcReport && !IsVerdictPass;
    public string AutoFixButtonLabel => IsAutoFixingQc
        ? "ĐANG XỬ LÝ..."
        : (IsStageBenchmark ? "AUTO-FIX → STAGE" : "AUTO-FIX → CLUB");
    [ObservableProperty] private string _file1Header = "FILE 1 (A)";
    [ObservableProperty] private string _file2Header = "FILE 2 (C/B)";
    [ObservableProperty] private string _file1Label = "Chưa nạp File 1 (Slot A)";
    [ObservableProperty] private string _file2Label = "Chưa nạp File 2 (Slot C/B)";
    [ObservableProperty] private string? _lastFixedFilePath;
    public bool HasFixedOutput => !string.IsNullOrWhiteSpace(LastFixedFilePath);
    [ObservableProperty] private string _verdictText = "CHƯA QUÉT";
    [ObservableProperty] private string _scoreText = "-- / 100";
    [ObservableProperty] private bool _isVerdictPass;
    [ObservableProperty] private bool _isVerdictWarn;
    [ObservableProperty] private bool _isVerdictFail;
    [ObservableProperty] private string _qcStatusText = "Nạp 1 hoặc 2 file (Slot A / Slot C) để xuất trực tiếp toàn bộ thông số đo đạc song song.";

    // Blind A/B Test State
    [ObservableProperty] private bool _isBlindModeActive;
    [ObservableProperty] private bool _isBlindRevealed;
    [ObservableProperty] private bool _isListeningBlindX = true;
    public bool IsListeningBlindY => !IsListeningBlindX;
    [ObservableProperty] private string _blindSummaryText = "Ẩn nhãn Original / Mastered thành X / Y, tự khóa Loudness Match ±0.1 LUFS để nghe mù khách quan.";
    private AudioSlot _blindSlotX = AudioSlot.OriginalA;
    private AudioSlot _blindSlotY = AudioSlot.MasterC;
    private int _blindRoundCounter;
    private int _blindProcessedWins;
    private int _blindTotalVotes;

    public ClubStageTestViewModel(MainWindowViewModel root)
    {
        Root = root;
        ReloadPresetLibrary();
    }

    public void ReloadPresetLibrary()
    {
        Environments.Clear();

        var loaded = PresetService.LoadPresets(Root.Sidecar.RepoRoot);
        // Fixed display order: STUDIO -> STAGE -> CLUB (anything else after)
        foreach (var p in loaded.OrderBy(p => p.IsStudioCategory ? 0 : p.IsStageCategory ? 1 : p.IsClubCategory ? 2 : 3))
            Environments.Add(new SpeakerPadItemViewModel(p, OnSpeakerPadSelected));
    }

    /// <summary>Called by MainWindowViewModel when the CLUB &amp; STAGE tab is shown / hidden.
    /// Safe Headroom only applies while this tab is active so other tabs keep their reference level.</summary>
    public void SetTabActive(bool active)
    {
        if (_isTabActive == active) return;
        _isTabActive = active;
        PushSimulatorParams();
    }

    /// <summary>Distance -> (air shelf dB @ 7.5 kHz, gentle 1st-order LPF Hz). Mirrors `air_from_distance` in the IR generator.</summary>
    public static (double ShelfDb, double LpfHz) AirFromDistance(double distanceM)
    {
        double d = Math.Clamp(distanceM, 1.0, 75.0);
        return (-Math.Min(3.5, 0.06 * d), Math.Clamp(22000.0 - 110.0 * d, 14000.0, 22000.0));
    }

    /// <summary>Called at ~25 FPS by MainWindowViewModel timer to refresh live limiter Gain Reduction telemetry.</summary>
    public void PollRealtimeTelemetry()
    {
        float gr = Root.Player.LastPaGainReductionDb;
        PaGrReadout = gr < -0.05f ? $"{gr:F1} dB" : "0.0 dB";
        PaGrBarRatio = Math.Clamp(-gr / 9.0, 0.0, 1.0);
    }

    partial void OnWetPercentChanged(double value)
    {
        WetPercentText = $"{value:F0}%";
        if (!_suppressTrimPush)
            PushSimulatorParams();
    }

    partial void OnDistanceMetersChanged(double value)
    {
        var (shelf, lpf) = AirFromDistance(value);
        ActiveAirShelfDb = shelf;
        ActiveAirLpfHz = lpf;
        DistanceAirText = $"{value:F0}m • {shelf:+0.0;-0.0;0.0} dB";
        if (!_suppressTrimPush)
            PushSimulatorParams();
    }

    partial void OnToneTrimDbChanged(double value)
    {
        ToneTrimText = Math.Abs(value) < 0.05
            ? "NEUTRAL"
            : (value < 0 ? $"WARM {value:0.0} dB" : $"BRIGHT +{value:0.0} dB");
        if (!_suppressTrimPush)
            PushSimulatorParams();
    }

    partial void OnIsHeadphoneModeChanged(bool value)
    {
        OnPropertyChanged(nameof(IsSpeakerMode));
        PushSimulatorParams();
    }

    partial void OnIsSafeHeadroomChanged(bool value) => PushSimulatorParams();

    partial void OnIsPaLimiterEnabledChanged(bool value)
    {
        if (!value)
        {
            PaGrReadout = "0.0 dB";
            PaGrBarRatio = 0.0;
        }
        if (!_suppressTrimPush)
            PushSimulatorParams();
    }

    partial void OnPaDriveDbChanged(double value)
    {
        PaDriveText = $"{value:+0.0;-0.0;0.0} dB";
        if (!_suppressTrimPush)
            PushSimulatorParams();
    }

    partial void OnDiagnosticModeChanged(DiagnosticSoloMode value)
    {
        OnPropertyChanged(nameof(IsDiagFull));
        OnPropertyChanged(nameof(IsDiagSub150));
        OnPropertyChanged(nameof(IsDiagKickSub));
        OnPropertyChanged(nameof(IsDiagHarshness));
        OnPropertyChanged(nameof(IsDiagMono));
        OnPropertyChanged(nameof(IsDiagMid));
        OnPropertyChanged(nameof(IsDiagSide));
        PushSimulatorParams();
    }

    partial void OnIsLoudnessMatchLockedChanged(bool value)
    {
        Root.SyncGlobalLoudnessMatchFromClubStage(value);
        ApplyLoudnessMatchingToPlayer();
    }

    public void SetExternalSlotGains(float gainADb, float gainBDb, float gainCDb, double refLufs)
    {
        GainADb = gainADb;
        GainBDb = gainBDb;
        GainCDb = gainCDb;
        if (IsLoudnessMatchLocked)
        {
            LoudnessMatchBadge = $"REF {refLufs:F1} LU  •  A {gainADb:+0.0;-0.0;0.0}dB  •  B {gainBDb:+0.0;-0.0;0.0}dB  •  C {gainCDb:+0.0;-0.0;0.0}dB";
        }
    }

    partial void OnIsStageBenchmarkChanged(bool value)
    {
        OnPropertyChanged(nameof(IsClubBenchmark));
        OnPropertyChanged(nameof(AutoFixButtonLabel));
        if (_lastReport is not null)
            ApplyEvaluationView(_lastReport);
    }

    partial void OnIsScanningQcChanged(bool value) => OnPropertyChanged(nameof(CanRunAutoFix));
    partial void OnIsAutoFixingQcChanged(bool value)
    {
        OnPropertyChanged(nameof(CanRunAutoFix));
        OnPropertyChanged(nameof(AutoFixButtonLabel));
    }

    partial void OnHasQcReportChanged(bool value)
    {
        OnPropertyChanged(nameof(ShowAllClearBadge));
        OnPropertyChanged(nameof(ShowAutoFixButton));
    }

    partial void OnIsVerdictPassChanged(bool value) => OnPropertyChanged(nameof(ShowAutoFixButton));
    partial void OnHasNoWarningsChanged(bool value) => OnPropertyChanged(nameof(ShowAllClearBadge));
    partial void OnLastFixedFilePathChanged(string? value) => OnPropertyChanged(nameof(HasFixedOutput));

    partial void OnIsListeningBlindXChanged(bool value) => OnPropertyChanged(nameof(IsListeningBlindY));

    private void OnSpeakerPadSelected(SpeakerPadItemViewModel selectedItem)
    {
        ApplyPresetActivation(selectedItem.Preset, isCustom: false);
    }

    private void ApplyPresetActivation(ClubStagePresetDto preset, bool isCustom)
    {
        _activePreset = preset;
        IsStudioBypass = false;
        IsCustomIrActive = isCustom;

        foreach (var item in Environments)
            item.IsSelected = !isCustom && string.Equals(item.Preset.Id, preset.Id, StringComparison.OrdinalIgnoreCase);

        string envTag = preset.IsCustom ? "CUSTOM IR" : preset.IsStudioCategory ? "STUDIO" : preset.IsStageCategory ? "STAGE" : "CLUB";
        ActiveSpeakerTitle = $"{envTag}  •  {preset.Name.ToUpperInvariant()}";
        ActiveSpeakerSubtitle = $"{preset.Subtitle}  |  Auto-Makeup {preset.MakeupGainDb:+0.00;-0.00;0.00} dB (Loudness Neutral)";
        ActiveSpeakerDescription = preset.Description;

        _suppressTrimPush = true;
        try
        {
            WetPercent = Math.Round(preset.WetRatio * 100.0, 0);
            DistanceMeters = preset.DistanceM;
            var (shelf, lpf) = AirFromDistance(preset.DistanceM);
            ActiveAirShelfDb = shelf;
            ActiveAirLpfHz = lpf;
            DistanceAirText = $"{preset.DistanceM:F0}m • {shelf:+0.0;-0.0;0.0} dB";
            ToneTrimDb = preset.ToneTrimDb;
            IsPaLimiterEnabled = preset.PaLimiterEnabled;
            PaDriveDb = preset.PaLimiterEnabled ? Math.Max(0.5, preset.PaDriveDb) : 2.0;
        }
        finally
        {
            _suppressTrimPush = false;
        }

        Root.Player.LoadClubStagePresetIr(preset, PresetService);
        PushSimulatorParams();
        Root.StatusBannerMessage = $"MONITOR: [{envTag}] {preset.Name} — Makeup {preset.MakeupGainDb:+0.00;-0.00;0.00} dB | Wet {WetPercent:F0}% | {(IsHeadphoneMode ? "Headphones" : "Speakers")}";
    }

    [RelayCommand]
    public void ActivateStudioBypass()
    {
        IsStudioBypass = true;
        IsCustomIrActive = false;
        foreach (var item in Environments) item.IsSelected = false;

        ActiveSpeakerTitle = "RAW BYPASS (BIT-CLEAN)";
        ActiveSpeakerSubtitle = "0% DSP • Chỉ giữ Safe Headroom chung để A/B công bằng • Chuyển mạch mượt 15ms";
        ActiveSpeakerDescription = "Đường tín hiệu gốc để đối chiếu tức thì với STUDIO / STAGE / CLUB.";

        PushSimulatorParams();
        Root.StatusBannerMessage = "MONITOR: RAW BYPASS (Bit-Clean)";
    }

    [RelayCommand]
    private void ActivateCustomIr()
    {
        if (_customPreset is not null)
            ApplyPresetActivation(_customPreset, isCustom: true);
    }

    public void LoadCustomIrFromFile(string wavPath)
    {
        try
        {
            var custom = PresetService.CreateCustomIrPreset(wavPath);
            _customPreset = custom;
            HasCustomIr = true;
            CustomIrButtonLabel = $"CUSTOM: {Path.GetFileNameWithoutExtension(wavPath)}";
            ApplyPresetActivation(custom, isCustom: true);
        }
        catch (Exception ex)
        {
            QcStatusText = $"Lỗi nạp Custom IR: {ex.Message}";
        }
    }

    [RelayCommand]
    private void ResetPresetTrims()
    {
        if (_activePreset is not null && !IsStudioBypass)
            ApplyPresetActivation(_activePreset, _activePreset.IsCustom);
    }

    [RelayCommand]
    private void SelectDiagnosticSolo(string modeKey)
    {
        DiagnosticSoloMode target = modeKey?.ToLowerInvariant() switch
        {
            "sub_150" => DiagnosticSoloMode.SoloSub150,
            "kick_sub" => DiagnosticSoloMode.KickSub30To120,
            "harshness" => DiagnosticSoloMode.HarshnessFocus,
            "mono" => DiagnosticSoloMode.MonoSum,
            "mid" => DiagnosticSoloMode.MidOnly,
            "side" => DiagnosticSoloMode.SideOnly,
            _ => DiagnosticSoloMode.Full,
        };

        // Hardware monitor controller behavior: clicking active solo toggles back to FULL
        DiagnosticMode = (DiagnosticMode == target && target != DiagnosticSoloMode.Full)
            ? DiagnosticSoloMode.Full
            : target;
    }

    [RelayCommand]
    private void SelectClubBenchmark() => IsStageBenchmark = false;

    [RelayCommand]
    private void SelectStageBenchmark() => IsStageBenchmark = true;

    [RelayCommand]
    private void ToggleDropLoop()
    {
        if (!IsDropLoopActive)
        {
            if (DropEndSec <= DropStartSec + 1.0)
            {
                double cur = Root.Player.CurrentTime.TotalSeconds;
                double tot = Math.Max(18.0, Root.Player.TotalTime.TotalSeconds);
                DropStartSec = Math.Clamp(cur, 0.0, Math.Max(0.0, tot - 16.0));
                DropEndSec = Math.Min(tot, DropStartSec + 16.0);
            }
            IsDropLoopActive = true;
            UpdateDropLoopLabel();
            Root.Player.SetLoopRegion(true, DropStartSec, DropEndSec, jumpToStart: true);
            if (!Root.Player.IsPlaying)
                Root.Player.TogglePlayPause();
        }
        else
        {
            IsDropLoopActive = false;
            Root.Player.SetLoopRegion(false, DropStartSec, DropEndSec, jumpToStart: false);
        }
    }

    [RelayCommand]
    private void SetLoopAtPlayhead()
    {
        double tot = Root.Player.TotalTime.TotalSeconds;
        if (tot <= 1.0) return;

        double cur = Root.Player.CurrentTime.TotalSeconds;
        DropStartSec = Math.Clamp(cur, 0.0, Math.Max(0.0, tot - 4.0));
        DropEndSec = Math.Min(tot, DropStartSec + 16.0);
        IsDropLoopActive = true;
        UpdateDropLoopLabel();
        Root.Player.SetLoopRegion(true, DropStartSec, DropEndSec, jumpToStart: false);
        Root.StatusBannerMessage = $"Đã khóa vùng lặp A-B 16s tại {DesktopHelpers.FormatTime(TimeSpan.FromSeconds(DropStartSec))} – {DesktopHelpers.FormatTime(TimeSpan.FromSeconds(DropEndSec))}";
    }

    private void UpdateDropLoopLabel()
    {
        string s = DesktopHelpers.FormatTime(TimeSpan.FromSeconds(DropStartSec));
        string e = DesktopHelpers.FormatTime(TimeSpan.FromSeconds(DropEndSec));
        DropLoopLabel = $"LOOP DROP ({s}–{e})";
    }

    public async Task LoadSlotFileAndScanAsync(string filePath, AudioSlot slot)
    {
        if (string.IsNullOrWhiteSpace(filePath) || !File.Exists(filePath))
            return;

        string full = Path.GetFullPath(filePath);
        if (Root.Loopback.IsCapturing)
            Root.Loopback.Stop();

        switch (slot)
        {
            case AudioSlot.OriginalA:
                Root.LoadComparisonTracks(trackA: full, autoSelect: AudioSlot.OriginalA);
                break;
            case AudioSlot.Vexal48kB:
                Root.LoadComparisonTracks(trackB: full, autoSelect: AudioSlot.Vexal48kB);
                break;
            case AudioSlot.MasterC:
                Root.LoadComparisonTracks(trackC: full, autoSelect: AudioSlot.MasterC);
                break;
        }

        await RunQcScanAsync();
    }

    [RelayCommand]
    public async Task RunQcScanAsync()
    {
        if (IsScanningQc) return;
        if (!Root.Player.HasTrackA && !Root.Player.HasTrackB && !Root.Player.HasTrackC)
        {
            QcStatusText = "Chưa có file âm thanh nào ở Slot A / B / C. Hãy nạp ít nhất 1 file WAV/FLAC/MP3 để kiểm định.";
            return;
        }

        IsScanningQc = true;
        QcStatusText = "Đang đo LUFS, True Peak 4x, Sub Phase, AI High-Freq Ratio & định vị đoạn Drop...";

        try
        {
            if (!Root.IsEngineOnline && !await Root.WaitForEngineReadyAsync())
            {
                QcStatusText = "Python DSP Sidecar chưa sẵn sàng — vẫn có thể nghe giả lập loa Club & Stage bình thường.";
                return;
            }

            var req = new LocalClubQcRequest
            {
                OriginalPath = Root.Player.HasTrackA ? Root.Player.TrackAPath : null,
                UpscaledPath = Root.Player.HasTrackB ? Root.Player.TrackBPath : null,
                MasteredPath = Root.Player.HasTrackC ? Root.Player.TrackCPath : null,
                BenchmarkProfile = IsStageBenchmark ? "stage" : "club",
            };

            var report = await Root.Api.AnalyzeClubQcAsync(req);
            _lastReport = report;
            HasQcReport = true;

            var lm = report.LoudnessMatching;
            GainADb = (float)lm.GainAToRefDb;
            GainBDb = (float)lm.GainBToRefDb;
            GainCDb = (float)lm.GainCToRefDb;
            ApplyLoudnessMatchingToPlayer();

            if (report.TrackInfo.DropLoop is { } dl && dl.EndSec > dl.StartSec + 1.0)
            {
                DropStartSec = dl.StartSec;
                DropEndSec = dl.EndSec;
                UpdateDropLoopLabel();
                if (IsDropLoopActive)
                    Root.Player.SetLoopRegion(true, DropStartSec, DropEndSec, jumpToStart: false);
            }

            ApplyEvaluationView(report);
            QcStatusText = $"Đã xuất dữ liệu trực tiếp • Ref {lm.ReferenceLufs:F1} LUFS (A {GainADb:+0.0;-0.0;0.0} dB | C {GainCDb:+0.0;-0.0;0.0} dB)";
        }
        catch (Exception ex)
        {
            QcStatusText = $"Lỗi kiểm định QC: {ex.Message}";
        }
        finally
        {
            IsScanningQc = false;
        }
    }

    [RelayCommand]
    public Task RunAutoFixClubAsync() => RunAutoFixForStandardAsync("club");

    [RelayCommand]
    public Task RunAutoFixStageAsync() => RunAutoFixForStandardAsync("stage");

    [RelayCommand]
    public Task RunAutoFixQcAsync() => RunAutoFixForStandardAsync(IsStageBenchmark ? "stage" : "club");

    private async Task RunAutoFixForStandardAsync(string targetStd)
    {
        if (IsAutoFixingQc || IsScanningQc) return;

        // Determine primary source file to calibrate: Master C > Upscaled B > Original A
        string? sourcePath = Root.Player.HasTrackC
            ? Root.Player.TrackCPath
            : (Root.Player.HasTrackB ? Root.Player.TrackBPath : (Root.Player.HasTrackA ? Root.Player.TrackAPath : null));

        if (string.IsNullOrWhiteSpace(sourcePath) || !File.Exists(sourcePath))
        {
            QcStatusText = "Chưa có file âm thanh hợp lệ ở Slot A / B / C để chuẩn hóa.";
            return;
        }

        bool isStage = string.Equals(targetStd, "stage", StringComparison.OrdinalIgnoreCase);
        IsStageBenchmark = isStage;
        string stdDisplay = isStage ? "STAGE / FEST" : "CLUB";

        IsAutoFixingQc = true;
        QcStatusText = $"Đang chuẩn hóa file về chuẩn {stdDisplay} (48k/24b • HPF 22Hz 0% DC • 130Hz Mono • Exciter • Transient + 4x True Peak)...";

        try
        {
            if (!Root.IsEngineOnline && !await Root.WaitForEngineReadyAsync())
            {
                QcStatusText = "Python DSP Sidecar chưa sẵn sàng để chạy Auto-Fix.";
                return;
            }

            // Preserve pre-fix file in Slot A if Slot A isn't loaded yet, enabling instant Loudness-Matched Blind A/B!
            string? origBefore = Root.Player.HasTrackA ? Root.Player.TrackAPath : sourcePath;

            var req = new LocalAutoFixQcRequest
            {
                InputPath = sourcePath,
                OriginalPath = origBefore,
                UpscaledPath = Root.Player.HasTrackB ? Root.Player.TrackBPath : null,
                TargetStandard = targetStd,
                ExportSr = 48000,
                ExportSubtype = "PCM_24",
                TrimSilence = true,
            };

            var res = await Root.Api.AutoFixQcLocalAsync(req);
            if (string.IsNullOrWhiteSpace(res.FixedFilePath) || !File.Exists(res.FixedFilePath))
                throw new InvalidOperationException("Không xuất được file sau khi chuẩn hóa.");

            LastFixedFilePath = res.FixedFilePath;

            // Load pre-fix track to Slot A (if A wasn't set) and fixed 100/100 track to Slot C!
            Root.LoadComparisonTracks(
                trackA: origBefore,
                trackB: Root.Player.HasTrackB ? Root.Player.TrackBPath : null,
                trackC: res.FixedFilePath,
                autoSelect: AudioSlot.MasterC,
                peaks: res.OutputPeaks.Count > 0 ? res.OutputPeaks : null);

            if (res.QcReport is not null)
            {
                _lastReport = res.QcReport;
                HasQcReport = true;

                var lm = res.QcReport.LoudnessMatching;
                GainADb = (float)lm.GainAToRefDb;
                GainBDb = (float)lm.GainBToRefDb;
                GainCDb = (float)lm.GainCToRefDb;
                ApplyLoudnessMatchingToPlayer();

                if (res.QcReport.TrackInfo.DropLoop is { } dl && dl.EndSec > dl.StartSec + 1.0)
                {
                    DropStartSec = dl.StartSec;
                    DropEndSec = dl.EndSec;
                    UpdateDropLoopLabel();
                    if (IsDropLoopActive)
                        Root.Player.SetLoopRegion(true, DropStartSec, DropEndSec, jumpToStart: false);
                }

                ApplyEvaluationView(res.QcReport);
                QcStatusText = $"ĐÃ CHUẨN HÓA [{res.FixedFilename}] • {res.ExportSr / 1000.0:F1} kHz / {res.ExportSubtype} • Ref {lm.ReferenceLufs:F1} LUFS";
                Root.StatusBannerMessage = $"AUTO-FIX HOÀN TẤT ({stdDisplay}): {VerdictText} ({ScoreText}) — Đã nạp vào Slot C để nghe so sánh A/B!";
            }
            else
            {
                await RunQcScanAsync();
            }
        }
        catch (Exception ex)
        {
            QcStatusText = $"Lỗi Auto-Fix QC: {ex.Message}";
        }
        finally
        {
            IsAutoFixingQc = false;
        }
    }

    [RelayCommand]
    private void RevealFixedFile()
    {
        if (!string.IsNullOrWhiteSpace(LastFixedFilePath))
            DesktopHelpers.RevealInExplorer(LastFixedFilePath);
    }

    public async Task ExportQcMetadataJsonAsync(string targetJsonPath)
    {
        if (string.IsNullOrWhiteSpace(targetJsonPath)) return;
        try
        {
            if (!Root.IsEngineOnline && !await Root.WaitForEngineReadyAsync())
                return;

            var req = new LocalClubQcRequest
            {
                OriginalPath = Root.Player.HasTrackA ? Root.Player.TrackAPath : null,
                UpscaledPath = Root.Player.HasTrackB ? Root.Player.TrackBPath : null,
                MasteredPath = Root.Player.HasTrackC ? Root.Player.TrackCPath : null,
                BenchmarkProfile = IsStageBenchmark ? "stage" : "club",
                SaveJsonPath = Path.GetFullPath(targetJsonPath),
            };

            var rep = await Root.Api.AnalyzeClubQcAsync(req);
            if (!string.IsNullOrWhiteSpace(rep.SavedJsonPath))
            {
                QcStatusText = $"Đã xuất báo cáo chuẩn: {rep.SavedJsonPath}";
                DesktopHelpers.RevealInExplorer(rep.SavedJsonPath);
            }
        }
        catch (Exception ex)
        {
            QcStatusText = $"Lỗi xuất JSON: {ex.Message}";
        }
    }

    private void ApplyLoudnessMatchingToPlayer()
    {
        Root.Player.SetLoudnessMatching(IsLoudnessMatchLocked, GainADb, GainBDb, GainCDb);

        if (!HasQcReport)
        {
            LoudnessMatchBadge = IsLoudnessMatchLocked
                ? "MATCH LOCK ON (Bấm SCAN QC để đo bù Gain)"
                : "MATCH LOCK OFF (Âm lượng gốc chưa bù)";
            return;
        }

        if (IsLoudnessMatchLocked)
        {
            double refLu = _lastReport?.LoudnessMatching.ReferenceLufs ?? -12.0;
            var parts = new List<string> { $"REF {refLu:F1} LU" };
            if (Root.Player.HasTrackA) parts.Add($"A {GainADb:+0.0;-0.0;0.0}dB");
            if (Root.Player.HasTrackB) parts.Add($"B {GainBDb:+0.0;-0.0;0.0}dB");
            if (Root.Player.HasTrackC) parts.Add($"C {GainCDb:+0.0;-0.0;0.0}dB");
            LoudnessMatchBadge = string.Join("  •  ", parts);
        }
        else
        {
            LoudnessMatchBadge = "MATCH LOCK OFF — Cảnh báo Loudness Bias khi so sánh A/B!";
        }
    }

    private void ApplyEvaluationView(ClubQcReportDto report)
    {
        string key = IsStageBenchmark ? "stage" : "club";
        ClubBenchmarkEvaluationDto? eval = null;
        if (report.Evaluations is not null)
            report.Evaluations.TryGetValue(key, out eval);

        string verdict = eval?.Verdict ?? report.Verdict;
        int score = eval?.Score ?? report.Score;
        var rows = eval?.Rows ?? report.QcRows;
        var warns = eval?.Warnings ?? report.QcWarnings;

        VerdictText = verdict;
        ScoreText = $"{score} / 100";
        IsVerdictPass = verdict.Contains("READY", StringComparison.OrdinalIgnoreCase);
        IsVerdictWarn = verdict.Contains("CAUTION", StringComparison.OrdinalIgnoreCase);
        IsVerdictFail = !IsVerdictPass && !IsVerdictWarn;

        QcRows.Clear();
        foreach (var r in rows)
            QcRows.Add(r);

        File1Header = string.IsNullOrWhiteSpace(report.File1Header) ? "FILE 1 (A)" : report.File1Header;
        File2Header = string.IsNullOrWhiteSpace(report.File2Header) ? "FILE 2 (C/B)" : report.File2Header;
        File1Label = string.IsNullOrWhiteSpace(report.File1Label) ? "—" : report.File1Label;
        File2Label = string.IsNullOrWhiteSpace(report.File2Label) ? "—" : report.File2Label;

        ComparisonRows.Clear();
        if (report.ComparisonRows is not null)
        {
            foreach (var cr in report.ComparisonRows)
                ComparisonRows.Add(cr);
        }

        QcWarnings.Clear();
        foreach (var w in warns)
            QcWarnings.Add(new QcWarningCardViewModel(w, JumpToWarningRecommendation));
        HasNoWarnings = QcWarnings.Count == 0;
    }

    private void JumpToWarningRecommendation(ClubQcWarningDto warning)
    {
        // 1. Activate recommended STUDIO / STAGE / CLUB environment (legacy v2 IDs are remapped)
        string targetId = ClubStagePresetService.MapLegacyPresetId(warning.RecommendedPresetId);
        var targetPad = Environments
            .FirstOrDefault(p => string.Equals(p.Preset.Id, targetId, StringComparison.OrdinalIgnoreCase));
        if (targetPad is not null)
            OnSpeakerPadSelected(targetPad);

        // 2. Activate recommended Diagnostic Solo filter
        DiagnosticMode = warning.RecommendedSolo?.ToLowerInvariant() switch
        {
            "sub_150" => DiagnosticSoloMode.SoloSub150,
            "kick_sub" => DiagnosticSoloMode.KickSub30To120,
            "harshness" => DiagnosticSoloMode.HarshnessFocus,
            "mono" => DiagnosticSoloMode.MonoSum,
            "side" => DiagnosticSoloMode.SideOnly,
            _ => DiagnosticSoloMode.Full,
        };

        // 3. Jump straight into Peak Drop loop and start playback if paused!
        if (DropEndSec > DropStartSec + 1.0)
        {
            IsDropLoopActive = true;
            Root.Player.SetLoopRegion(true, DropStartSec, DropEndSec, jumpToStart: true);
        }
        if (!Root.Player.IsPlaying)
            Root.Player.TogglePlayPause();

        Root.SyncPlayerUiState();
    }

    // =========================================================================
    // TRUE DOUBLE-BLIND A/B SHOOTOUT CONTROLLER
    // =========================================================================

    [RelayCommand]
    private async Task StartBlindTestAsync()
    {
        // Need at least 2 distinct loaded tracks (prefer A vs C; fallback A vs B, or B vs C)
        AudioSlot first, second;
        if (Root.Player.HasTrackA && Root.Player.HasTrackC)
        {
            first = AudioSlot.OriginalA;
            second = AudioSlot.MasterC;
        }
        else if (Root.Player.HasTrackA && Root.Player.HasTrackB)
        {
            first = AudioSlot.OriginalA;
            second = AudioSlot.Vexal48kB;
        }
        else if (Root.Player.HasTrackB && Root.Player.HasTrackC)
        {
            first = AudioSlot.Vexal48kB;
            second = AudioSlot.MasterC;
        }
        else
        {
            BlindSummaryText = "Cần nạp ít nhất 2 phiên bản (ví dụ Slot A: Original và Slot C: Mastered) để chạy Blind A/B Test!";
            return;
        }

        // Force QC scan & Loudness Match Lock so loudness bias cannot spoil the blind shootout!
        if (!HasQcReport)
            await RunQcScanAsync();

        IsLoudnessMatchLocked = true;
        ApplyLoudnessMatchingToPlayer();

        IsBlindModeActive = true;
        IsBlindRevealed = false;
        Root.IsBlindModeActive = true;
        ShuffleBlindAssignment(first, second);

        BlindSummaryText = $"Vòng #{_blindRoundCounter + 1} đang ẩn danh (Đã khóa Loudness Match). Hãy chuyển qua lại X / Y trên loa Club/Stage rồi bình chọn!";
    }

    private void ShuffleBlindAssignment(AudioSlot a, AudioSlot b)
    {
        bool swap = RandomNumberGenerator.GetInt32(0, 2) == 1;
        _blindSlotX = swap ? b : a;
        _blindSlotY = swap ? a : b;
        ListenBlindX();
    }

    [RelayCommand]
    private void ListenBlindX()
    {
        if (!IsBlindModeActive) return;
        IsListeningBlindX = true;
        Root.Player.BlindActiveLabel = "SOURCE X";
        Root.Player.IsBlindMaskActive = !IsBlindRevealed;
        Root.Player.SwitchSlot(_blindSlotX);
        if (!Root.Player.IsPlaying)
            Root.Player.TogglePlayPause();
        Root.SyncPlayerUiState();
    }

    [RelayCommand]
    private void ListenBlindY()
    {
        if (!IsBlindModeActive) return;
        IsListeningBlindX = false;
        Root.Player.BlindActiveLabel = "SOURCE Y";
        Root.Player.IsBlindMaskActive = !IsBlindRevealed;
        Root.Player.SwitchSlot(_blindSlotY);
        if (!Root.Player.IsPlaying)
            Root.Player.TogglePlayPause();
        Root.SyncPlayerUiState();
    }

    [RelayCommand]
    private void VoteBlindX() => RecordBlindVote(choseX: true);

    [RelayCommand]
    private void VoteBlindY() => RecordBlindVote(choseX: false);

    private void RecordBlindVote(bool choseX)
    {
        if (!IsBlindModeActive) return;
        _blindRoundCounter++;
        _blindTotalVotes++;

        AudioSlot chosenSlot = choseX ? _blindSlotX : _blindSlotY;
        AudioSlot otherSlot = choseX ? _blindSlotY : _blindSlotX;
        bool preferredProcessed = chosenSlot > otherSlot; // MasterC (2) > Vexal48kB (1) > OriginalA (0)
        if (preferredProcessed)
            _blindProcessedWins++;

        string speakerName = IsStudioBypass ? "RAW Bypass" : (_activePreset?.ShortName ?? "Monitor");
        string winnerName = SlotFriendlyName(chosenSlot);

        BlindHistory.Insert(0, new BlindTestRoundResult(
            _blindRoundCounter,
            speakerName,
            choseX ? "X" : "Y",
            IsBlindRevealed ? winnerName : "??? (ẨN)",
            winnerName,
            preferredProcessed));

        // Automatically re-shuffle X/Y for the next blind round!
        ShuffleBlindAssignment(_blindSlotX, _blindSlotY);
        BlindSummaryText = $"Đã ghi nhận {_blindTotalVotes} lượt vote mù (Đã tự xáo trộn lại X/Y cho vòng #{_blindRoundCounter + 1}). Bấm REVEAL để mở kết quả!";
    }

    [RelayCommand]
    private void RevealBlindResults()
    {
        if (!IsBlindModeActive) return;
        IsBlindRevealed = true;
        Root.Player.IsBlindMaskActive = false;
        Root.IsBlindModeActive = false;
        Root.SyncPlayerUiState();

        for (int i = 0; i < BlindHistory.Count; i++)
        {
            var r = BlindHistory[i];
            BlindHistory[i] = r with { DisplayWinnerName = r.TrueWinnerName };
        }

        string xName = SlotFriendlyName(_blindSlotX);
        string yName = SlotFriendlyName(_blindSlotY);

        if (_blindTotalVotes > 0)
        {
            int pct = (int)Math.Round(100.0 * _blindProcessedWins / _blindTotalVotes);
            BlindSummaryText = $"KẾT QUẢ MỞ MÙ: X hiện tại = [{xName}]  |  Y hiện tại = [{yName}]  •  Bản xử lý thắng {_blindProcessedWins}/{_blindTotalVotes} vòng ({pct}%)!";
        }
        else
        {
            BlindSummaryText = $"ĐÃ MỞ MÙ: SOURCE X = [{xName}]  |  SOURCE Y = [{yName}].";
        }
    }

    [RelayCommand]
    public void ExitBlindTest()
    {
        IsBlindModeActive = false;
        IsBlindRevealed = false;
        Root.IsBlindModeActive = false;
        Root.Player.IsBlindMaskActive = false;
        _blindRoundCounter = 0;
        _blindProcessedWins = 0;
        _blindTotalVotes = 0;
        BlindHistory.Clear();
        BlindSummaryText = "Ẩn nhãn Original / Mastered thành X / Y, tự khóa Loudness Match ±0.1 LUFS để nghe mù khách quan.";
        Root.SyncPlayerUiState();
    }

    private static string SlotFriendlyName(AudioSlot s) => s switch
    {
        AudioSlot.OriginalA => "A: Original",
        AudioSlot.Vexal48kB => "B: AI 48kHz",
        AudioSlot.MasterC => "C: Club Master",
        _ => "Track",
    };

    private void PushSimulatorParams()
    {
        bool simOn = !IsStudioBypass && _activePreset is not null;

        FfiSpeakerEqBand eq0 = default, eq1 = default, eq2 = default, eq3 = default;
        float makeupDb = 0f;
        float cf = 0f;

        if (simOn)
        {
            var p = _activePreset!;
            var bands = p.SpeakerEq;
            if (bands.Count > 0) eq0 = bands[0].ToFfi();
            if (bands.Count > 1) eq1 = bands[1].ToFfi();
            if (bands.Count > 2) eq2 = bands[2].ToFfi();
            if (bands.Count > 3) eq3 = bands[3].ToFfi();

            // Loudness-neutral wet trim: exact blended-power ratio vs the calibrated default wet
            double w = Math.Clamp(WetPercent / 100.0, 0.0, 1.0);
            float wetDeltaDb = (float)(-10.0 * Math.Log10(Math.Max(1e-6, p.BlendedPower(w)) / Math.Max(1e-6, p.BlendedPower(p.WetRatio))));
            float extraPaDriveComp = (IsPaLimiterEnabled && !p.PaLimiterEnabled)
                ? -(float)(PaDriveDb * 0.72)
                : (IsPaLimiterEnabled && p.PaLimiterEnabled)
                    ? -(float)((PaDriveDb - p.PaDriveDb) * 0.72)
                    : 0f;
            makeupDb = p.MakeupGainDb + wetDeltaDb + extraPaDriveComp;

            // Headphones: preset crossfeed (head-shadow + ITD). Loudspeakers: none (the room does it).
            cf = IsHeadphoneMode ? (p.Crossfeed > 0.01f ? p.Crossfeed : 0.15f) : 0f;
        }

        var ffi = new FfiClubStageParams
        {
            SimEnabled = simOn ? 1 : 0,
            DiagnosticMode = (int)DiagnosticMode,
            WetRatio = (float)Math.Clamp(WetPercent / 100.0, 0.0, 1.0),
            MakeupGainDb = makeupDb,
            Crossfeed = cf,
            PaLimiterEnabled = (simOn && IsPaLimiterEnabled) ? 1 : 0,
            PaDriveDb = (float)PaDriveDb,
            PaCeilingDb = _activePreset?.PaCeilingDb ?? OutputSafetyCeilingDb,
            AirLpfHz = ActiveAirLpfHz,
            Eq0 = eq0,
            Eq1 = eq1,
            Eq2 = eq2,
            Eq3 = eq3,
            AirShelfDb = ActiveAirShelfDb,
            ToneTrimDb = ToneTrimDb,
            HeadroomDb = (IsSafeHeadroom && (_isTabActive || simOn)) ? SafeHeadroomDb : 0f,
            SafetyLimiterEnabled = 1,
            SafetyCeilingDb = OutputSafetyCeilingDb,
        };

        Root.Player.ConfigureClubStageSim(ffi);
    }
}

using System;
using System.Collections.Generic;
using System.Globalization;
using VexalDSP.Studio.Models;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;

namespace VexalDSP.Studio.ViewModels;

public sealed partial class MiniBarViewModel : ObservableObject
{
    public MainWindowViewModel Root { get; }
    public MiniBarSettings Settings { get; }

    public event Action? DockGeometryRequested;
    public event Action? ModuleLayoutChanged;
    public event Action? RestoreFullStudioRequested;
    public event Action? ExitApplicationRequested;
    public event Action<bool>? MainWindowVisibilityPolicyChanged;

    public IReadOnlyList<string> SpectrumThemeOptions { get; } = new[]
    {
        "Ice",
        "Magma",
        "Multiband",
        "Mono",
        "Heat",
    };

    public IReadOnlyList<string> SpectrumDrawStyleOptions { get; } = new[]
    {
        "Curve + Fill",
        "Bars",
        "Line Only",
    };

    public IReadOnlyList<string> VectorStyleOptions { get; } = new[]
    {
        "Phase Wheel (Audition)",
        "Lissajous Dots (MiniMeters)",
    };

    [ObservableProperty] private MiniBarDockPreset _dockPreset;
    [ObservableProperty] private bool _alwaysOnTop;
    [ObservableProperty] private double _windowOpacity;
    [ObservableProperty] private bool _fullWidthEdgeBar;
    [ObservableProperty] private bool _hideMainWindowInMiniMode;
    [ObservableProperty] private bool _autoEnableLoopbackIfIdle;

    // -1 = Multi-module bar, 0..5 = Single module focus widget
    [ObservableProperty] private int _focusedModuleIndex = -1;

    // Per-module visibility in multi-module mode
    [ObservableProperty] private bool _showWaveform;
    [ObservableProperty] private bool _showLufs;
    [ObservableProperty] private bool _showSpectrogram;
    [ObservableProperty] private bool _showVectorscope;
    [ObservableProperty] private bool _showOscilloscope;
    [ObservableProperty] private bool _showSpectrum;

    // Per-module visual customization
    [ObservableProperty] private bool _compactLufsStyle;
    [ObservableProperty] private bool _showSpectrogramGrid;
    [ObservableProperty] private bool _useLogSpectrogram;
    [ObservableProperty] private bool _useMiniMetersVectorscope;
    [ObservableProperty] private bool _showOscBadge;
    [ObservableProperty] private int _spectrumThemeIndex;
    [ObservableProperty] private int _spectrumDrawStyle;
    [ObservableProperty] private bool _useLogSpectrum;
    [ObservableProperty] private bool _showSpectrumGrid;
    [ObservableProperty] private bool _showSpectrumPeakHold;
    [ObservableProperty] private bool _compactSpectrumMode;

    private bool _suppressSave;

    public bool IsSingleModuleMode => FocusedModuleIndex >= 0;
    public bool IsFocusAll => FocusedModuleIndex < 0;
    public bool IsFocusWave => FocusedModuleIndex == 0;
    public bool IsFocusLufs => FocusedModuleIndex == 1;
    public bool IsFocusSpec => FocusedModuleIndex == 2;
    public bool IsFocusPhase => FocusedModuleIndex == 3;
    public bool IsFocusOsc => FocusedModuleIndex == 4;
    public bool IsFocusSpectrum => FocusedModuleIndex == 5;

    public bool EffectiveShowWaveform => FocusedModuleIndex < 0 ? ShowWaveform : FocusedModuleIndex == 0;
    public bool EffectiveShowLufs => FocusedModuleIndex < 0 ? ShowLufs : FocusedModuleIndex == 1;
    public bool EffectiveShowSpectrogram => FocusedModuleIndex < 0 ? ShowSpectrogram : FocusedModuleIndex == 2;
    public bool EffectiveShowVectorscope => FocusedModuleIndex < 0 ? ShowVectorscope : FocusedModuleIndex == 3;
    public bool EffectiveShowOscilloscope => FocusedModuleIndex < 0 ? ShowOscilloscope : FocusedModuleIndex == 4;
    public bool EffectiveShowSpectrum => FocusedModuleIndex < 0 ? ShowSpectrum : FocusedModuleIndex == 5;

    public string FocusModeBadgeLabel => FocusedModuleIndex switch
    {
        0 => "WAVE",
        1 => "LUFS",
        2 => "SPEC",
        3 => "PHASE",
        4 => "OSC",
        5 => "RTA",
        _ => "6-IN-1",
    };

    public int VectorStyleIndex
    {
        get => UseMiniMetersVectorscope ? 1 : 0;
        set
        {
            bool next = value == 1;
            if (UseMiniMetersVectorscope != next)
                UseMiniMetersVectorscope = next;
        }
    }

    public bool UseLinearSpectrum => !UseLogSpectrum;

    public bool IsPresetBottomBar => DockPreset == MiniBarDockPreset.BottomBar;
    public bool IsPresetBottomRight => DockPreset == MiniBarDockPreset.BottomRight;
    public bool IsPresetBottomLeft => DockPreset == MiniBarDockPreset.BottomLeft;
    public bool IsPresetTopBar => DockPreset == MiniBarDockPreset.TopBar;
    public bool IsPresetTopRight => DockPreset == MiniBarDockPreset.TopRight;
    public bool IsPresetTopLeft => DockPreset == MiniBarDockPreset.TopLeft;
    public bool IsPresetFreeFloat => DockPreset == MiniBarDockPreset.FreeFloat;

    public string DockPresetShortLabel => DockPreset switch
    {
        MiniBarDockPreset.BottomBar => "BOTTOM",
        MiniBarDockPreset.BottomRight => "BOT-R",
        MiniBarDockPreset.BottomLeft => "BOT-L",
        MiniBarDockPreset.TopBar => "TOP",
        MiniBarDockPreset.TopRight => "TOP-R",
        MiniBarDockPreset.TopLeft => "TOP-L",
        _ => "FLOAT",
    };

    public bool IsOpacity100 => WindowOpacity >= 0.96;
    public bool IsOpacity90 => WindowOpacity is >= 0.85 and < 0.96;
    public bool IsOpacity80 => WindowOpacity is >= 0.75 and < 0.85;
    public bool IsOpacity70 => WindowOpacity < 0.75;

    public MiniBarViewModel(MainWindowViewModel root)
    {
        Root = root;
        Settings = MiniBarSettings.Load();

        _suppressSave = true;
        _dockPreset = Settings.DockPreset;
        _alwaysOnTop = Settings.AlwaysOnTop;
        _windowOpacity = Settings.Opacity;
        _fullWidthEdgeBar = Settings.FullWidthEdgeBar;
        _hideMainWindowInMiniMode = Settings.HideMainWindowInMiniMode;
        _autoEnableLoopbackIfIdle = Settings.AutoEnableLoopbackIfIdle;
        _focusedModuleIndex = Settings.FocusedModuleIndex;

        _showWaveform = Settings.ShowWaveform;
        _showLufs = Settings.ShowLufs;
        _showSpectrogram = Settings.ShowSpectrogram;
        _showVectorscope = Settings.ShowVectorscope;
        _showOscilloscope = Settings.ShowOscilloscope;
        _showSpectrum = Settings.ShowSpectrum;

        _compactLufsStyle = Settings.CompactLufsStyle;
        _showSpectrogramGrid = Settings.ShowSpectrogramGrid;
        _useLogSpectrogram = Settings.UseLogSpectrogram;
        _useMiniMetersVectorscope = Settings.UseMiniMetersVectorscope;
        _showOscBadge = Settings.ShowOscBadge;
        _spectrumThemeIndex = Settings.SpectrumThemeIndex;
        _spectrumDrawStyle = Settings.SpectrumDrawStyle;
        _useLogSpectrum = Settings.UseLogSpectrum;
        _showSpectrumGrid = Settings.ShowSpectrumGrid;
        _showSpectrumPeakHold = Settings.ShowSpectrumPeakHold;
        _compactSpectrumMode = Settings.CompactSpectrumMode;
        _suppressSave = false;
    }

    private void SaveSettings()
    {
        if (_suppressSave) return;
        Settings.SchemaVersion = MiniBarSettings.CurrentSchemaVersion;
        Settings.DockPreset = DockPreset;
        Settings.AlwaysOnTop = AlwaysOnTop;
        Settings.Opacity = WindowOpacity;
        Settings.FullWidthEdgeBar = FullWidthEdgeBar;
        Settings.HideMainWindowInMiniMode = HideMainWindowInMiniMode;
        Settings.AutoEnableLoopbackIfIdle = AutoEnableLoopbackIfIdle;
        Settings.FocusedModuleIndex = FocusedModuleIndex;

        Settings.ShowWaveform = ShowWaveform;
        Settings.ShowLufs = ShowLufs;
        Settings.ShowSpectrogram = ShowSpectrogram;
        Settings.ShowVectorscope = ShowVectorscope;
        Settings.ShowOscilloscope = ShowOscilloscope;
        Settings.ShowSpectrum = ShowSpectrum;

        Settings.CompactLufsStyle = CompactLufsStyle;
        Settings.ShowSpectrogramGrid = ShowSpectrogramGrid;
        Settings.UseLogSpectrogram = UseLogSpectrogram;
        Settings.UseMiniMetersVectorscope = UseMiniMetersVectorscope;
        Settings.ShowOscBadge = ShowOscBadge;
        Settings.SpectrumThemeIndex = SpectrumThemeIndex;
        Settings.SpectrumDrawStyle = SpectrumDrawStyle;
        Settings.UseLogSpectrum = UseLogSpectrum;
        Settings.ShowSpectrumGrid = ShowSpectrumGrid;
        Settings.ShowSpectrumPeakHold = ShowSpectrumPeakHold;
        Settings.CompactSpectrumMode = CompactSpectrumMode;
        Settings.Save();
    }

    public void UpdatePersistedBounds(double width, double height, int x, int y, MiniBarDockPreset? overridePreset = null)
    {
        if (IsSingleModuleMode)
        {
            Settings.SingleWidgetWidth = Math.Clamp(width, 180.0, 1400.0);
            Settings.SingleWidgetHeight = Math.Clamp(height, 120.0, 620.0);
        }
        else
        {
            Settings.BarWidth = Math.Clamp(width, 420.0, 3840.0);
            Settings.BarHeight = Math.Clamp(height, 52.0, 560.0);
        }

        Settings.FreePosX = x;
        Settings.FreePosY = y;
        if (overridePreset.HasValue && overridePreset.Value != DockPreset)
        {
            _suppressSave = true;
            DockPreset = overridePreset.Value;
            _suppressSave = false;
        }
        SaveSettings();
    }

    public void UpdateColumnWeights(double[] weights)
    {
        if (weights.Length != 6) return;
        for (int i = 0; i < 6; i++)
            Settings.ColumnWeights[i] = Math.Clamp(weights[i], 0.35, 12.0);
        SaveSettings();
    }

    partial void OnDockPresetChanged(MiniBarDockPreset value)
    {
        OnPropertyChanged(nameof(IsPresetBottomBar));
        OnPropertyChanged(nameof(IsPresetBottomRight));
        OnPropertyChanged(nameof(IsPresetBottomLeft));
        OnPropertyChanged(nameof(IsPresetTopBar));
        OnPropertyChanged(nameof(IsPresetTopRight));
        OnPropertyChanged(nameof(IsPresetTopLeft));
        OnPropertyChanged(nameof(IsPresetFreeFloat));
        OnPropertyChanged(nameof(DockPresetShortLabel));
        SaveSettings();
    }

    partial void OnFocusedModuleIndexChanged(int value)
    {
        OnPropertyChanged(nameof(IsSingleModuleMode));
        OnPropertyChanged(nameof(IsFocusAll));
        OnPropertyChanged(nameof(IsFocusWave));
        OnPropertyChanged(nameof(IsFocusLufs));
        OnPropertyChanged(nameof(IsFocusSpec));
        OnPropertyChanged(nameof(IsFocusPhase));
        OnPropertyChanged(nameof(IsFocusOsc));
        OnPropertyChanged(nameof(IsFocusSpectrum));
        OnPropertyChanged(nameof(FocusModeBadgeLabel));
        NotifyEffectiveVisibility();
        SaveSettings();
        ModuleLayoutChanged?.Invoke();
        DockGeometryRequested?.Invoke();
    }

    private void NotifyEffectiveVisibility()
    {
        OnPropertyChanged(nameof(EffectiveShowWaveform));
        OnPropertyChanged(nameof(EffectiveShowLufs));
        OnPropertyChanged(nameof(EffectiveShowSpectrogram));
        OnPropertyChanged(nameof(EffectiveShowVectorscope));
        OnPropertyChanged(nameof(EffectiveShowOscilloscope));
        OnPropertyChanged(nameof(EffectiveShowSpectrum));
    }

    partial void OnAlwaysOnTopChanged(bool value) => SaveSettings();

    partial void OnWindowOpacityChanged(double value)
    {
        OnPropertyChanged(nameof(IsOpacity100));
        OnPropertyChanged(nameof(IsOpacity90));
        OnPropertyChanged(nameof(IsOpacity80));
        OnPropertyChanged(nameof(IsOpacity70));
        SaveSettings();
    }

    partial void OnFullWidthEdgeBarChanged(bool value)
    {
        SaveSettings();
        DockGeometryRequested?.Invoke();
    }

    partial void OnHideMainWindowInMiniModeChanged(bool value)
    {
        SaveSettings();
        MainWindowVisibilityPolicyChanged?.Invoke(value);
    }

    partial void OnAutoEnableLoopbackIfIdleChanged(bool value) => SaveSettings();
    partial void OnCompactLufsStyleChanged(bool value) => SaveSettings();
    partial void OnShowSpectrogramGridChanged(bool value) => SaveSettings();
    partial void OnUseLogSpectrogramChanged(bool value) => SaveSettings();
    partial void OnShowOscBadgeChanged(bool value) => SaveSettings();
    partial void OnSpectrumThemeIndexChanged(int value) => SaveSettings();
    partial void OnSpectrumDrawStyleChanged(int value) => SaveSettings();
    partial void OnShowSpectrumGridChanged(bool value) => SaveSettings();
    partial void OnShowSpectrumPeakHoldChanged(bool value) => SaveSettings();
    partial void OnCompactSpectrumModeChanged(bool value) => SaveSettings();

    partial void OnUseLogSpectrumChanged(bool value)
    {
        OnPropertyChanged(nameof(UseLinearSpectrum));
        SaveSettings();
    }

    partial void OnUseMiniMetersVectorscopeChanged(bool value)
    {
        OnPropertyChanged(nameof(VectorStyleIndex));
        SaveSettings();
    }

    partial void OnShowWaveformChanged(bool value) { NotifyEffectiveVisibility(); SaveSettings(); ModuleLayoutChanged?.Invoke(); }
    partial void OnShowLufsChanged(bool value) { NotifyEffectiveVisibility(); SaveSettings(); ModuleLayoutChanged?.Invoke(); }
    partial void OnShowSpectrogramChanged(bool value) { NotifyEffectiveVisibility(); SaveSettings(); ModuleLayoutChanged?.Invoke(); }
    partial void OnShowVectorscopeChanged(bool value) { NotifyEffectiveVisibility(); SaveSettings(); ModuleLayoutChanged?.Invoke(); }
    partial void OnShowOscilloscopeChanged(bool value) { NotifyEffectiveVisibility(); SaveSettings(); ModuleLayoutChanged?.Invoke(); }
    partial void OnShowSpectrumChanged(bool value) { NotifyEffectiveVisibility(); SaveSettings(); ModuleLayoutChanged?.Invoke(); }

    private int VisibleModuleCount =>
        (ShowWaveform ? 1 : 0) +
        (ShowLufs ? 1 : 0) +
        (ShowSpectrogram ? 1 : 0) +
        (ShowVectorscope ? 1 : 0) +
        (ShowOscilloscope ? 1 : 0) +
        (ShowSpectrum ? 1 : 0);

    [RelayCommand]
    private void RestoreFullStudio() => RestoreFullStudioRequested?.Invoke();

    [RelayCommand]
    private void ExitApplication() => ExitApplicationRequested?.Invoke();

    [RelayCommand]
    private void SetFocusedModule(string indexStr)
    {
        if (!int.TryParse(indexStr, out int idx)) return;
        idx = Math.Clamp(idx, -1, 5);

        // When entering single-module corner widget from a full-width edge bar, snap nicely to BottomRight
        if (idx >= 0 && FocusedModuleIndex < 0 && DockPreset is MiniBarDockPreset.BottomBar or MiniBarDockPreset.TopBar)
        {
            _suppressSave = true;
            DockPreset = DockPreset == MiniBarDockPreset.TopBar
                ? MiniBarDockPreset.TopRight
                : MiniBarDockPreset.BottomRight;
            _suppressSave = false;
        }

        FocusedModuleIndex = idx;
    }

    [RelayCommand]
    private void SelectDockPreset(string presetKey)
    {
        MiniBarDockPreset preset = presetKey switch
        {
            "BottomRight" => MiniBarDockPreset.BottomRight,
            "BottomLeft" => MiniBarDockPreset.BottomLeft,
            "TopBar" => MiniBarDockPreset.TopBar,
            "TopRight" => MiniBarDockPreset.TopRight,
            "TopLeft" => MiniBarDockPreset.TopLeft,
            "FreeFloat" => MiniBarDockPreset.FreeFloat,
            _ => MiniBarDockPreset.BottomBar,
        };
        DockPreset = preset;
        DockGeometryRequested?.Invoke();
    }

    [RelayCommand]
    private void CycleDockPreset()
    {
        DockPreset = DockPreset switch
        {
            MiniBarDockPreset.BottomBar => MiniBarDockPreset.BottomRight,
            MiniBarDockPreset.BottomRight => MiniBarDockPreset.BottomLeft,
            MiniBarDockPreset.BottomLeft => MiniBarDockPreset.TopBar,
            MiniBarDockPreset.TopBar => MiniBarDockPreset.TopRight,
            MiniBarDockPreset.TopRight => MiniBarDockPreset.TopLeft,
            _ => MiniBarDockPreset.BottomBar,
        };
        DockGeometryRequested?.Invoke();
    }

    [RelayCommand]
    private void ToggleLiveSource()
    {
        if (Root.TestLab.IsLiveSystemAudio)
            Root.TestLab.SelectFileSourceCommand.Execute(null);
        else
            Root.TestLab.SelectLiveSystemAudioCommand.Execute(null);
    }

    [RelayCommand]
    private void TogglePlayPause() => Root.TogglePlayPauseCommand.Execute(null);

    [RelayCommand]
    private void ToggleFreeze() => Root.TestLab.IsFrozen = !Root.TestLab.IsFrozen;

    [RelayCommand]
    private void ResetMeters() => Root.ResetMeterClip();

    [RelayCommand]
    private void ToggleTopmost() => AlwaysOnTop = !AlwaysOnTop;

    [RelayCommand]
    private void ToggleFullWidthEdge() => FullWidthEdgeBar = !FullWidthEdgeBar;

    [RelayCommand]
    private void ToggleHideMainWindow() => HideMainWindowInMiniMode = !HideMainWindowInMiniMode;

    [RelayCommand]
    private void ToggleAutoLoopback() => AutoEnableLoopbackIfIdle = !AutoEnableLoopbackIfIdle;

    [RelayCommand]
    private void ToggleLogSpectrum() => UseLogSpectrum = !UseLogSpectrum;

    [RelayCommand]
    private void ToggleMiniMetersVectorscope() => UseMiniMetersVectorscope = !UseMiniMetersVectorscope;

    [RelayCommand]
    private void SetOpacity(string opacityStr)
    {
        if (double.TryParse(opacityStr, NumberStyles.Float, CultureInfo.InvariantCulture, out double val))
            WindowOpacity = Math.Clamp(val, 0.55, 1.0);
    }

    [RelayCommand]
    private void ToggleModule(string moduleName)
    {
        if (IsSingleModuleMode)
            FocusedModuleIndex = -1;

        bool turningOff = moduleName switch
        {
            "Waveform" => ShowWaveform,
            "Lufs" => ShowLufs,
            "Spectrogram" => ShowSpectrogram,
            "Vectorscope" => ShowVectorscope,
            "Oscilloscope" => ShowOscilloscope,
            "Spectrum" => ShowSpectrum,
            _ => false,
        };

        // Always keep at least one meter module visible
        if (turningOff && VisibleModuleCount <= 1)
            return;

        switch (moduleName)
        {
            case "Waveform": ShowWaveform = !ShowWaveform; break;
            case "Lufs": ShowLufs = !ShowLufs; break;
            case "Spectrogram": ShowSpectrogram = !ShowSpectrogram; break;
            case "Vectorscope": ShowVectorscope = !ShowVectorscope; break;
            case "Oscilloscope": ShowOscilloscope = !ShowOscilloscope; break;
            case "Spectrum": ShowSpectrum = !ShowSpectrum; break;
        }
    }

    [RelayCommand]
    private void ResetColumnProportions()
    {
        Settings.ColumnWeights = new[] { 4.50, 0.72, 0.95, 1.15, 1.08, 1.60 };
        SaveSettings();
        ModuleLayoutChanged?.Invoke();
    }

    [RelayCommand]
    private void ResetDefaultLayout()
    {
        _suppressSave = true;
        Settings.BarWidth = 1280.0;
        Settings.BarHeight = 96.0;
        Settings.SingleWidgetWidth = 340.0;
        Settings.SingleWidgetHeight = 250.0;
        Settings.ColumnWeights = new[] { 4.50, 0.72, 0.95, 1.15, 1.08, 1.60 };
        FocusedModuleIndex = -1;
        FullWidthEdgeBar = true;
        DockPreset = MiniBarDockPreset.BottomBar;
        AlwaysOnTop = true;
        WindowOpacity = 1.0;
        ShowWaveform = true;
        ShowLufs = true;
        ShowSpectrogram = true;
        ShowVectorscope = true;
        ShowOscilloscope = true;
        ShowSpectrum = true;
        CompactLufsStyle = true;
        ShowSpectrogramGrid = false;
        UseLogSpectrogram = false;
        UseMiniMetersVectorscope = false;
        ShowOscBadge = true;
        SpectrumThemeIndex = 2;
        SpectrumDrawStyle = 0;
        UseLogSpectrum = false;
        ShowSpectrumGrid = false;
        ShowSpectrumPeakHold = false;
        CompactSpectrumMode = true;
        _suppressSave = false;
        SaveSettings();
        ModuleLayoutChanged?.Invoke();
        DockGeometryRequested?.Invoke();
    }
}

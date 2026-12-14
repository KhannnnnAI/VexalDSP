using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.Linq;
using System.Threading.Tasks;
using Avalonia.Threading;
using VexalDSP.Studio.Models;
using VexalDSP.Studio.Services;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;

namespace VexalDSP.Studio.ViewModels;

public sealed record LatencyOption(int LatencyMs, string Label)
{
    public override string ToString() => Label;
}

public sealed partial class AudioOutputRoutingViewModel : ObservableObject, IDisposable
{
    private readonly MainWindowViewModel _root;
    private readonly AudioDeviceNotificationWatcher _deviceWatcher;
    private bool _suppressApply;
    private bool _disposed;

    public ObservableCollection<AudioOutputDeviceInfo> WasapiDevices { get; } = new();
    public ObservableCollection<AudioOutputDeviceInfo> SecondaryDevices { get; } = new();
    public ObservableCollection<AudioOutputDeviceInfo> AsioDrivers { get; } = new();
    public ObservableCollection<AudioChannelPairOption> AsioChannelPairs { get; } = new();

    public IReadOnlyList<LatencyOption> LatencyOptions { get; } = new[]
    {
        new LatencyOption(10, "10 ms (Ultra-Low)"),
        new LatencyOption(15, "15 ms (DJ Live)"),
        new LatencyOption(25, "25 ms (Studio Std)"),
        new LatencyOption(40, "40 ms (Balanced)"),
        new LatencyOption(60, "60 ms (Safe)"),
        new LatencyOption(100, "100 ms (Bluetooth)"),
    };

    [ObservableProperty] private AudioDriverMode _driverMode = AudioDriverMode.WasapiShared;
    [ObservableProperty] private AudioOutputDeviceInfo? _selectedMasterWasapi;
    [ObservableProperty] private AudioOutputDeviceInfo? _selectedAsioDriver;
    [ObservableProperty] private AudioChannelPairOption? _selectedAsioChannelPair;
    [ObservableProperty] private LatencyOption? _selectedLatency;
    [ObservableProperty] private bool _masterMono;

    // Optional Secondary / Booth / Headphones Dual-Output (Rekordbox style)
    [ObservableProperty] private bool _secondaryEnabled;
    [ObservableProperty] private AudioOutputDeviceInfo? _selectedSecondaryDevice;
    [ObservableProperty] private double _secondaryVolumePercent = 85.0;
    [ObservableProperty] private bool _secondaryMono;
    [ObservableProperty] private bool _secondaryBypassClubSim = true;

    [ObservableProperty] private bool _hasAsioDrivers;
    [ObservableProperty] private bool _isTestingTone;
    [ObservableProperty] private string _topbarBadgeText = "OUT: System Default • WASAPI";
    [ObservableProperty] private string _routingStatusText = "Sẵn sàng — Chọn thiết bị Master Out (Loa/DAC/DJ Controller) hoặc bật thêm Booth/Headphone Dual-Out.";

    public bool IsWasapiShared => DriverMode == AudioDriverMode.WasapiShared;
    public bool IsWasapiExclusive => DriverMode == AudioDriverMode.WasapiExclusive;
    public bool IsAsioMode => DriverMode == AudioDriverMode.Asio;
    public bool IsWasapiAny => !IsAsioMode;
    public string SecondaryVolumeText => $"{SecondaryVolumePercent:F0}%";
    public bool HasDualOutActive => SecondaryEnabled && SelectedSecondaryDevice is not null;

    public AudioOutputRoutingViewModel(MainWindowViewModel root)
    {
        _root = root;
        _deviceWatcher = new AudioDeviceNotificationWatcher();
        _deviceWatcher.DevicesChanged += () => Dispatcher.UIThread.Post(() =>
        {
            if (!_disposed)
                RefreshDevicesCore(applyToPlayer: false);
        });
        _deviceWatcher.DefaultRenderDeviceChanged += _ => Dispatcher.UIThread.Post(() =>
        {
            if (_disposed) return;
            _root.Loopback.HandleSystemDefaultDeviceChanged();
            RefreshDevicesCore(applyToPlayer: false);
            // If following "System Default", seamlessly hot-swap all 3 engines to the new Windows default device!
            if (DriverMode != AudioDriverMode.Asio && string.IsNullOrEmpty(SelectedMasterWasapi?.Id))
                PushConfigToPlayer(forceReinit: true);
        });

        _suppressApply = true;
        try
        {
            SelectedLatency = LatencyOptions[2]; // 25 ms Studio Std
            foreach (var pair in AudioDeviceEnumeratorService.BuildChannelPairs(8))
                AsioChannelPairs.Add(pair);
            SelectedAsioChannelPair = AsioChannelPairs.FirstOrDefault();
            RefreshDevicesCore(applyToPlayer: false);
        }
        finally
        {
            _suppressApply = false;
        }
        PushConfigToPlayer(forceReinit: false);
    }

    partial void OnDriverModeChanged(AudioDriverMode value)
    {
        OnPropertyChanged(nameof(IsWasapiShared));
        OnPropertyChanged(nameof(IsWasapiExclusive));
        OnPropertyChanged(nameof(IsAsioMode));
        OnPropertyChanged(nameof(IsWasapiAny));
        if (!_suppressApply)
            PushConfigToPlayer();
    }

    partial void OnSelectedMasterWasapiChanged(AudioOutputDeviceInfo? value)
    {
        if (!_suppressApply && value is not null)
            PushConfigToPlayer();
    }

    partial void OnSelectedAsioDriverChanged(AudioOutputDeviceInfo? value)
    {
        if (!_suppressApply && value is not null)
            PushConfigToPlayer();
    }

    partial void OnSelectedAsioChannelPairChanged(AudioChannelPairOption? value)
    {
        if (!_suppressApply && value is not null)
            PushConfigToPlayer();
    }

    partial void OnSelectedLatencyChanged(LatencyOption? value)
    {
        if (!_suppressApply && value is not null)
            PushConfigToPlayer();
    }

    partial void OnMasterMonoChanged(bool value)
    {
        if (!_suppressApply)
            PushConfigToPlayer();
    }

    partial void OnSecondaryEnabledChanged(bool value)
    {
        OnPropertyChanged(nameof(HasDualOutActive));
        if (!_suppressApply)
            PushConfigToPlayer();
    }

    partial void OnSelectedSecondaryDeviceChanged(AudioOutputDeviceInfo? value)
    {
        OnPropertyChanged(nameof(HasDualOutActive));
        if (!_suppressApply && SecondaryEnabled)
            PushConfigToPlayer();
    }

    partial void OnSecondaryVolumePercentChanged(double value)
    {
        OnPropertyChanged(nameof(SecondaryVolumeText));
        if (!_suppressApply && SecondaryEnabled)
            PushConfigToPlayer();
    }

    partial void OnSecondaryMonoChanged(bool value)
    {
        if (!_suppressApply && SecondaryEnabled)
            PushConfigToPlayer();
    }

    partial void OnSecondaryBypassClubSimChanged(bool value)
    {
        if (!_suppressApply && SecondaryEnabled)
            PushConfigToPlayer();
    }

    [RelayCommand]
    private void SelectDriverMode(string modeKey)
    {
        DriverMode = modeKey?.ToLowerInvariant() switch
        {
            "exclusive" => AudioDriverMode.WasapiExclusive,
            "asio" => AudioDriverMode.Asio,
            _ => AudioDriverMode.WasapiShared,
        };
    }

    [RelayCommand]
    public void RefreshDevices()
    {
        RefreshDevicesCore(applyToPlayer: true);
        RoutingStatusText = $"Đã làm tươi thiết bị phát: {Math.Max(0, WasapiDevices.Count - 1)} thiết bị Windows Audio, {AsioDrivers.Count} driver ASIO.";
    }

    [RelayCommand]
    public void ApplyRouting()
    {
        PushConfigToPlayer(forceReinit: true);
    }

    private void RefreshDevicesCore(bool applyToPlayer)
    {
        string prevMasterId = SelectedMasterWasapi?.Id ?? string.Empty;
        string prevSecId = SelectedSecondaryDevice?.Id ?? string.Empty;
        string prevAsio = SelectedAsioDriver?.Id ?? string.Empty;

        var wasapi = AudioDeviceEnumeratorService.GetWasapiRenderDevices();
        var asio = AudioDeviceEnumeratorService.GetAsioDrivers();

        bool oldSuppress = _suppressApply;
        _suppressApply = true;
        try
        {
            WasapiDevices.Clear();
            SecondaryDevices.Clear();
            foreach (var d in wasapi)
            {
                WasapiDevices.Add(d);
                if (!d.IsDefault)
                    SecondaryDevices.Add(d);
            }
            // If only default existed, still populate secondary list
            if (SecondaryDevices.Count == 0 && WasapiDevices.Count > 0)
                SecondaryDevices.Add(WasapiDevices[0]);

            AsioDrivers.Clear();
            foreach (var a in asio)
                AsioDrivers.Add(a);
            HasAsioDrivers = AsioDrivers.Count > 0;

            SelectedMasterWasapi = WasapiDevices.FirstOrDefault(d => string.Equals(d.Id, prevMasterId, StringComparison.OrdinalIgnoreCase))
                ?? WasapiDevices.FirstOrDefault();

            SelectedSecondaryDevice = SecondaryDevices.FirstOrDefault(d => string.Equals(d.Id, prevSecId, StringComparison.OrdinalIgnoreCase))
                ?? SecondaryDevices.FirstOrDefault(d => !string.Equals(d.Id, SelectedMasterWasapi?.Id, StringComparison.OrdinalIgnoreCase))
                ?? SecondaryDevices.FirstOrDefault();

            SelectedAsioDriver = AsioDrivers.FirstOrDefault(a => string.Equals(a.Id, prevAsio, StringComparison.OrdinalIgnoreCase))
                ?? AsioDrivers.FirstOrDefault();
        }
        finally
        {
            _suppressApply = oldSuppress;
        }

        if (applyToPlayer)
            PushConfigToPlayer();
    }

    [RelayCommand]
    private async Task TestMasterOutAsync()
    {
        if (IsTestingTone) return;
        IsTestingTone = true;
        RoutingStatusText = "Đang phát tín hiệu kiểm tra Stereo Left (440Hz) → Right (587Hz) trên Master Out...";
        try
        {
            RoutingStatusText = await _root.Player.PlayOutputTestToneAsync(testSecondary: false);
        }
        finally
        {
            IsTestingTone = false;
        }
    }

    [RelayCommand]
    private async Task TestSecondaryOutAsync()
    {
        if (IsTestingTone) return;
        IsTestingTone = true;
        RoutingStatusText = "Đang phát tín hiệu kiểm tra Left → Right trên cổng phụ Booth / Headphones...";
        try
        {
            RoutingStatusText = await _root.Player.PlayOutputTestToneAsync(testSecondary: true);
        }
        finally
        {
            IsTestingTone = false;
        }
    }

    private void PushConfigToPlayer(bool forceReinit = false)
    {
        if (DriverMode == AudioDriverMode.Asio && !HasAsioDrivers)
        {
            RoutingStatusText = "Máy chưa cài ASIO Driver (Pioneer / Focusrite / FL Studio ASIO / ASIO4ALL) — hãy dùng WASAPI Shared hoặc Exclusive.";
        }

        var cfg = new AudioOutputRoutingConfig
        {
            DriverMode = DriverMode,
            MasterDeviceId = SelectedMasterWasapi?.Id ?? string.Empty,
            MasterDeviceName = SelectedMasterWasapi?.Name ?? "System Default",
            AsioDriverName = SelectedAsioDriver?.Id ?? string.Empty,
            AsioChannelOffset = SelectedAsioChannelPair?.ChannelOffset ?? 0,
            LatencyMs = SelectedLatency?.LatencyMs ?? 25,
            MasterMono = MasterMono,
            SecondaryEnabled = SecondaryEnabled && SelectedSecondaryDevice is not null,
            SecondaryDeviceId = SelectedSecondaryDevice?.Id ?? string.Empty,
            SecondaryDeviceName = SelectedSecondaryDevice?.Name ?? string.Empty,
            SecondaryVolume = (float)Math.Clamp(SecondaryVolumePercent / 100.0, 0.0, 1.0),
            SecondaryMono = SecondaryMono,
            SecondaryBypassClubSim = SecondaryBypassClubSim,
        };

        // Unified Hot-Swap Apply across ALL 3 Studio Audio Engines (File A/B/C, Live Stems, Multi-Stem Samples!)
        _root.Player.ApplyAudioRouting(cfg, forceReinit);
        _root.Loopback.ApplyOutputRouting(cfg, forceReinit);
        _root.StemExtractor?.StemPlayer.ApplyAudioRouting(cfg);

        TopbarBadgeText = _root.Player.ActiveOutputSummary;

        if (!string.IsNullOrWhiteSpace(_root.Player.LastOutputNotice))
        {
            RoutingStatusText = _root.Player.LastOutputNotice;
            _root.StatusBannerMessage = _root.Player.LastOutputNotice;
        }
        else
        {
            string dualDesc = cfg.SecondaryEnabled
                ? $"  +  Booth/Cue: {AudioDeviceEnumeratorService.ShortenDeviceName(cfg.SecondaryDeviceName, 20)}"
                : string.Empty;
            string prefix = forceReinit ? "✓ Đã Apply (File + Live Stems + Samples): " : "Master Out: ";
            RoutingStatusText = $"{prefix}{_root.Player.ActiveOutputSummary}{dualDesc}";
            if (forceReinit)
                _root.StatusBannerMessage = RoutingStatusText;
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        try { _deviceWatcher.Dispose(); } catch { }
    }
}

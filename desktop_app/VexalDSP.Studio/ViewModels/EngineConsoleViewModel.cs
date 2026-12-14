using System;
using System.Collections.ObjectModel;
using System.Threading;
using System.Threading.Tasks;
using VexalDSP.Studio.Models;
using VexalDSP.Studio.Services;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;

namespace VexalDSP.Studio.ViewModels;

public sealed partial class EngineConsoleViewModel : ObservableObject
{
    private readonly MainWindowViewModel _root;

    public ObservableCollection<string> LogLines => _root.Sidecar.LogLines;

    [ObservableProperty] private string _endpointUrl = "--";
    [ObservableProperty] private string _cudaDevice = "--";
    [ObservableProperty] private string _igpuDevice = "--";
    [ObservableProperty] private string _vramAllocatedText = "0 MB";
    [ObservableProperty] private string _vramReservedText = "0 MB";
    [ObservableProperty] private string _vramTotalText = "0 MB";
    [ObservableProperty] private string _outputDirText = "--";
    [ObservableProperty] private bool _isRestarting;

    public EngineConsoleViewModel(MainWindowViewModel root)
    {
        _root = root;
    }

    public void UpdateHealth(HealthStatusDto h)
    {
        EndpointUrl = _root.Sidecar.BaseUrl;
        OutputDirText = _root.Sidecar.OutputDirectory;
        CudaDevice = h.CudaAvailable ? h.DeviceName : "CUDA Không Khả Dụng (CPU)";
        IgpuDevice = h.IgpuAvailable
            ? $"{h.IgpuName ?? "Intel UHD Graphics (OpenVINO)"} [{h.IgpuMode}]"
            : (h.CircuitOpen ? $"CUDA SAFE (iGPU Bypassed: {h.IgpuReason})" : $"Không khả dụng ({h.IgpuReason})");
        VramAllocatedText = $"{h.VramAllocatedMb:F1} MB";
        VramReservedText = $"{h.VramReservedMb:F1} MB";
        VramTotalText = $"{h.VramTotalMb:F0} MB";
    }

    [RelayCommand]
    private async Task RefreshHealthAsync()
    {
        await _root.RefreshHealthSilentAsync();
    }

    [RelayCommand]
    private async Task ReleaseVramFullAsync(CancellationToken ct)
    {
        if (!_root.IsEngineOnline)
            return;
        try
        {
            await _root.Api.ClearVramAsync(unloadCpu: true, ct);
            await _root.RefreshHealthSilentAsync();
            _root.StatusBannerMessage = "Đã giải phóng hoàn toàn GPU VRAM & RAM cache.";
        }
        catch (Exception ex)
        {
            _root.StatusBannerMessage = $"Lỗi giải phóng VRAM: {ex.Message}";
        }
    }

    [RelayCommand]
    private async Task RestartSidecarAsync(CancellationToken ct)
    {
        IsRestarting = true;
        try
        {
            await _root.RestartEngineAsync(ct);
        }
        catch (Exception ex)
        {
            _root.StatusBannerMessage = $"Lỗi khởi động lại Sidecar: {ex.Message}";
        }
        finally
        {
            IsRestarting = false;
        }
    }

    [RelayCommand]
    private void OpenOutputDir() => DesktopHelpers.RevealInExplorer(_root.Sidecar.OutputDirectory);

    [RelayCommand]
    private void ClearLogView() => LogLines.Clear();
}

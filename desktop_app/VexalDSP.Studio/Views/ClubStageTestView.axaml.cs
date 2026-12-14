using System;
using System.IO;
using System.Linq;
using Avalonia.Controls;
using Avalonia.Interactivity;
using Avalonia.Platform.Storage;
using VexalDSP.Studio.Services;
using VexalDSP.Studio.ViewModels;

namespace VexalDSP.Studio.Views;

public partial class ClubStageTestView : UserControl
{
    public ClubStageTestView()
    {
        InitializeComponent();

        ClubWaveformSeek.SeekRequested += ratio =>
        {
            if (DataContext is ClubStageTestViewModel vm)
                vm.Root.SeekFromControl(ratio);
        };

        ClubMultibandSpectrum.PeakHoldResetRequested += () =>
        {
            if (DataContext is ClubStageTestViewModel vm)
                vm.Root.ResetSpectrumPeakHold();
        };
    }

    private void OnHeadphoneModeClick(object? sender, RoutedEventArgs e)
    {
        if (DataContext is ClubStageTestViewModel vm)
            vm.IsHeadphoneMode = true;
    }

    private void OnSpeakerModeClick(object? sender, RoutedEventArgs e)
    {
        if (DataContext is ClubStageTestViewModel vm)
            vm.IsHeadphoneMode = false;
    }

    private async void OnLoadOriginalAClick(object? sender, RoutedEventArgs e)
        => await PickAudioForSlotAsync(AudioSlot.OriginalA, "Chọn file Nhạc Gốc (Original — Slot A)");

    private async void OnLoadMasterCClick(object? sender, RoutedEventArgs e)
        => await PickAudioForSlotAsync(AudioSlot.MasterC, "Chọn file Đã Xử Lý / Mastered (Slot C)");

    private async System.Threading.Tasks.Task PickAudioForSlotAsync(AudioSlot slot, string title)
    {
        var top = TopLevel.GetTopLevel(this);
        if (top is null || DataContext is not ClubStageTestViewModel vm)
            return;

        var picked = await top.StorageProvider.OpenFilePickerAsync(new FilePickerOpenOptions
        {
            Title = title,
            AllowMultiple = false,
            FileTypeFilter = new[]
            {
                new FilePickerFileType("Audio Files")
                {
                    Patterns = new[] { "*.wav", "*.flac", "*.mp3", "*.m4a", "*.aac", "*.ogg" },
                },
                FilePickerFileTypes.All,
            },
        });

        string? path = picked.FirstOrDefault()?.TryGetLocalPath();
        if (!string.IsNullOrWhiteSpace(path))
            await vm.LoadSlotFileAndScanAsync(path, slot);
    }

    private async void OnLoadCustomIrClick(object? sender, RoutedEventArgs e)
    {
        var top = TopLevel.GetTopLevel(this);
        if (top is null || DataContext is not ClubStageTestViewModel vm)
            return;

        var picked = await top.StorageProvider.OpenFilePickerAsync(new FilePickerOpenOptions
        {
            Title = "Chọn file Impulse Response (.WAV) cho Loa Club / Stage",
            AllowMultiple = false,
            FileTypeFilter = new[]
            {
                new FilePickerFileType("WAV Impulse Response")
                {
                    Patterns = new[] { "*.wav" },
                },
                FilePickerFileTypes.All,
            },
        });

        string? path = picked.FirstOrDefault()?.TryGetLocalPath();
        if (!string.IsNullOrWhiteSpace(path))
            vm.LoadCustomIrFromFile(path);
    }

    private async void OnExportQcJsonClick(object? sender, RoutedEventArgs e)
    {
        var top = TopLevel.GetTopLevel(this);
        if (top is null || DataContext is not ClubStageTestViewModel vm)
            return;

        var file = await top.StorageProvider.SaveFilePickerAsync(new FilePickerSaveOptions
        {
            Title = "Lưu báo cáo chuẩn Club & Stage QC (qc_metadata.json)",
            SuggestedFileName = "qc_metadata.json",
            DefaultExtension = "json",
            FileTypeChoices = new[]
            {
                new FilePickerFileType("JSON Metadata")
                {
                    Patterns = new[] { "*.json" },
                },
            },
        });

        string? targetPath = file?.TryGetLocalPath();
        if (!string.IsNullOrWhiteSpace(targetPath))
            await vm.ExportQcMetadataJsonAsync(targetPath);
    }
}

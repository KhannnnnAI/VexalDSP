using System.Linq;
using Avalonia.Controls;
using Avalonia.Interactivity;
using Avalonia.Platform.Storage;
using VexalDSP.Studio.ViewModels;

namespace VexalDSP.Studio.Views;

public partial class TestAnalyzerView : UserControl
{
    public TestAnalyzerView()
    {
        InitializeComponent();

        TestLabWaveform.SeekRequested += ratio =>
        {
            if (DataContext is TestAnalyzerViewModel vm)
                vm.Root.SeekFromControl(ratio);
        };

        void OnResetPeakHold()
        {
            if (DataContext is TestAnalyzerViewModel vm)
                vm.Root.ResetSpectrumPeakHold();
        }

        StageSpectrum.PeakHoldResetRequested += OnResetPeakHold;
        GridSpectrum.PeakHoldResetRequested += OnResetPeakHold;
    }

    private async void OnLoadTestFileClick(object? sender, RoutedEventArgs e)
    {
        var top = TopLevel.GetTopLevel(this);
        if (top is null || DataContext is not TestAnalyzerViewModel vm)
            return;

        var picked = await top.StorageProvider.OpenFilePickerAsync(new FilePickerOpenOptions
        {
            Title = "Chọn file âm thanh để phân tích trong TEST Lab",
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
            await vm.LoadTestFileAsync(path);
    }
}

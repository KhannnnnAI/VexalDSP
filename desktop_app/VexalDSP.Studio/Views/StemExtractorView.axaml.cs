using System.Linq;
using System.Threading.Tasks;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Interactivity;
using Avalonia.Platform.Storage;
using VexalDSP.Studio.ViewModels;

namespace VexalDSP.Studio.Views;

public partial class StemExtractorView : UserControl
{
    public StemExtractorView()
    {
        InitializeComponent();
    }

    private async void OnLoadAudioFileClick(object? sender, RoutedEventArgs e)
    {
        await PickAudioFileAsync();
    }

    private void OnSeekSliderPointerReleased(object? sender, PointerReleasedEventArgs e)
    {
        if (DataContext is StemExtractorViewModel vm && sender is Slider slider)
            vm.SeekFromTimeline(slider.Value);
    }

    private async Task PickAudioFileAsync()
    {
        var top = TopLevel.GetTopLevel(this);
        if (top is null || DataContext is not StemExtractorViewModel vm)
            return;

        var picked = await top.StorageProvider.OpenFilePickerAsync(new FilePickerOpenOptions
        {
            Title = "Chọn file âm thanh để tách Stem & Sample Pack",
            AllowMultiple = false,
            FileTypeFilter = new[]
            {
                new FilePickerFileType("Audio Files")
                {
                    Patterns = new[] { "*.wav", "*.flac", "*.mp3", "*.m4a", "*.ogg", "*.aac" },
                },
                FilePickerFileTypes.All,
            },
        });

        string? path = picked.FirstOrDefault()?.TryGetLocalPath();
        if (!string.IsNullOrWhiteSpace(path))
            vm.SetInputFile(path);
    }
}

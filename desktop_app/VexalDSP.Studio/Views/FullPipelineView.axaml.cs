using System.Linq;
using System.Threading.Tasks;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Interactivity;
using Avalonia.Platform.Storage;
using VexalDSP.Studio.ViewModels;

namespace VexalDSP.Studio.Views;

public partial class FullPipelineView : UserControl
{
    public FullPipelineView()
    {
        InitializeComponent();

        HeroSpectrumStage.SeekRequested += ratio =>
        {
            if (DataContext is FullPipelineViewModel vm)
                vm.Root.SeekFromControl(ratio);
        };
    }

    private async void OnPickInputPointerPressed(object? sender, PointerPressedEventArgs e)
    {
        await PickFileAsync();
    }

    private async void OnPickInputFileClick(object? sender, RoutedEventArgs e)
    {
        await PickFileAsync();
    }

    private async Task PickFileAsync()
    {
        var top = TopLevel.GetTopLevel(this);
        if (top is null || DataContext is not FullPipelineViewModel vm)
            return;

        var picked = await top.StorageProvider.OpenFilePickerAsync(new FilePickerOpenOptions
        {
            Title = "Chọn file âm thanh / video đầu vào (Zero-Copy Local)",
            AllowMultiple = false,
            FileTypeFilter = new[]
            {
                new FilePickerFileType("Audio & Video Media")
                {
                    Patterns = new[] { "*.wav", "*.flac", "*.mp3", "*.m4a", "*.aac", "*.ogg", "*.mp4", "*.mov", "*.mkv" },
                },
                FilePickerFileTypes.All,
            },
        });

        string? path = picked.FirstOrDefault()?.TryGetLocalPath();
        if (!string.IsNullOrWhiteSpace(path))
            await vm.LoadAndInspectFileAsync(path);
    }
}

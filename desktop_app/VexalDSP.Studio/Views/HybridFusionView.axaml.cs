using System.Linq;
using System.Threading.Tasks;
using Avalonia.Controls;
using Avalonia.Interactivity;
using Avalonia.Platform.Storage;
using VexalDSP.Studio.ViewModels;

namespace VexalDSP.Studio.Views;

public partial class HybridFusionView : UserControl
{
    public HybridFusionView()
    {
        InitializeComponent();
    }

    private async void OnPickHqClick(object? sender, RoutedEventArgs e)
    {
        string? path = await PickMediaAsync("Chọn Nguồn A — Nhạc gốc chất lượng cao (HQ)");
        if (!string.IsNullOrWhiteSpace(path) && DataContext is HybridFusionViewModel vm)
            vm.SetHqFile(path);
    }

    private async void OnPickVisualClick(object? sender, RoutedEventArgs e)
    {
        string? path = await PickMediaAsync("Chọn Nguồn B — Audio/Video chứa Visual SFX");
        if (!string.IsNullOrWhiteSpace(path) && DataContext is HybridFusionViewModel vm)
            vm.SetVisualFile(path);
    }

    private async Task<string?> PickMediaAsync(string title)
    {
        var top = TopLevel.GetTopLevel(this);
        if (top is null) return null;
        var picked = await top.StorageProvider.OpenFilePickerAsync(new FilePickerOpenOptions
        {
            Title = title,
            AllowMultiple = false,
            FileTypeFilter = new[]
            {
                new FilePickerFileType("Audio & Video")
                {
                    Patterns = new[] { "*.wav", "*.flac", "*.mp3", "*.m4a", "*.mp4", "*.mov", "*.mkv" },
                },
                FilePickerFileTypes.All,
            },
        });
        return picked.FirstOrDefault()?.TryGetLocalPath();
    }
}

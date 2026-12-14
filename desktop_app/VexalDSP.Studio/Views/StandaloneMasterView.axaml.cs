using System.Linq;
using System.Threading.Tasks;
using Avalonia.Controls;
using Avalonia.Interactivity;
using Avalonia.Platform.Storage;
using VexalDSP.Studio.ViewModels;

namespace VexalDSP.Studio.Views;

public partial class StandaloneMasterView : UserControl
{
    public StandaloneMasterView()
    {
        InitializeComponent();
    }

    private async void OnPickOrigClick(object? sender, RoutedEventArgs e)
    {
        string? p = await PickAudioAsync("Chọn File Gốc (Low-Mid)");
        if (!string.IsNullOrWhiteSpace(p) && DataContext is StandaloneMasterViewModel vm)
            vm.SetOrigFile(p);
    }

    private async void OnPickSrClick(object? sender, RoutedEventArgs e)
    {
        string? p = await PickAudioAsync("Chọn File VexalDSP 48 kHz (High-Air)");
        if (!string.IsNullOrWhiteSpace(p) && DataContext is StandaloneMasterViewModel vm)
            vm.SetSrFile(p);
    }

    private async Task<string?> PickAudioAsync(string title)
    {
        var top = TopLevel.GetTopLevel(this);
        if (top is null) return null;
        var picked = await top.StorageProvider.OpenFilePickerAsync(new FilePickerOpenOptions
        {
            Title = title,
            AllowMultiple = false,
            FileTypeFilter = new[]
            {
                new FilePickerFileType("Audio Files")
                {
                    Patterns = new[] { "*.wav", "*.flac", "*.mp3", "*.m4a", "*.ogg" },
                },
                FilePickerFileTypes.All,
            },
        });
        return picked.FirstOrDefault()?.TryGetLocalPath();
    }
}

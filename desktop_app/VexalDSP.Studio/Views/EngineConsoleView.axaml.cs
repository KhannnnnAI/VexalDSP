using System;
using Avalonia.Controls;
using Avalonia.Input.Platform;
using Avalonia.Interactivity;
using VexalDSP.Studio.ViewModels;

namespace VexalDSP.Studio.Views;

public partial class EngineConsoleView : UserControl
{
    public EngineConsoleView()
    {
        InitializeComponent();
    }

    private async void OnCopyLogsClick(object? sender, RoutedEventArgs e)
    {
        if (DataContext is not EngineConsoleViewModel vm) return;
        var clipboard = TopLevel.GetTopLevel(this)?.Clipboard;
        if (clipboard is not null)
        {
            await clipboard.SetTextAsync(string.Join(Environment.NewLine, vm.LogLines));
        }
    }
}

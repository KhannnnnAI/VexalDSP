using System.Linq;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Interactivity;
using Avalonia.Platform.Storage;
using AudioSR.Studio.ViewModels;

namespace AudioSR.Studio.Views;

public partial class MainWindow : Window
{
    public MainWindow()
    {
        InitializeComponent();

        // Chromeless titlebar drag-to-move & double-click maximize
        TitleDragBar.PointerPressed += (_, e) =>
        {
            if (e.GetCurrentPoint(this).Properties.IsLeftButtonPressed && e.Source is Border or Grid or StackPanel or TextBlock)
            {
                if (e.ClickCount >= 2)
                    ToggleMaximize();
                else
                    BeginMoveDrag(e);
            }
        };

        // Auto-recycle OpenVINO Intel iGPU context whenever monitors are plugged/unplugged or Win+P changes display mode
        Screens.Changed += (_, _) =>
        {
            if (DataContext is MainWindowViewModel vm)
                vm.NotifyDisplayChangedDebounced();
        };

        // Click CLIP LED on Master Meter Bridge to reset
        MasterMeterBridge.ClipResetRequested += () =>
        {
            if (DataContext is MainWindowViewModel vm)
                vm.ResetMeterClip();
        };

        // Global Drag & Drop anywhere on the studio window
        RootDropHost.AddHandler(DragDrop.DragOverEvent, (_, e) =>
        {
            e.DragEffects = e.DataTransfer.Contains(DataFormat.File)
                ? DragDropEffects.Copy
                : DragDropEffects.None;
        });
        RootDropHost.AddHandler(DragDrop.DropEvent, async (_, e) =>
        {
            string? path = e.DataTransfer.TryGetFiles()?.FirstOrDefault()?.TryGetLocalPath();
            if (!string.IsNullOrWhiteSpace(path) && DataContext is MainWindowViewModel vm)
                await vm.HandleGlobalFileDropAsync(path);
        });

        // DJ Live Stem Hotkeys (1-4 Mute/Unmute, Shift+1-4 Solo, 0 All On) in TAB TEST -> LIVE SYSTEM AUDIO
        KeyDown += (_, e) =>
        {
            if (DataContext is not MainWindowViewModel vm) return;
            if (!vm.IsTabTestLab || !vm.TestLab.IsLiveSystemAudio || !vm.TestLab.IsLiveStemsEnabled) return;
            if (FocusManager?.GetFocusedElement() is TextBox) return;

            bool shift = e.KeyModifiers.HasFlag(KeyModifiers.Shift);
            string? idx = e.Key switch
            {
                Key.D1 or Key.NumPad1 => "0",
                Key.D2 or Key.NumPad2 => "1",
                Key.D3 or Key.NumPad3 => "2",
                Key.D4 or Key.NumPad4 => "3",
                _ => null,
            };
            if (idx is not null)
            {
                if (shift) vm.TestLab.ToggleStemSoloCommand.Execute(idx);
                else vm.TestLab.ToggleStemActiveCommand.Execute(idx);
                e.Handled = true;
            }
            else if (e.Key is Key.D0 or Key.NumPad0)
            {
                vm.TestLab.ResetLiveStemsCommand.Execute(null);
                e.Handled = true;
            }
        };
    }

    private void OnMinimizeClick(object? sender, RoutedEventArgs e)
        => WindowState = WindowState.Minimized;

    private void OnMaximizeRestoreClick(object? sender, RoutedEventArgs e)
        => ToggleMaximize();

    private void OnCloseClick(object? sender, RoutedEventArgs e)
        => Close();

    private void ToggleMaximize()
        => WindowState = WindowState == WindowState.Maximized
            ? WindowState.Normal
            : WindowState.Maximized;
}

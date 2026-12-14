using System.Linq;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Interactivity;
using Avalonia.Platform.Storage;
using VexalDSP.Studio.ViewModels;

namespace VexalDSP.Studio.Views;

public partial class MainWindow : Window
{
    private MiniMetersDockWindow? _miniBarWindow;
    private MainWindowViewModel? _boundVm;

    public MainWindow()
    {
        InitializeComponent();

        DataContextChanged += (_, _) => AttachMainViewModel(DataContext as MainWindowViewModel);
        Closing += (_, _) =>
        {
            if (_miniBarWindow is not null)
            {
                _miniBarWindow.ForceCloseWindow();
                _miniBarWindow = null;
            }
        };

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

        // Global Hotkeys: Ctrl+Shift+M toggles MiniMeters Dock Mode; 1-4 / 0 control DJ Live Stems in TAB TEST
        KeyDown += (_, e) =>
        {
            if (DataContext is not MainWindowViewModel vm) return;

            if (e.Key == Key.M && e.KeyModifiers.HasFlag(KeyModifiers.Control) && e.KeyModifiers.HasFlag(KeyModifiers.Shift))
            {
                vm.ToggleMiniBarModeCommand.Execute(null);
                e.Handled = true;
                return;
            }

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

    private void AttachMainViewModel(MainWindowViewModel? vm)
    {
        if (_boundVm is not null)
        {
            _boundVm.MiniBarModeRequested -= OnMiniBarModeRequested;
            _boundVm.ExitAppRequested -= OnExitAppRequested;
            _boundVm.MiniBar.MainWindowVisibilityPolicyChanged -= OnMainWindowVisibilityPolicyChanged;
        }

        _boundVm = vm;
        if (_boundVm is not null)
        {
            _boundVm.MiniBarModeRequested += OnMiniBarModeRequested;
            _boundVm.ExitAppRequested += OnExitAppRequested;
            _boundVm.MiniBar.MainWindowVisibilityPolicyChanged += OnMainWindowVisibilityPolicyChanged;
        }
    }

    private void OnMiniBarModeRequested(bool enterMiniBar)
    {
        if (_boundVm is null) return;

        if (enterMiniBar)
        {
            if (_miniBarWindow is null)
            {
                _miniBarWindow = new MiniMetersDockWindow
                {
                    DataContext = _boundVm.MiniBar,
                };
            }

            if (!_miniBarWindow.IsVisible)
                _miniBarWindow.Show();
            _miniBarWindow.RefreshDockGeometry();
            _miniBarWindow.Activate();

            if (_boundVm.MiniBar.HideMainWindowInMiniMode)
                Hide();
        }
        else
        {
            if (!IsVisible)
                Show();
            if (WindowState == WindowState.Minimized)
                WindowState = WindowState.Normal;
            Activate();

            if (_miniBarWindow is not null && _miniBarWindow.IsVisible)
                _miniBarWindow.Hide();
        }
    }

    private void OnMainWindowVisibilityPolicyChanged(bool hideMainInMiniMode)
    {
        if (_boundVm is null || !_boundVm.IsMiniBarMode)
            return;

        if (hideMainInMiniMode)
        {
            Hide();
        }
        else
        {
            Show();
            if (WindowState == WindowState.Minimized)
                WindowState = WindowState.Normal;
        }
    }

    private void OnExitAppRequested()
    {
        if (_miniBarWindow is not null)
        {
            _miniBarWindow.ForceCloseWindow();
            _miniBarWindow = null;
        }
        Close();
    }
}

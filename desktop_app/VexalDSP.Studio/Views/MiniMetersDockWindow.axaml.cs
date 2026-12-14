using System;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Platform;
using Avalonia.Threading;
using VexalDSP.Studio.Models;
using VexalDSP.Studio.ViewModels;

namespace VexalDSP.Studio.Views;

public partial class MiniMetersDockWindow : Window
{
    private const int CornerMarginPx = 8;
    private const int MagneticSnapPx = 18;

    private readonly DispatcherTimer _hoverHideTimer;
    private readonly DispatcherTimer _geometrySaveDebounce;
    private bool _allowClose;
    private bool _applyingPreset;
    private bool _isPointerInside;
    private bool _isPopupOpen;
    private MiniBarViewModel? _vm;

    public MiniMetersDockWindow()
    {
        InitializeComponent();

        _hoverHideTimer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(950) };
        _hoverHideTimer.Tick += (_, _) =>
        {
            _hoverHideTimer.Stop();
            if (!_isPointerInside && !_isPopupOpen)
                SetHoverOverlayVisible(false);
        };

        _geometrySaveDebounce = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(320) };
        _geometrySaveDebounce.Tick += (_, _) =>
        {
            _geometrySaveDebounce.Stop();
            PersistCurrentGeometry();
        };

        WireDragAndResize();
        WireHoverBehavior();
        WireSplitters();
        WireHotkeys();

        DataContextChanged += (_, _) => AttachViewModel(DataContext as MiniBarViewModel);
        Opened += (_, _) =>
        {
            UpdateModuleColumnLayout();
            ApplyDockGeometry();
        };
        PositionChanged += (_, _) =>
        {
            if (!_applyingPreset && IsVisible)
                _geometrySaveDebounce.Start();
        };
        Resized += (_, _) =>
        {
            if (!_applyingPreset && IsVisible)
                _geometrySaveDebounce.Start();
        };
        Screens.Changed += (_, _) =>
        {
            if (IsVisible && _vm is not null && _vm.DockPreset != MiniBarDockPreset.FreeFloat)
                Dispatcher.UIThread.Post(ApplyDockGeometry);
        };
        Closing += (_, e) =>
        {
            if (!_allowClose)
            {
                e.Cancel = true;
                _vm?.RestoreFullStudioCommand.Execute(null);
            }
        };
    }

    public void ForceCloseWindow()
    {
        _allowClose = true;
        _hoverHideTimer.Stop();
        _geometrySaveDebounce.Stop();
        Close();
    }

    public void RefreshDockGeometry()
    {
        UpdateModuleColumnLayout();
        ApplyDockGeometry();
    }

    private void AttachViewModel(MiniBarViewModel? vm)
    {
        if (_vm is not null)
        {
            _vm.DockGeometryRequested -= OnDockGeometryRequested;
            _vm.ModuleLayoutChanged -= OnModuleLayoutChanged;
        }

        _vm = vm;
        if (_vm is not null)
        {
            _vm.DockGeometryRequested += OnDockGeometryRequested;
            _vm.ModuleLayoutChanged += OnModuleLayoutChanged;
            UpdateModuleColumnLayout();
        }
    }

    private void OnDockGeometryRequested() => Dispatcher.UIThread.Post(ApplyDockGeometry);
    private void OnModuleLayoutChanged() => Dispatcher.UIThread.Post(UpdateModuleColumnLayout);

    private void UpdateModuleColumnLayout()
    {
        if (_vm is null || MetersGrid.ColumnDefinitions.Count < 11)
            return;

        double[] weights = _vm.Settings.ColumnWeights;
        bool[] visible =
        {
            _vm.EffectiveShowWaveform,
            _vm.EffectiveShowLufs,
            _vm.EffectiveShowSpectrogram,
            _vm.EffectiveShowVectorscope,
            _vm.EffectiveShowOscilloscope,
            _vm.EffectiveShowSpectrum,
        };

        // Columns 0, 2, 4, 6, 8, 10 are the 6 meter modules
        for (int i = 0; i < 6; i++)
        {
            int colIdx = i * 2;
            MetersGrid.ColumnDefinitions[colIdx].Width = visible[i]
                ? new GridLength(_vm.IsSingleModuleMode ? 1.0 : Math.Clamp(weights[i], 0.35, 12.0), GridUnitType.Star)
                : new GridLength(0, GridUnitType.Pixel);
        }

        // Columns 1, 3, 5, 7, 9 are draggable GridSplitters (visible only between two visible adjacent groups)
        GridSplitter[] splitters = { Split0, Split1, Split2, Split3, Split4 };
        for (int s = 0; s < 5; s++)
        {
            bool hasLeft = false;
            for (int l = 0; l <= s; l++)
            {
                if (visible[l]) { hasLeft = true; break; }
            }

            bool hasRight = false;
            for (int r = s + 1; r < 6; r++)
            {
                if (visible[r]) { hasRight = true; break; }
            }

            // Show splitter only immediately after a visible left module when a right module exists
            bool showSplit = !_vm.IsSingleModuleMode && visible[s] && hasLeft && hasRight;
            splitters[s].IsVisible = showSplit;
            MetersGrid.ColumnDefinitions[s * 2 + 1].Width = showSplit
                ? new GridLength(4, GridUnitType.Pixel)
                : new GridLength(0, GridUnitType.Pixel);
        }
    }

    private void WireSplitters()
    {
        GridSplitter[] splitters = { Split0, Split1, Split2, Split3, Split4 };
        foreach (var sp in splitters)
        {
            sp.DragCompleted += (_, _) => PersistColumnWeightsFromGrid();
        }
    }

    private void PersistColumnWeightsFromGrid()
    {
        if (_vm is null || _vm.IsSingleModuleMode || MetersGrid.ColumnDefinitions.Count < 11)
            return;

        bool[] visible =
        {
            _vm.EffectiveShowWaveform,
            _vm.EffectiveShowLufs,
            _vm.EffectiveShowSpectrogram,
            _vm.EffectiveShowVectorscope,
            _vm.EffectiveShowOscilloscope,
            _vm.EffectiveShowSpectrum,
        };

        double totalActualW = 0;
        double[] actualW = new double[6];
        for (int i = 0; i < 6; i++)
        {
            if (visible[i])
            {
                actualW[i] = Math.Max(20.0, MetersGrid.ColumnDefinitions[i * 2].ActualWidth);
                totalActualW += actualW[i];
            }
        }

        if (totalActualW < 50.0) return;

        // Normalize visible columns so their sum matches their prior combined weight budget
        double visibleBudget = 0;
        double[] next = (double[])_vm.Settings.ColumnWeights.Clone();
        for (int i = 0; i < 6; i++)
            if (visible[i]) visibleBudget += next[i];
        if (visibleBudget < 1.0) visibleBudget = 10.0;

        for (int i = 0; i < 6; i++)
        {
            if (visible[i])
                next[i] = Math.Clamp((actualW[i] / totalActualW) * visibleBudget, 0.35, 12.0);
        }

        _vm.UpdateColumnWeights(next);
    }

    private void ApplyDockGeometry()
    {
        if (_vm is null) return;

        Screen? screen = Screens.ScreenFromWindow(this) ?? Screens.Primary;
        if (screen is null) return;

        double scale = Math.Max(0.5, screen.Scaling);
        PixelRect work = screen.WorkingArea;
        double workDipW = work.Width / scale;
        double workDipH = work.Height / scale;

        bool single = _vm.IsSingleModuleMode;
        double minW = single ? 180.0 : 420.0;
        double targetH = single
            ? Math.Clamp(_vm.Settings.SingleWidgetHeight, 120.0, Math.Min(MaxHeight, workDipH * 0.72))
            : Math.Clamp(_vm.Settings.BarHeight, MinHeight, Math.Min(MaxHeight, workDipH * 0.55));
        double targetW;
        int posX;
        int posY;

        int marginPx = (int)Math.Round(CornerMarginPx * scale);

        // Update Flyout placement so it never clips off top of screen when docked at top
        if (CustomizeButton.Flyout is Flyout flyout)
        {
            flyout.Placement = _vm.DockPreset is MiniBarDockPreset.TopBar or MiniBarDockPreset.TopLeft or MiniBarDockPreset.TopRight
                ? PlacementMode.BottomEdgeAlignedRight
                : PlacementMode.TopEdgeAlignedRight;
        }

        switch (_vm.DockPreset)
        {
            case MiniBarDockPreset.BottomBar:
                targetW = (!single && _vm.FullWidthEdgeBar)
                    ? Math.Max(minW, workDipW)
                    : Math.Clamp(single ? _vm.Settings.SingleWidgetWidth : _vm.Settings.BarWidth, minW, workDipW);
                posX = (!single && _vm.FullWidthEdgeBar)
                    ? work.X
                    : work.X + (work.Width - (int)Math.Round(targetW * scale)) / 2;
                posY = work.Bottom - (int)Math.Round(targetH * scale);
                break;

            case MiniBarDockPreset.TopBar:
                targetW = (!single && _vm.FullWidthEdgeBar)
                    ? Math.Max(minW, workDipW)
                    : Math.Clamp(single ? _vm.Settings.SingleWidgetWidth : _vm.Settings.BarWidth, minW, workDipW);
                posX = (!single && _vm.FullWidthEdgeBar)
                    ? work.X
                    : work.X + (work.Width - (int)Math.Round(targetW * scale)) / 2;
                posY = work.Y;
                break;

            case MiniBarDockPreset.BottomRight:
                targetW = single
                    ? Math.Clamp(_vm.Settings.SingleWidgetWidth, minW, workDipW - 16.0)
                    : ResolveCornerWidth(_vm.Settings.BarWidth, workDipW);
                posX = work.Right - (int)Math.Round(targetW * scale) - marginPx;
                posY = work.Bottom - (int)Math.Round(targetH * scale) - marginPx;
                break;

            case MiniBarDockPreset.BottomLeft:
                targetW = single
                    ? Math.Clamp(_vm.Settings.SingleWidgetWidth, minW, workDipW - 16.0)
                    : ResolveCornerWidth(_vm.Settings.BarWidth, workDipW);
                posX = work.X + marginPx;
                posY = work.Bottom - (int)Math.Round(targetH * scale) - marginPx;
                break;

            case MiniBarDockPreset.TopRight:
                targetW = single
                    ? Math.Clamp(_vm.Settings.SingleWidgetWidth, minW, workDipW - 16.0)
                    : ResolveCornerWidth(_vm.Settings.BarWidth, workDipW);
                posX = work.Right - (int)Math.Round(targetW * scale) - marginPx;
                posY = work.Y + marginPx;
                break;

            case MiniBarDockPreset.TopLeft:
                targetW = single
                    ? Math.Clamp(_vm.Settings.SingleWidgetWidth, minW, workDipW - 16.0)
                    : ResolveCornerWidth(_vm.Settings.BarWidth, workDipW);
                posX = work.X + marginPx;
                posY = work.Y + marginPx;
                break;

            default: // FreeFloat
                targetW = Math.Clamp(single ? _vm.Settings.SingleWidgetWidth : _vm.Settings.BarWidth, minW, workDipW);
                int wPx = (int)Math.Round(targetW * scale);
                int hPx = (int)Math.Round(targetH * scale);
                int rawX = _vm.Settings.FreePosX >= 0 ? _vm.Settings.FreePosX : work.Right - wPx - marginPx;
                int rawY = _vm.Settings.FreePosY >= 0 ? _vm.Settings.FreePosY : work.Bottom - hPx - marginPx;
                posX = Math.Clamp(rawX, work.X, Math.Max(work.X, work.Right - wPx));
                posY = Math.Clamp(rawY, work.Y, Math.Max(work.Y, work.Bottom - hPx));
                break;
        }

        _applyingPreset = true;
        try
        {
            Width = targetW;
            Height = targetH;
            Position = new PixelPoint(posX, posY);
        }
        finally
        {
            Dispatcher.UIThread.Post(() => _applyingPreset = false, DispatcherPriority.Background);
        }
    }

    private double ResolveCornerWidth(double savedWidth, double workDipW)
    {
        double preferred = savedWidth >= workDipW * 0.90
            ? Math.Min(1080.0, workDipW * 0.64)
            : savedWidth;
        return Math.Clamp(preferred, 420.0, Math.Max(420.0, workDipW - 16.0));
    }

    private void PersistCurrentGeometry()
    {
        if (_vm is null || !IsVisible) return;

        Screen? screen = Screens.ScreenFromWindow(this) ?? Screens.Primary;
        double scale = Math.Max(0.5, screen?.Scaling ?? RenderScaling);
        int x = Position.X;
        int y = Position.Y;
        int wPx = (int)Math.Round(Bounds.Width * scale);
        int hPx = (int)Math.Round(Bounds.Height * scale);
        MiniBarDockPreset? snappedPreset = null;

        if (screen is not null)
        {
            PixelRect work = screen.WorkingArea;
            int snapPx = (int)Math.Round(MagneticSnapPx * scale);
            int marginPx = (int)Math.Round(CornerMarginPx * scale);

            bool nearLeft = Math.Abs(x - work.X) <= snapPx;
            bool nearRight = Math.Abs((x + wPx) - work.Right) <= snapPx;
            bool nearTop = Math.Abs(y - work.Y) <= snapPx;
            bool nearBottom = Math.Abs((y + hPx) - work.Bottom) <= snapPx;

            bool isFullW = !_vm.IsSingleModuleMode && wPx >= work.Width - snapPx * 2;
            int snappedX = x;
            int snappedY = y;

            if (isFullW && nearBottom)
            {
                snappedX = work.X;
                snappedY = work.Bottom - hPx;
                snappedPreset = MiniBarDockPreset.BottomBar;
            }
            else if (isFullW && nearTop)
            {
                snappedX = work.X;
                snappedY = work.Y;
                snappedPreset = MiniBarDockPreset.TopBar;
            }
            else if (nearBottom && nearRight)
            {
                snappedX = work.Right - wPx - marginPx;
                snappedY = work.Bottom - hPx - marginPx;
                snappedPreset = MiniBarDockPreset.BottomRight;
            }
            else if (nearBottom && nearLeft)
            {
                snappedX = work.X + marginPx;
                snappedY = work.Bottom - hPx - marginPx;
                snappedPreset = MiniBarDockPreset.BottomLeft;
            }
            else if (nearTop && nearRight)
            {
                snappedX = work.Right - wPx - marginPx;
                snappedY = work.Y + marginPx;
                snappedPreset = MiniBarDockPreset.TopRight;
            }
            else if (nearTop && nearLeft)
            {
                snappedX = work.X + marginPx;
                snappedY = work.Y + marginPx;
                snappedPreset = MiniBarDockPreset.TopLeft;
            }
            else
            {
                snappedX = Math.Clamp(x, work.X, Math.Max(work.X, work.Right - wPx));
                snappedY = Math.Clamp(y, work.Y, Math.Max(work.Y, work.Bottom - hPx));
                if (!nearTop && !nearBottom && !nearLeft && !nearRight)
                    snappedPreset = MiniBarDockPreset.FreeFloat;
            }

            if (snappedX != x || snappedY != y)
            {
                _applyingPreset = true;
                Position = new PixelPoint(snappedX, snappedY);
                x = snappedX;
                y = snappedY;
                Dispatcher.UIThread.Post(() => _applyingPreset = false, DispatcherPriority.Background);
            }
        }

        _vm.UpdatePersistedBounds(Bounds.Width, Bounds.Height, x, y, snappedPreset);
    }

    private void WireDragAndResize()
    {
        DragGrip.PointerPressed += (_, e) =>
        {
            if (!e.GetCurrentPoint(this).Properties.IsLeftButtonPressed) return;
            if (e.ClickCount >= 2)
            {
                _vm?.RestoreFullStudioCommand.Execute(null);
                e.Handled = true;
                return;
            }
            BeginMoveDrag(e);
            e.Handled = true;
        };

        RootFrame.PointerPressed += (_, e) =>
        {
            if (e.GetCurrentPoint(this).Properties.IsLeftButtonPressed && e.KeyModifiers.HasFlag(KeyModifiers.Alt))
            {
                BeginMoveDrag(e);
                e.Handled = true;
            }
        };

        BindResizeHandle(ResizeTop, WindowEdge.North);
        BindResizeHandle(ResizeBottom, WindowEdge.South);
        BindResizeHandle(ResizeLeft, WindowEdge.West);
        BindResizeHandle(ResizeRight, WindowEdge.East);
        BindResizeHandle(ResizeTopLeft, WindowEdge.NorthWest);
        BindResizeHandle(ResizeTopRight, WindowEdge.NorthEast);
        BindResizeHandle(ResizeBottomLeft, WindowEdge.SouthWest);
        BindResizeHandle(ResizeBottomRight, WindowEdge.SouthEast);
    }

    private void BindResizeHandle(Border handle, WindowEdge edge)
    {
        handle.PointerPressed += (_, e) =>
        {
            if (e.GetCurrentPoint(this).Properties.IsLeftButtonPressed)
            {
                BeginResizeDrag(edge, e);
                e.Handled = true;
            }
        };
    }

    private void WireHoverBehavior()
    {
        if (CustomizeButton.Flyout is Flyout customizeFlyout)
        {
            customizeFlyout.Opened += (_, _) =>
            {
                _isPopupOpen = true;
                _hoverHideTimer.Stop();
                SetHoverOverlayVisible(true);
            };
            customizeFlyout.Closed += (_, _) =>
            {
                _isPopupOpen = false;
                if (!_isPointerInside)
                    _hoverHideTimer.Start();
            };
        }
        MiniContextMenu.Opened += (_, _) =>
        {
            _isPopupOpen = true;
            _hoverHideTimer.Stop();
        };
        MiniContextMenu.Closed += (_, _) =>
        {
            _isPopupOpen = false;
            if (!_isPointerInside)
                _hoverHideTimer.Start();
        };

        PointerEntered += (_, _) =>
        {
            _isPointerInside = true;
            _hoverHideTimer.Stop();
            SetHoverOverlayVisible(true);
        };

        PointerMoved += (_, _) =>
        {
            if (!_isPointerInside)
            {
                _isPointerInside = true;
                SetHoverOverlayVisible(true);
            }
            _hoverHideTimer.Stop();
        };

        PointerExited += (_, _) =>
        {
            _isPointerInside = false;
            _hoverHideTimer.Stop();
            if (!_isPopupOpen)
                _hoverHideTimer.Start();
        };
    }

    private void SetHoverOverlayVisible(bool visible)
    {
        HoverOverlay.Opacity = visible ? 1.0 : 0.0;
        HoverOverlay.IsHitTestVisible = visible;
    }

    private void WireHotkeys()
    {
        KeyDown += (_, e) =>
        {
            if (e.Key == Key.Escape ||
                (e.Key == Key.M && e.KeyModifiers.HasFlag(KeyModifiers.Control) && e.KeyModifiers.HasFlag(KeyModifiers.Shift)))
            {
                _vm?.RestoreFullStudioCommand.Execute(null);
                e.Handled = true;
            }
            else if (e.Key == Key.Space && _vm is not null)
            {
                _vm.TogglePlayPauseCommand.Execute(null);
                e.Handled = true;
            }
        };
    }
}

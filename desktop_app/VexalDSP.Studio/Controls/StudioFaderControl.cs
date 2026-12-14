using System;
using System.Globalization;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Data;
using Avalonia.Input;
using Avalonia.Media;

namespace VexalDSP.Studio.Controls;

/// <summary>
/// Precision Console Fader for Master Monitor Volume (0 - 100%, double-click resets to 90%).
/// Supports Horizontal mode (default, for bottom Master Out dock) and Vertical mode.
/// </summary>
public sealed class StudioFaderControl : Control
{
    public static readonly StyledProperty<double> ValueProperty =
        AvaloniaProperty.Register<StudioFaderControl, double>(
            nameof(Value), 90.0, defaultBindingMode: BindingMode.TwoWay);

    public static readonly StyledProperty<bool> IsHorizontalProperty =
        AvaloniaProperty.Register<StudioFaderControl, bool>(nameof(IsHorizontal), true);

    private bool _dragging;

    private static readonly Typeface MonoSmall = new("Cascadia Mono, Consolas, monospace", FontStyle.Normal, FontWeight.SemiBold);
    private static readonly IBrush GrooveBg = new SolidColorBrush(Color.Parse("#04060A"));
    private static readonly IBrush FillBrush = new SolidColorBrush(Color.Parse("#22D3EE"));
    private static readonly IBrush CapBrush = new LinearGradientBrush
    {
        StartPoint = new RelativePoint(0, 0, RelativeUnit.Relative),
        EndPoint = new RelativePoint(0, 1, RelativeUnit.Relative),
        GradientStops =
        {
            new GradientStop(Color.Parse("#475569"), 0.0),
            new GradientStop(Color.Parse("#1E293B"), 0.48),
            new GradientStop(Color.Parse("#0F172A"), 1.0),
        },
    };
    private static readonly Pen CapBorder = new(new SolidColorBrush(Color.Parse("#64748B")), 1.0);
    private static readonly Pen TickPen = new(new SolidColorBrush(Color.Parse("#2B364F")), 1.0);
    private static readonly IBrush DimText = new SolidColorBrush(Color.Parse("#8896AE"));

    static StudioFaderControl()
    {
        AffectsRender<StudioFaderControl>(ValueProperty, IsHorizontalProperty);
        IsHorizontalProperty.Changed.AddClassHandler<StudioFaderControl>((c, _) => c.UpdateCursor());
    }

    public StudioFaderControl()
    {
        UpdateCursor();
    }

    public double Value { get => GetValue(ValueProperty); set => SetValue(ValueProperty, value); }
    public bool IsHorizontal { get => GetValue(IsHorizontalProperty); set => SetValue(IsHorizontalProperty, value); }

    private void UpdateCursor()
    {
        Cursor = new Cursor(IsHorizontal ? StandardCursorType.SizeWestEast : StandardCursorType.SizeNorthSouth);
    }

    protected override void OnPointerPressed(PointerPressedEventArgs e)
    {
        base.OnPointerPressed(e);
        if (e.ClickCount >= 2)
        {
            SetCurrentValue(ValueProperty, 90.0);
            return;
        }
        _dragging = true;
        e.Pointer.Capture(this);
        UpdateFromPointer(e.GetPosition(this));
    }

    protected override void OnPointerMoved(PointerEventArgs e)
    {
        base.OnPointerMoved(e);
        if (_dragging) UpdateFromPointer(e.GetPosition(this));
    }

    protected override void OnPointerReleased(PointerReleasedEventArgs e)
    {
        base.OnPointerReleased(e);
        if (_dragging)
        {
            _dragging = false;
            e.Pointer.Capture(null);
        }
    }

    private void UpdateFromPointer(Point pt)
    {
        if (IsHorizontal)
        {
            double left = 12;
            double right = Math.Max(left + 20, Bounds.Width - 12);
            double norm = Math.Clamp((pt.X - left) / (right - left), 0.0, 1.0);
            SetCurrentValue(ValueProperty, Math.Round(norm * 100.0, 0));
        }
        else
        {
            double top = 16;
            double bottom = Math.Max(top + 20, Bounds.Height - 18);
            double norm = 1.0 - Math.Clamp((pt.Y - top) / (bottom - top), 0.0, 1.0);
            SetCurrentValue(ValueProperty, Math.Round(norm * 100.0, 0));
        }
    }

    public override void Render(DrawingContext ctx)
    {
        double w = Bounds.Width;
        double h = Bounds.Height;
        if (w < 24 || h < 24) return;

        if (IsHorizontal)
            RenderHorizontal(ctx, w, h);
        else
            RenderVertical(ctx, w, h);
    }

    private void RenderHorizontal(DrawingContext ctx, double w, double h)
    {
        var lbl = new FormattedText("MON VOL", CultureInfo.InvariantCulture, FlowDirection.LeftToRight, MonoSmall, 8.4, DimText);
        var valFt = new FormattedText($"{Value:F0}%", CultureInfo.InvariantCulture, FlowDirection.LeftToRight, MonoSmall, 9.2, Brushes.White);
        ctx.DrawText(lbl, new Point(6, 2));
        ctx.DrawText(valFt, new Point(Math.Max(6, w - valFt.Width - 6), 1.5));

        double left = 12;
        double right = Math.Max(left + 20, w - 12);
        double trackW = right - left;
        double cy = Math.Max(22, h * 0.64);

        // Precision tick marks above and below horizontal groove
        for (int i = 0; i <= 8; i++)
        {
            double tx = left + (i / 8.0) * trackW;
            ctx.DrawLine(TickPen, new Point(tx, cy - 12), new Point(tx, cy - 5));
            ctx.DrawLine(TickPen, new Point(tx, cy + 5), new Point(tx, cy + 12));
        }

        // Horizontal groove
        ctx.DrawRectangle(GrooveBg, null, new Rect(left, cy - 2.5, trackW, 5), 2, 2);

        double norm = Math.Clamp(Value / 100.0, 0.0, 1.0);
        double capX = left + norm * trackW;
        if (capX > left + 1)
            ctx.DrawRectangle(FillBrush, null, new Rect(left, cy - 1.5, capX - left, 3), 1.5, 1.5);

        // Machined horizontal fader cap
        var capRect = new Rect(capX - 7, cy - 11, 14, 22);
        ctx.DrawRectangle(CapBrush, CapBorder, capRect, 3, 3);
        ctx.DrawLine(new Pen(FillBrush, 1.6), new Point(capX, capRect.Y + 3), new Point(capX, capRect.Bottom - 3));
    }

    private void RenderVertical(DrawingContext ctx, double w, double h)
    {
        if (h < 50) return;

        var lbl = new FormattedText("MON VOL", CultureInfo.InvariantCulture, FlowDirection.LeftToRight, MonoSmall, 8.2, DimText);
        ctx.DrawText(lbl, new Point((w - lbl.Width) * 0.5, 1));

        double top = 16;
        double bottom = h - 18;
        double trackH = Math.Max(20, bottom - top);
        double cx = w * 0.5;

        for (int i = 0; i <= 8; i++)
        {
            double ty = top + (i / 8.0) * trackH;
            ctx.DrawLine(TickPen, new Point(cx - 14, ty), new Point(cx - 6, ty));
            ctx.DrawLine(TickPen, new Point(cx + 6, ty), new Point(cx + 14, ty));
        }

        ctx.DrawRectangle(GrooveBg, null, new Rect(cx - 2.5, top, 5, trackH), 2, 2);

        double norm = Math.Clamp(Value / 100.0, 0.0, 1.0);
        double capY = top + (1.0 - norm) * trackH;
        ctx.DrawRectangle(FillBrush, null, new Rect(cx - 1.5, capY, 3, bottom - capY), 1.5, 1.5);

        var capRect = new Rect(cx - 13, capY - 7, 26, 14);
        ctx.DrawRectangle(CapBrush, CapBorder, capRect, 3, 3);
        ctx.DrawLine(new Pen(FillBrush, 1.6), new Point(capRect.X + 3, capY), new Point(capRect.Right - 3, capY));

        var valFt = new FormattedText($"{Value:F0}%", CultureInfo.InvariantCulture, FlowDirection.LeftToRight, MonoSmall, 9.0, Brushes.White);
        ctx.DrawText(valFt, new Point((w - valFt.Width) * 0.5, h - 14));
    }
}

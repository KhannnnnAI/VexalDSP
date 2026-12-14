using System;
using System.Globalization;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Data;
using Avalonia.Input;
using Avalonia.Media;

namespace VexalDSP.Studio.Controls;

/// <summary>
/// Hardware-inspired DAW Rotary Knob Control (FabFilter / iZotope Ozone style).
/// - Drag vertically to turn (hold Shift for 0.2x ultra-fine precision)
/// - Mouse wheel increments by Step
/// - Double-click resets to DefaultValue
/// </summary>
public sealed class RotaryKnobControl : Control
{
    public static readonly StyledProperty<double> ValueProperty =
        AvaloniaProperty.Register<RotaryKnobControl, double>(
            nameof(Value), 0.0, defaultBindingMode: BindingMode.TwoWay);

    public static readonly StyledProperty<double> MinimumProperty =
        AvaloniaProperty.Register<RotaryKnobControl, double>(nameof(Minimum), 0.0);

    public static readonly StyledProperty<double> MaximumProperty =
        AvaloniaProperty.Register<RotaryKnobControl, double>(nameof(Maximum), 100.0);

    public static readonly StyledProperty<double> DefaultValueProperty =
        AvaloniaProperty.Register<RotaryKnobControl, double>(nameof(DefaultValue), 50.0);

    public static readonly StyledProperty<double> StepProperty =
        AvaloniaProperty.Register<RotaryKnobControl, double>(nameof(Step), 0.1);

    public static readonly StyledProperty<string> LabelProperty =
        AvaloniaProperty.Register<RotaryKnobControl, string>(nameof(Label), "PARAM");

    public static readonly StyledProperty<string> ValueFormatProperty =
        AvaloniaProperty.Register<RotaryKnobControl, string>(nameof(ValueFormat), "{0:F1}");

    public static readonly StyledProperty<string> UnitProperty =
        AvaloniaProperty.Register<RotaryKnobControl, string>(nameof(Unit), string.Empty);

    public static readonly StyledProperty<Color> AccentColorProperty =
        AvaloniaProperty.Register<RotaryKnobControl, Color>(nameof(AccentColor), Color.Parse("#22D3EE"));

    private bool _dragging;
    private double _dragStartY;
    private double _dragStartValue;
    private bool _hovered;

    private static readonly Typeface SansBold = new("Inter, Segoe UI, sans-serif", FontStyle.Normal, FontWeight.Bold);
    private static readonly Typeface MonoBold = new("Cascadia Mono, Consolas, monospace", FontStyle.Normal, FontWeight.Bold);
    private static readonly IBrush TrackBrush = new SolidColorBrush(Color.Parse("#1B2336"));
    private static readonly IBrush KnobBodyBrush = new RadialGradientBrush
    {
        GradientOrigin = new RelativePoint(0.35, 0.3, RelativeUnit.Relative),
        Center = new RelativePoint(0.5, 0.5, RelativeUnit.Relative),
        GradientStops =
        {
            new GradientStop(Color.Parse("#2A344B"), 0.0),
            new GradientStop(Color.Parse("#141926"), 0.72),
            new GradientStop(Color.Parse("#0B0E16"), 1.0),
        },
    };
    private static readonly Pen KnobRingPen = new(new SolidColorBrush(Color.Parse("#344260")), 1.2);
    private static readonly IBrush LabelBrush = new SolidColorBrush(Color.Parse("#8896AE"));
    private static readonly IBrush ValueBrush = new SolidColorBrush(Color.Parse("#F1F5F9"));
    private static readonly Pen TickPen = new(new SolidColorBrush(Color.Parse("#2B364F")), 1.0);

    static RotaryKnobControl()
    {
        AffectsRender<RotaryKnobControl>(
            ValueProperty, MinimumProperty, MaximumProperty, LabelProperty,
            ValueFormatProperty, UnitProperty, AccentColorProperty, IsEnabledProperty);
    }

    public RotaryKnobControl()
    {
        Cursor = new Cursor(StandardCursorType.SizeNorthSouth);
        MinWidth = 74;
        MinHeight = 86;
    }

    public double Value { get => GetValue(ValueProperty); set => SetValue(ValueProperty, value); }
    public double Minimum { get => GetValue(MinimumProperty); set => SetValue(MinimumProperty, value); }
    public double Maximum { get => GetValue(MaximumProperty); set => SetValue(MaximumProperty, value); }
    public double DefaultValue { get => GetValue(DefaultValueProperty); set => SetValue(DefaultValueProperty, value); }
    public double Step { get => GetValue(StepProperty); set => SetValue(StepProperty, value); }
    public string Label { get => GetValue(LabelProperty); set => SetValue(LabelProperty, value); }
    public string ValueFormat { get => GetValue(ValueFormatProperty); set => SetValue(ValueFormatProperty, value); }
    public string Unit { get => GetValue(UnitProperty); set => SetValue(UnitProperty, value); }
    public Color AccentColor { get => GetValue(AccentColorProperty); set => SetValue(AccentColorProperty, value); }

    protected override void OnPointerEntered(PointerEventArgs e)
    {
        base.OnPointerEntered(e);
        _hovered = true;
        InvalidateVisual();
    }

    protected override void OnPointerExited(PointerEventArgs e)
    {
        base.OnPointerExited(e);
        _hovered = false;
        InvalidateVisual();
    }

    protected override void OnPointerPressed(PointerPressedEventArgs e)
    {
        base.OnPointerPressed(e);
        if (!IsEnabled) return;

        if (e.ClickCount >= 2)
        {
            SetClampedValue(DefaultValue);
            return;
        }

        _dragging = true;
        _dragStartY = e.GetPosition(this).Y;
        _dragStartValue = Value;
        e.Pointer.Capture(this);
        e.Handled = true;
    }

    protected override void OnPointerMoved(PointerEventArgs e)
    {
        base.OnPointerMoved(e);
        if (!_dragging || !IsEnabled) return;

        double dy = _dragStartY - e.GetPosition(this).Y;
        double range = Maximum - Minimum;
        if (range <= 1e-9) return;

        bool fine = e.KeyModifiers.HasFlag(KeyModifiers.Shift);
        double sensitivity = fine ? 520.0 : 145.0;
        double raw = _dragStartValue + (dy / sensitivity) * range;
        SetClampedValue(raw);
        e.Handled = true;
    }

    protected override void OnPointerReleased(PointerReleasedEventArgs e)
    {
        base.OnPointerReleased(e);
        if (_dragging)
        {
            _dragging = false;
            e.Pointer.Capture(null);
            e.Handled = true;
        }
    }

    protected override void OnPointerWheelChanged(PointerWheelEventArgs e)
    {
        base.OnPointerWheelChanged(e);
        if (!IsEnabled) return;

        double dir = Math.Sign(e.Delta.Y);
        if (dir == 0) return;
        double delta = Step > 0 ? Step : (Maximum - Minimum) * 0.02;
        if (e.KeyModifiers.HasFlag(KeyModifiers.Shift))
            delta *= 0.25;
        SetClampedValue(Value + dir * delta);
        e.Handled = true;
    }

    private void SetClampedValue(double val)
    {
        double step = Step;
        if (step > 0)
            val = Math.Round(val / step) * step;
        val = Math.Clamp(val, Minimum, Maximum);
        if (Math.Abs(val - Value) > 1e-9)
            SetCurrentValue(ValueProperty, Math.Round(val, 4));
    }

    public override void Render(DrawingContext ctx)
    {
        double w = Bounds.Width;
        double h = Bounds.Height;
        if (w < 30 || h < 40) return;

        double opacity = IsEnabled ? 1.0 : 0.38;
        using var _ = ctx.PushOpacity(opacity);

        // Top Label
        var lblFt = new FormattedText(
            Label.ToUpperInvariant(),
            CultureInfo.InvariantCulture,
            FlowDirection.LeftToRight,
            SansBold,
            9.2,
            LabelBrush);
        ctx.DrawText(lblFt, new Point((w - lblFt.Width) * 0.5, 0));

        // Knob center & radius
        double topOffset = 14;
        double bottomSpace = 17;
        double availH = Math.Max(28, h - topOffset - bottomSpace);
        double radius = Math.Min(w * 0.42, availH * 0.46);
        var center = new Point(w * 0.5, topOffset + availH * 0.52);

        double range = Math.Max(1e-9, Maximum - Minimum);
        double norm = Math.Clamp((Value - Minimum) / range, 0.0, 1.0);

        // 270-degree sweep from 135 deg (bottom-left) to 405 deg (bottom-right)
        const double startDeg = 135.0;
        const double sweepDeg = 270.0;
        double currentDeg = startDeg + norm * sweepDeg;

        // Subtle outer calibration ticks
        double tickR1 = radius + 4.5;
        double tickR2 = radius + 7.0;
        for (int t = 0; t <= 10; t++)
        {
            double ang = (startDeg + (t / 10.0) * sweepDeg) * Math.PI / 180.0;
            var p1 = new Point(center.X + Math.Cos(ang) * tickR1, center.Y + Math.Sin(ang) * tickR1);
            var p2 = new Point(center.X + Math.Cos(ang) * tickR2, center.Y + Math.Sin(ang) * tickR2);
            ctx.DrawLine(TickPen, p1, p2);
        }

        // Background arc track
        double arcRadius = radius + 1.5;
        DrawArc(ctx, center, arcRadius, startDeg, sweepDeg, new Pen(TrackBrush, 3.2, lineCap: PenLineCap.Round));

        // Active glowing LED arc
        if (norm > 0.005)
        {
            Color glowCol = Color.FromArgb(_hovered || _dragging ? (byte)115 : (byte)70, AccentColor.R, AccentColor.G, AccentColor.B);
            DrawArc(ctx, center, arcRadius, startDeg, norm * sweepDeg, new Pen(new SolidColorBrush(glowCol), 6.5, lineCap: PenLineCap.Round));
            DrawArc(ctx, center, arcRadius, startDeg, norm * sweepDeg, new Pen(new SolidColorBrush(AccentColor), 3.0, lineCap: PenLineCap.Round));
        }

        // Machined aluminum knob cap
        double capR = Math.Max(8, radius - 4.0);
        ctx.DrawEllipse(KnobBodyBrush, KnobRingPen, center, capR, capR);

        // Pointer notch on knob cap
        double rad = currentDeg * Math.PI / 180.0;
        var ptrStart = new Point(center.X + Math.Cos(rad) * (capR * 0.30), center.Y + Math.Sin(rad) * (capR * 0.30));
        var ptrEnd = new Point(center.X + Math.Cos(rad) * (capR * 0.86), center.Y + Math.Sin(rad) * (capR * 0.86));
        ctx.DrawLine(new Pen(new SolidColorBrush(AccentColor), 2.3, lineCap: PenLineCap.Round), ptrStart, ptrEnd);

        // Bottom monospace readout
        string formatted = string.Format(CultureInfo.InvariantCulture, ValueFormat, Value);
        if (!string.IsNullOrEmpty(Unit))
            formatted = $"{formatted} {Unit}";
        var valFt = new FormattedText(
            formatted,
            CultureInfo.InvariantCulture,
            FlowDirection.LeftToRight,
            MonoBold,
            10.5,
            _dragging ? new SolidColorBrush(AccentColor) : ValueBrush);
        ctx.DrawText(valFt, new Point((w - valFt.Width) * 0.5, h - 15));
    }

    private static void DrawArc(DrawingContext ctx, Point center, double r, double startDeg, double sweepDeg, Pen pen)
    {
        if (sweepDeg <= 0.1) return;
        double startRad = startDeg * Math.PI / 180.0;
        double endRad = (startDeg + sweepDeg) * Math.PI / 180.0;

        var startPt = new Point(center.X + Math.Cos(startRad) * r, center.Y + Math.Sin(startRad) * r);
        var endPt = new Point(center.X + Math.Cos(endRad) * r, center.Y + Math.Sin(endRad) * r);

        var geo = new StreamGeometry();
        using (var gctx = geo.Open())
        {
            gctx.BeginFigure(startPt, false);
            gctx.ArcTo(endPt, new Size(r, r), 0, sweepDeg > 180.0, SweepDirection.Clockwise);
            gctx.EndFigure(false);
        }
        ctx.DrawGeometry(null, pen, geo);
    }
}

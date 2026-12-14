using System;
using System.Globalization;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Data;
using Avalonia.Input;
using Avalonia.Media;
using VexalDSP.Studio.Models;

namespace VexalDSP.Studio.Controls;

/// <summary>
/// Pro MiniMeters-style Zero-Crossing Synchronized Oscilloscope:
/// - Mono Ice-White mode (with translucent vertical fill)
/// - Stereo Dual-Trace mode (Left = Cyan, Right = Rose overlaid to inspect exact L/R phase alignment!)
/// - Selectable Cycle Zoom (1x / 2x / 4x)
/// </summary>
public sealed class OscilloscopeControl : Control
{
    public static readonly StyledProperty<AudioAnalysisFrame?> AnalysisFrameProperty =
        AvaloniaProperty.Register<OscilloscopeControl, AudioAnalysisFrame?>(nameof(AnalysisFrame));

    public static readonly StyledProperty<bool> IsFrozenProperty =
        AvaloniaProperty.Register<OscilloscopeControl, bool>(nameof(IsFrozen), false);

    public static readonly StyledProperty<bool> StereoDualTraceProperty =
        AvaloniaProperty.Register<OscilloscopeControl, bool>(
            nameof(StereoDualTrace), false, defaultBindingMode: BindingMode.TwoWay);

    public static readonly StyledProperty<int> ZoomFactorProperty =
        AvaloniaProperty.Register<OscilloscopeControl, int>(nameof(ZoomFactor), 1); // 1, 2, or 4

    public static readonly StyledProperty<bool> ShowModeBadgeProperty =
        AvaloniaProperty.Register<OscilloscopeControl, bool>(nameof(ShowModeBadge), true);

    private float[] _mono = new float[512];
    private float[] _left = new float[512];
    private float[] _right = new float[512];

    private static readonly Pen ZeroPen = new(new SolidColorBrush(Color.Parse("#1EFFFFFF")), 0.8);
    private static readonly Pen MonoPen = new(new SolidColorBrush(Color.Parse("#DCE6F5")), 1.45);
    private static readonly Pen LeftPen = new(new SolidColorBrush(Color.Parse("#22D3EE")), 1.4);
    private static readonly Pen RightPen = new(new SolidColorBrush(Color.Parse("#F43F5E")), 1.4);
    private static readonly IBrush MonoFill = new LinearGradientBrush
    {
        StartPoint = new RelativePoint(0, 0, RelativeUnit.Relative),
        EndPoint = new RelativePoint(0, 1, RelativeUnit.Relative),
        GradientStops =
        {
            new GradientStop(Color.Parse("#55B8CBE6"), 0.0),
            new GradientStop(Color.Parse("#1294A3B8"), 1.0),
        },
    };

    private static readonly Typeface MonoTiny = new("Cascadia Mono, Consolas, monospace", FontStyle.Normal, FontWeight.SemiBold);
    private static readonly IBrush BadgeBg = new SolidColorBrush(Color.Parse("#B4060A12"));
    private static readonly IBrush BadgeMonoFg = new SolidColorBrush(Color.Parse("#94A3B8"));
    private static readonly IBrush BadgeStereoFg = new SolidColorBrush(Color.Parse("#38BDF8"));

    static OscilloscopeControl()
    {
        AnalysisFrameProperty.Changed.AddClassHandler<OscilloscopeControl>((c, e) => c.OnFrame(e.NewValue as AudioAnalysisFrame));
        AffectsRender<OscilloscopeControl>(StereoDualTraceProperty, ZoomFactorProperty, ShowModeBadgeProperty);
    }

    public OscilloscopeControl()
    {
        Cursor = new Cursor(StandardCursorType.Hand);
    }

    protected override void OnPointerPressed(PointerPressedEventArgs e)
    {
        base.OnPointerPressed(e);
        if (e.GetCurrentPoint(this).Properties.IsLeftButtonPressed)
        {
            SetCurrentValue(StereoDualTraceProperty, !StereoDualTrace);
            e.Handled = true;
        }
    }

    public AudioAnalysisFrame? AnalysisFrame { get => GetValue(AnalysisFrameProperty); set => SetValue(AnalysisFrameProperty, value); }
    public bool IsFrozen { get => GetValue(IsFrozenProperty); set => SetValue(IsFrozenProperty, value); }
    public bool StereoDualTrace { get => GetValue(StereoDualTraceProperty); set => SetValue(StereoDualTraceProperty, value); }
    public int ZoomFactor { get => GetValue(ZoomFactorProperty); set => SetValue(ZoomFactorProperty, value); }
    public bool ShowModeBadge { get => GetValue(ShowModeBadgeProperty); set => SetValue(ShowModeBadgeProperty, value); }

    private void OnFrame(AudioAnalysisFrame? f)
    {
        if (IsFrozen || f is null || !IsEffectivelyVisible) return;
        if (f.OscSamples.Length > 4)
        {
            _mono = f.OscSamples;
            _left = f.OscSamplesL.Length > 4 ? f.OscSamplesL : f.OscSamples;
            _right = f.OscSamplesR.Length > 4 ? f.OscSamplesR : f.OscSamples;
        }
        InvalidateVisual();
    }

    public override void Render(DrawingContext ctx)
    {
        double w = Bounds.Width;
        double h = Bounds.Height;
        if (w < 20 || h < 20) return;

        ctx.DrawRectangle(Brushes.Black, null, new Rect(0, 0, w, h));

        double midY = h * 0.5;
        ctx.DrawLine(ZeroPen, new Point(0, midY), new Point(w, midY));

        int zoom = Math.Clamp(ZoomFactor, 1, 4);
        int count = Math.Max(32, _mono.Length / zoom);
        double amp = h * 0.44;

        if (StereoDualTrace)
        {
            DrawTrace(ctx, _left, count, w, midY, amp, LeftPen, fill: null);
            DrawTrace(ctx, _right, count, w, midY, amp, RightPen, fill: null);
        }
        else
        {
            DrawTrace(ctx, _mono, count, w, midY, amp, MonoPen, fill: MonoFill);
        }

        // Compact clickable mode badge (top-left) showing MONO vs STEREO L+R
        if (ShowModeBadge)
        {
            string badgeTxt = StereoDualTrace ? "STEREO L+R" : "MONO";
            double bFont = h < 95 ? 7.3 : 8.2;
            var ft = new FormattedText(badgeTxt, CultureInfo.InvariantCulture, FlowDirection.LeftToRight, MonoTiny, bFont, StereoDualTrace ? BadgeStereoFg : BadgeMonoFg);
            double bx = h < 95 ? 3 : 4;
            double by = h < 95 ? 2 : 3;
            ctx.DrawRectangle(BadgeBg, null, new Rect(bx, by, ft.Width + 7, ft.Height + 2.5), 3, 3);
            ctx.DrawText(ft, new Point(bx + 3.5, by + 1.2));
        }
    }

    private static void DrawTrace(DrawingContext ctx, float[] samples, int count, double w, double midY, double amp, Pen pen, IBrush? fill)
    {
        int n = Math.Min(count, samples.Length);
        if (n < 2) return;

        var lineGeo = new StreamGeometry();
        var fillGeo = fill is not null ? new StreamGeometry() : null;

        using (var lg = lineGeo.Open())
        {
            using var fg = fillGeo?.Open();
            fg?.BeginFigure(new Point(0, midY), true);
            for (int i = 0; i < n; i++)
            {
                double x = (i / (double)(n - 1)) * w;
                double y = midY - Math.Clamp(samples[i], -1f, 1f) * amp;
                var pt = new Point(x, y);
                fg?.LineTo(pt);
                if (i == 0) lg.BeginFigure(pt, false);
                else lg.LineTo(pt);
            }
            fg?.LineTo(new Point(w, midY));
            fg?.EndFigure(true);
            lg.EndFigure(false);
        }

        if (fillGeo is not null && fill is not null)
            ctx.DrawGeometry(fill, null, fillGeo);
        ctx.DrawGeometry(null, pen, lineGeo);
    }
}

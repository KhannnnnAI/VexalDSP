using System;
using System.Globalization;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Media;

namespace VexalDSP.Studio.Controls;

/// <summary>
/// 60 FPS Live 0-24 kHz Spectrum Analyzer drawn via Avalonia DrawingContext.
/// Renders gradient FFT bars plus vertical reference markers for Input Cutoff,
/// 16 kHz AI Air Boundary, and the active Genre LPF Ceiling.
/// </summary>
public sealed class SpectrumAnalyzerControl : Control
{
    public static readonly StyledProperty<float[]?> SpectrumDataProperty =
        AvaloniaProperty.Register<SpectrumAnalyzerControl, float[]?>(nameof(SpectrumData));

    public static readonly StyledProperty<double> InputCutoffHzProperty =
        AvaloniaProperty.Register<SpectrumAnalyzerControl, double>(nameof(InputCutoffHz), 15200.0);

    public static readonly StyledProperty<double> GenreLpfHzProperty =
        AvaloniaProperty.Register<SpectrumAnalyzerControl, double>(nameof(GenreLpfHz), 19800.0);

    private static readonly IBrush BgBrush = new SolidColorBrush(Color.Parse("#090D16"));
    private static readonly Pen GridPen = new(new SolidColorBrush(Color.Parse("#18FFFFFF")), 1);
    private static readonly Pen Boundary16kPen = new(new SolidColorBrush(Color.Parse("#AA06B6D4")), 1.2, DashStyle.Dash);
    private static readonly Pen InputCutoffPen = new(new SolidColorBrush(Color.Parse("#AAF59E0B")), 1.2, DashStyle.Dot);
    private static readonly Pen GenreLpfPen = new(new SolidColorBrush(Color.Parse("#CCF43F5E")), 1.5, DashStyle.Dash);
    private static readonly IBrush LpfShadedBrush = new SolidColorBrush(Color.Parse("#1AF43F5E"));
    private static readonly IBrush TextMutedBrush = new SolidColorBrush(Color.Parse("#94A3B8"));
    private static readonly IBrush CyanLabelBrush = new SolidColorBrush(Color.Parse("#06B6D4"));
    private static readonly IBrush RoseLabelBrush = new SolidColorBrush(Color.Parse("#F43F5E"));
    private static readonly IBrush AmberLabelBrush = new SolidColorBrush(Color.Parse("#F59E0B"));
    private static readonly Typeface MonoFace = new("Cascadia Mono, Consolas, monospace");

    private static readonly LinearGradientBrush BarLowMidBrush = new()
    {
        StartPoint = new RelativePoint(0, 1, RelativeUnit.Relative),
        EndPoint = new RelativePoint(0, 0, RelativeUnit.Relative),
        GradientStops =
        {
            new GradientStop(Color.Parse("#6366F1"), 0.0),
            new GradientStop(Color.Parse("#7C3AED"), 0.55),
            new GradientStop(Color.Parse("#06B6D4"), 1.0),
        },
    };

    private static readonly LinearGradientBrush BarAirBrush = new()
    {
        StartPoint = new RelativePoint(0, 1, RelativeUnit.Relative),
        EndPoint = new RelativePoint(0, 0, RelativeUnit.Relative),
        GradientStops =
        {
            new GradientStop(Color.Parse("#06B6D4"), 0.0),
            new GradientStop(Color.Parse("#22C55E"), 1.0),
        },
    };

    private static readonly IBrush BarFilteredBrush = new SolidColorBrush(Color.Parse("#55F43F5E"));

    static SpectrumAnalyzerControl()
    {
        AffectsRender<SpectrumAnalyzerControl>(SpectrumDataProperty, InputCutoffHzProperty, GenreLpfHzProperty);
    }

    public float[]? SpectrumData
    {
        get => GetValue(SpectrumDataProperty);
        set => SetValue(SpectrumDataProperty, value);
    }

    public double InputCutoffHz
    {
        get => GetValue(InputCutoffHzProperty);
        set => SetValue(InputCutoffHzProperty, value);
    }

    public double GenreLpfHz
    {
        get => GetValue(GenreLpfHzProperty);
        set => SetValue(GenreLpfHzProperty, value);
    }

    public override void Render(DrawingContext context)
    {
        double w = Bounds.Width;
        double h = Bounds.Height;
        if (w <= 8 || h <= 8)
            return;

        double padTop = 14;
        double padBottom = 16;
        double plotH = Math.Max(10, h - padTop - padBottom);

        // Background
        context.DrawRectangle(BgBrush, null, new Rect(0, 0, w, h), 8, 8);

        // Shaded zone above Genre LPF Ceiling
        double lpfX = FreqToX(GenreLpfHz, w);
        if (lpfX < w)
        {
            context.DrawRectangle(LpfShadedBrush, null, new Rect(lpfX, padTop, w - lpfX, plotH));
        }

        // Horizontal grid lines
        for (int g = 1; g <= 3; g++)
        {
            double gy = padTop + plotH * (g / 4.0);
            context.DrawLine(GridPen, new Point(0, gy), new Point(w, gy));
        }

        // Frequency vertical ticks: 4k, 8k, 12k, 16k, 20k, 24k
        double[] tickFreqs = { 4000, 8000, 12000, 16000, 20000 };
        foreach (double f in tickFreqs)
        {
            double tx = FreqToX(f, w);
            context.DrawLine(GridPen, new Point(tx, padTop), new Point(tx, padTop + plotH));
            var ft = new FormattedText(
                $"{(int)(f / 1000)}k",
                CultureInfo.InvariantCulture,
                FlowDirection.LeftToRight,
                MonoFace,
                9.5,
                TextMutedBrush);
            context.DrawText(ft, new Point(Math.Max(2, tx - ft.Width * 0.5), padTop + plotH + 2));
        }

        // FFT Bars (0 - 24 kHz)
        float[]? bars = SpectrumData;
        int n = bars?.Length ?? 72;
        if (n > 0)
        {
            double slotW = w / n;
            double barW = Math.Max(1.5, slotW - 1.2);
            for (int i = 0; i < n; i++)
            {
                float mag = bars is not null && i < bars.Length ? Math.Clamp(bars[i], 0f, 1f) : 0.02f;
                double barH = Math.Max(2.0, mag * plotH);
                double x = i * slotW + 0.6;
                double y = padTop + plotH - barH;
                double freqHz = ((i + 0.5) / n) * 24000.0;

                IBrush brush = freqHz > GenreLpfHz
                    ? BarFilteredBrush
                    : (freqHz >= 16000.0 ? BarAirBrush : BarLowMidBrush);

                context.DrawRectangle(brush, null, new Rect(x, y, barW, barH), 1.5, 1.5);
            }
        }

        // Marker 1: Input Spectral Cutoff
        if (InputCutoffHz is >= 3000 and <= 22000)
        {
            double cx = FreqToX(InputCutoffHz, w);
            context.DrawLine(InputCutoffPen, new Point(cx, padTop), new Point(cx, padTop + plotH));
            DrawTopTag(context, $"IN {InputCutoffHz / 1000.0:F1}k", cx, AmberLabelBrush, w);
        }

        // Marker 2: 16 kHz AI Air Boundary
        double x16 = FreqToX(16000.0, w);
        context.DrawLine(Boundary16kPen, new Point(x16, padTop), new Point(x16, padTop + plotH));
        DrawTopTag(context, "16k", x16, CyanLabelBrush, w);

        // Marker 3: Active Genre LPF Ceiling
        if (GenreLpfHz is >= 16000 and <= 23500)
        {
            context.DrawLine(GenreLpfPen, new Point(lpfX, padTop), new Point(lpfX, padTop + plotH));
            DrawTopTag(context, $"LPF {GenreLpfHz / 1000.0:F1}k", lpfX, RoseLabelBrush, w);
        }
    }

    private static double FreqToX(double hz, double width)
        => Math.Clamp(hz / 24000.0, 0.0, 1.0) * width;

    private static void DrawTopTag(DrawingContext ctx, string text, double x, IBrush brush, double maxW)
    {
        var ft = new FormattedText(
            text,
            CultureInfo.InvariantCulture,
            FlowDirection.LeftToRight,
            MonoFace,
            9.0,
            brush);
        double drawX = Math.Clamp(x - ft.Width * 0.5, 2, Math.Max(2, maxW - ft.Width - 2));
        ctx.DrawText(ft, new Point(drawX, 1));
    }
}

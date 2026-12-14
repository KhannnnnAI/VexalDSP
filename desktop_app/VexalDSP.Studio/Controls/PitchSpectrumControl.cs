using System;
using System.Globalization;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Media;
using VexalDSP.Studio.Models;
using VexalDSP.Studio.Services;

namespace VexalDSP.Studio.Controls;

/// <summary>
/// MiniMeters-Faithful High-Resolution Spectrum Analyzer (Full 24 kHz Ceiling):
/// - LOG Mode (default): 512-point logarithmic curve (20 Hz .. 24 kHz, ~50 pts/octave = 4 pts/semitone!)
/// - LINEAR Mode:        256-point linear curve (0 .. 24 kHz) with dedicated 16k-24k AI Air ultrasonic zone
/// - Smooth Catmull-Rom Cubic Bezier curves, 3 Display Styles (Curve+Fill, Bars, Line),
///   3 Channel Modes (Stereo, Mid/Side, Left/Right), and 4 MiniMeters Themes (Ice, Magma, Multiband, Mono)
/// - Live curve-snapped hover dot + 2-axis crosshair reading true un-tilted dBFS | Hz | Note ± Cents!
/// </summary>
public sealed class PitchSpectrumControl : Control
{
    public static readonly StyledProperty<AudioAnalysisFrame?> AnalysisFrameProperty =
        AvaloniaProperty.Register<PitchSpectrumControl, AudioAnalysisFrame?>(nameof(AnalysisFrame));

    public static readonly StyledProperty<bool> IsFrozenProperty =
        AvaloniaProperty.Register<PitchSpectrumControl, bool>(nameof(IsFrozen), false);

    public static readonly StyledProperty<int> ChannelModeProperty =
        AvaloniaProperty.Register<PitchSpectrumControl, int>(nameof(ChannelMode), 0); // 0=Stereo, 1=Mid/Side, 2=L/R

    public static readonly StyledProperty<int> DrawStyleProperty =
        AvaloniaProperty.Register<PitchSpectrumControl, int>(nameof(DrawStyle), 0); // 0=Curve+Fill, 1=Bars, 2=Line

    public static readonly StyledProperty<int> ThemeIndexProperty =
        AvaloniaProperty.Register<PitchSpectrumControl, int>(nameof(ThemeIndex), 2); // 2=Multiband default

    public static readonly StyledProperty<bool> UseLinearScaleProperty =
        AvaloniaProperty.Register<PitchSpectrumControl, bool>(nameof(UseLinearScale), true);

    public static readonly StyledProperty<bool> ShowGridProperty =
        AvaloniaProperty.Register<PitchSpectrumControl, bool>(nameof(ShowGrid), true);

    public static readonly StyledProperty<bool> ShowPeakHoldProperty =
        AvaloniaProperty.Register<PitchSpectrumControl, bool>(nameof(ShowPeakHold), false);

    public static readonly StyledProperty<bool> IsCompactModeProperty =
        AvaloniaProperty.Register<PitchSpectrumControl, bool>(nameof(IsCompactMode), false);

    public static readonly StyledProperty<double> FloorDbProperty =
        AvaloniaProperty.Register<PitchSpectrumControl, double>(nameof(FloorDb), -96.0);

    public event Action? PeakHoldResetRequested;

    private AudioAnalysisFrame _last = AudioAnalysisFrame.Empty;
    private Point? _hover;

    private static readonly Typeface MonoBold = new("Cascadia Mono, Consolas, monospace", FontStyle.Normal, FontWeight.Bold);
    private static readonly Typeface MonoTiny = new("Cascadia Mono, Consolas, monospace", FontStyle.Normal, FontWeight.SemiBold);

    // Grid, Air-zone & Crosshair pens
    private static readonly Pen MinorGridPen = new(new SolidColorBrush(Color.Parse("#12FFFFFF")), 0.8);
    private static readonly Pen MajorGridPen = new(new SolidColorBrush(Color.Parse("#24FFFFFF")), 0.9);
    private static readonly Pen Air16kPen = new(new SolidColorBrush(Color.Parse("#4422D3EE")), 1.0, DashStyle.Dash);
    private static readonly IBrush AirZoneTint = new SolidColorBrush(Color.Parse("#0B22D3EE"));
    private static readonly Pen CursorPen = new(new SolidColorBrush(Color.Parse("#55DCE8FF")), 0.9, DashStyle.Dash);
    private static readonly IBrush AxisLabelBrush = new SolidColorBrush(Color.Parse("#7E8DA6"));
    private static readonly IBrush AirLabelBrush = new SolidColorBrush(Color.Parse("#38BDF8"));
    private static readonly IBrush HeaderBg = new SolidColorBrush(Color.Parse("#B4050810"));
    private static readonly IBrush HeaderFg = new SolidColorBrush(Color.Parse("#EEF4FF"));
    private static readonly IBrush AxisPillBg = new SolidColorBrush(Color.Parse("#DE111827"));
    private static readonly IBrush AxisPillFg = new SolidColorBrush(Color.Parse("#E2EEFF"));

    // Theme 0: MiniMeters Ice
    private static readonly Pen IceGlowPen = new(new SolidColorBrush(Color.Parse("#2E93C5FD")), 4.0, lineCap: PenLineCap.Round, lineJoin: PenLineJoin.Round);
    private static readonly Pen IceStrokePen = new(new SolidColorBrush(Color.Parse("#E6F0FF")), 1.55, lineCap: PenLineCap.Round, lineJoin: PenLineJoin.Round);
    private static readonly Pen IceHoldPen = new(new SolidColorBrush(Color.Parse("#44C7DCFA")), 0.95);
    private static readonly LinearGradientBrush IceFillBrush = CreateVerticalFill("#6093BDF8", "#2C3B5C96", "#050B1426");
    private static readonly LinearGradientBrush IceBarBrush = CreateVerticalFill("#E6F2FF", "#7BA8E0", "#1E3052");

    // Theme 1: Magma Glow
    private static readonly Pen MagmaGlowPen = new(new SolidColorBrush(Color.Parse("#34FB923C")), 4.0, lineCap: PenLineCap.Round, lineJoin: PenLineJoin.Round);
    private static readonly Pen MagmaStrokePen = new(new SolidColorBrush(Color.Parse("#FDE68A")), 1.55, lineCap: PenLineCap.Round, lineJoin: PenLineJoin.Round);
    private static readonly Pen MagmaHoldPen = new(new SolidColorBrush(Color.Parse("#4CFDBA74")), 0.95);
    private static readonly LinearGradientBrush MagmaFillBrush = CreateVerticalFill("#64FB923C", "#38C026D3", "#0A240A42");
    private static readonly LinearGradientBrush MagmaBarBrush = CreateVerticalFill("#FEF08A", "#F97316", "#4C1D95");

    // Theme 2: Multiband Smooth
    private static readonly LinearGradientBrush MultibandStrokeBrush = new()
    {
        StartPoint = new RelativePoint(0, 0.5, RelativeUnit.Relative),
        EndPoint = new RelativePoint(1, 0.5, RelativeUnit.Relative),
        GradientStops =
        {
            new GradientStop(Color.Parse("#FF6B6B"), 0.00),
            new GradientStop(Color.Parse("#FFA06B"), 0.18),
            new GradientStop(Color.Parse("#FF7EB6"), 0.42),
            new GradientStop(Color.Parse("#C084FC"), 0.65),
            new GradientStop(Color.Parse("#93C5FD"), 0.85),
            new GradientStop(Color.Parse("#E6F2FF"), 1.00),
        },
    };
    private static readonly Pen MultibandStrokePen = new(MultibandStrokeBrush, 1.65, lineCap: PenLineCap.Round, lineJoin: PenLineJoin.Round);
    private static readonly Pen MultibandHoldPen = new(new SolidColorBrush(Color.Parse("#48E2E8F0")), 0.95);
    private static readonly LinearGradientBrush MultibandFillBrush = new()
    {
        StartPoint = new RelativePoint(0, 0.5, RelativeUnit.Relative),
        EndPoint = new RelativePoint(1, 0.5, RelativeUnit.Relative),
        GradientStops =
        {
            new GradientStop(Color.Parse("#66E63956"), 0.00),
            new GradientStop(Color.Parse("#66F9733A"), 0.18),
            new GradientStop(Color.Parse("#66EC4899"), 0.42),
            new GradientStop(Color.Parse("#669D6BFF"), 0.65),
            new GradientStop(Color.Parse("#6660A5FA"), 0.85),
            new GradientStop(Color.Parse("#58BAE6FD"), 1.00),
        },
    };
    private static readonly LinearGradientBrush BottomFadeOverlay = new()
    {
        StartPoint = new RelativePoint(0, 0, RelativeUnit.Relative),
        EndPoint = new RelativePoint(0, 1, RelativeUnit.Relative),
        GradientStops =
        {
            new GradientStop(Color.Parse("#00000000"), 0.00),
            new GradientStop(Color.Parse("#40000000"), 0.52),
            new GradientStop(Color.Parse("#DC000000"), 1.00),
        },
    };

    // Theme 3: Mono Clean
    private static readonly Pen MonoGlowPen = new(new SolidColorBrush(Color.Parse("#24FFFFFF")), 3.6, lineCap: PenLineCap.Round, lineJoin: PenLineJoin.Round);
    private static readonly Pen MonoStrokePen = new(new SolidColorBrush(Color.Parse("#F1F5F9")), 1.5, lineCap: PenLineCap.Round, lineJoin: PenLineJoin.Round);
    private static readonly Pen MonoHoldPen = new(new SolidColorBrush(Color.Parse("#40CBD5E1")), 0.9);
    private static readonly LinearGradientBrush MonoFillBrush = CreateVerticalFill("#46E2E8F0", "#1E64748B", "#040F172A");
    private static readonly LinearGradientBrush MonoBarBrush = CreateVerticalFill("#F8FAFC", "#94A3B8", "#1E293B");

    // Theme 4: MiniMeters Dock Heat (vivid orange-red bass -> magenta-violet mids -> deep royal blue highs + crisp ice-blue stroke)
    private static readonly Pen DockHeatStrokePen = new(new SolidColorBrush(Color.Parse("#BCD6F5")), 1.35, lineCap: PenLineCap.Round, lineJoin: PenLineJoin.Round);
    private static readonly Pen DockHeatHoldPen = new(new SolidColorBrush(Color.Parse("#44BCD6F5")), 0.9);
    private static readonly LinearGradientBrush DockHeatFillBrush = new()
    {
        StartPoint = new RelativePoint(0, 0.5, RelativeUnit.Relative),
        EndPoint = new RelativePoint(1, 0.5, RelativeUnit.Relative),
        GradientStops =
        {
            new GradientStop(Color.Parse("#CC2B0B78"), 0.00),
            new GradientStop(Color.Parse("#EA8B0B78"), 0.08),
            new GradientStop(Color.Parse("#FAFF4E0A"), 0.19),
            new GradientStop(Color.Parse("#FAFF1B24"), 0.28),
            new GradientStop(Color.Parse("#F2DF0A82"), 0.38),
            new GradientStop(Color.Parse("#E07E0BB8"), 0.52),
            new GradientStop(Color.Parse("#CC2C1399"), 0.68),
            new GradientStop(Color.Parse("#BA0E1D7A"), 0.85),
            new GradientStop(Color.Parse("#9907134A"), 1.00),
        },
    };
    private static readonly LinearGradientBrush DockHeatBottomFade = new()
    {
        StartPoint = new RelativePoint(0, 0, RelativeUnit.Relative),
        EndPoint = new RelativePoint(0, 1, RelativeUnit.Relative),
        GradientStops =
        {
            new GradientStop(Color.Parse("#00000000"), 0.00),
            new GradientStop(Color.Parse("#18000000"), 0.72),
            new GradientStop(Color.Parse("#88000000"), 1.00),
        },
    };

    // Mid/Side & Stereo L/R brushes
    private static readonly Pen MidPen = new(new SolidColorBrush(Color.Parse("#67E8F9")), 1.55, lineCap: PenLineCap.Round, lineJoin: PenLineJoin.Round);
    private static readonly Pen SidePen = new(new SolidColorBrush(Color.Parse("#FB7185")), 1.45, lineCap: PenLineCap.Round, lineJoin: PenLineJoin.Round);
    private static readonly LinearGradientBrush MidFillBrush = CreateVerticalFill("#4838BDF8", "#1E0E7490", "#04082F49");
    private static readonly LinearGradientBrush SideFillBrush = CreateVerticalFill("#44FB7185", "#1C9F1239", "#044C0519");

    private static readonly Pen LeftPen = new(new SolidColorBrush(Color.Parse("#93C5FD")), 1.5, lineCap: PenLineCap.Round, lineJoin: PenLineJoin.Round);
    private static readonly Pen RightPen = new(new SolidColorBrush(Color.Parse("#FDA4AF")), 1.45, lineCap: PenLineCap.Round, lineJoin: PenLineJoin.Round);
    private static readonly LinearGradientBrush LeftFillBrush = CreateVerticalFill("#4260A5FA", "#181D4ED8", "#040B1426");
    private static readonly LinearGradientBrush RightFillBrush = CreateVerticalFill("#3EF472B6", "#169D174D", "#0426081A");

    private static readonly IBrush PeakDotOuter = new SolidColorBrush(Color.Parse("#5593C5FD"));
    private static readonly IBrush PeakDotCore = new SolidColorBrush(Color.Parse("#FFFFFF"));
    private static readonly IBrush HoverDotOuter = new SolidColorBrush(Color.Parse("#6622D3EE"));
    private static readonly IBrush HoverDotCore = new SolidColorBrush(Color.Parse("#E0F2FE"));
    private static readonly IBrush BarHoldCapBrush = new SolidColorBrush(Color.Parse("#AAE2EEFF"));

    private static readonly double[] LogGridFreqs = { 30, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 16000, 20000, 24000 };
    private static readonly double[] LinGridFreqs = { 2000, 4000, 6000, 8000, 10000, 12000, 14000, 16000, 18000, 20000, 22000, 24000 };

    static PitchSpectrumControl()
    {
        AnalysisFrameProperty.Changed.AddClassHandler<PitchSpectrumControl>((c, e) => c.OnFrame(e.NewValue as AudioAnalysisFrame));
        AffectsRender<PitchSpectrumControl>(
            ChannelModeProperty,
            DrawStyleProperty,
            ThemeIndexProperty,
            UseLinearScaleProperty,
            ShowGridProperty,
            ShowPeakHoldProperty,
            IsCompactModeProperty,
            FloorDbProperty);
    }

    public PitchSpectrumControl()
    {
        Cursor = new Cursor(StandardCursorType.Cross);
    }

    public AudioAnalysisFrame? AnalysisFrame { get => GetValue(AnalysisFrameProperty); set => SetValue(AnalysisFrameProperty, value); }
    public bool IsFrozen { get => GetValue(IsFrozenProperty); set => SetValue(IsFrozenProperty, value); }
    public int ChannelMode { get => GetValue(ChannelModeProperty); set => SetValue(ChannelModeProperty, value); }
    public int DrawStyle { get => GetValue(DrawStyleProperty); set => SetValue(DrawStyleProperty, value); }
    public int ThemeIndex { get => GetValue(ThemeIndexProperty); set => SetValue(ThemeIndexProperty, value); }
    public bool UseLinearScale { get => GetValue(UseLinearScaleProperty); set => SetValue(UseLinearScaleProperty, value); }
    public bool ShowGrid { get => GetValue(ShowGridProperty); set => SetValue(ShowGridProperty, value); }
    public bool ShowPeakHold { get => GetValue(ShowPeakHoldProperty); set => SetValue(ShowPeakHoldProperty, value); }
    public bool IsCompactMode { get => GetValue(IsCompactModeProperty); set => SetValue(IsCompactModeProperty, value); }
    public double FloorDb { get => GetValue(FloorDbProperty); set => SetValue(FloorDbProperty, value); }

    private void OnFrame(AudioAnalysisFrame? f)
    {
        if (IsFrozen || f is null) return;
        _last = f;
        if (!IsEffectivelyVisible) return;
        InvalidateVisual();
    }

    protected override void OnPointerPressed(PointerPressedEventArgs e)
    {
        base.OnPointerPressed(e);
        if (e.ClickCount >= 2)
            PeakHoldResetRequested?.Invoke();
    }

    protected override void OnPointerMoved(PointerEventArgs e)
    {
        base.OnPointerMoved(e);
        _hover = e.GetPosition(this);
        InvalidateVisual();
    }

    protected override void OnPointerExited(PointerEventArgs e)
    {
        base.OnPointerExited(e);
        _hover = null;
        InvalidateVisual();
    }

    public override void Render(DrawingContext ctx)
    {
        double w = Bounds.Width;
        double h = Bounds.Height;
        if (w < 30 || h < 24) return;

        // Pure OLED black canvas
        ctx.DrawRectangle(Brushes.Black, null, new Rect(0, 0, w, h));

        bool compact = IsCompactMode || h < 160 || w < 280;
        double padLeft = compact ? 1 : 28;
        double padRight = compact ? 1 : 6;
        double padTop = compact ? (IsCompactMode ? 6 : 18) : 22;
        double padBottom = compact ? 1 : 16;

        double plotW = Math.Max(16, w - padLeft - padRight);
        double plotH = Math.Max(16, h - padTop - padBottom);
        var plot = new Rect(padLeft, padTop, plotW, plotH);

        const double maxHz = AudioDspAnalyzerCore.SpectrumMaxHz; // Fixed full 24 kHz scale!
        double floorDb = Math.Clamp(FloorDb, -96.0, -48.0);
        bool lin = UseLinearScale;

        // Subtle 16k-24k AI Air ultrasonic tint in Linear mode so high-frequency restoration stands out
        if (lin && ShowGrid)
        {
            double x16 = plot.X + (16000.0 / maxHz) * plot.Width;
            ctx.DrawRectangle(AirZoneTint, null, new Rect(x16, plot.Top, plot.Right - x16, plot.Height));
        }

        // 1. Subtle MiniMeters frequency & dB grid (Log 20Hz..24kHz OR Linear 0..24kHz)
        if (ShowGrid)
            DrawGrid(ctx, plot, maxHz, floorDb, lin, showLabels: !compact);

        float[] vals = lin ? _last.LinearSpectrum256 : _last.LogSpectrum256;
        float[] holds = lin ? _last.LinearPeakHold256 : _last.LogPeakHold256;
        float[] rawDbs = lin ? _last.LinearRawDb256 : _last.LogRawDb256;
        float[] midArr = lin ? _last.LinearMid256 : _last.LogMid256;
        float[] sideArr = lin ? _last.LinearSide256 : _last.LogSide256;
        float[] leftArr = lin ? _last.LinearLeft256 : _last.LogLeft256;
        float[] rightArr = lin ? _last.LinearRight256 : _last.LogRight256;

        int n = vals.Length;
        if (n < 4) return;

        // 2. Render spectrum curves or bars inside the clipped plot region
        using (ctx.PushClip(plot))
        {
            if (ChannelMode == 1 && midArr.Length == n && sideArr.Length == n)
            {
                DrawChannelSpectrum(ctx, midArr, plot, MidFillBrush, MidPen, null, DrawStyle);
                DrawChannelSpectrum(ctx, sideArr, plot, SideFillBrush, SidePen, null, DrawStyle);
            }
            else if (ChannelMode == 2 && leftArr.Length == n && rightArr.Length == n)
            {
                DrawChannelSpectrum(ctx, leftArr, plot, LeftFillBrush, LeftPen, null, DrawStyle);
                DrawChannelSpectrum(ctx, rightArr, plot, RightFillBrush, RightPen, null, DrawStyle);
            }
            else
            {
                RenderPrimarySpectrum(ctx, vals, holds, plot);
            }

            // Dominant peak glow marker when active and not hovering
            if (!_hover.HasValue && _last.IsActive && _last.PeakDb > floorDb + 3.0)
            {
                double peakNormX = lin
                    ? Math.Clamp(_last.PeakFreqHz / maxHz, 0.0, 1.0)
                    : Math.Clamp(_last.PeakNormX, 0f, 1f);
                double peakNormY = SampleInterpolated(vals, (float)peakNormX);
                double px = plot.X + peakNormX * plot.Width;
                double py = plot.Bottom - Math.Clamp(peakNormY, 0.0, 1.0) * plot.Height;
                ctx.DrawEllipse(PeakDotOuter, null, new Point(px, py), 4.2, 4.2);
                ctx.DrawEllipse(PeakDotCore, null, new Point(px, py), 1.8, 1.8);
            }
        }

        // 3. Interactive 2-Axis Crosshair + Curve-Snapped Hover Dot + True Raw dBFS Readout
        string readout = _last.PeakPitchReadout;
        if (_hover.HasValue && plot.Contains(_hover.Value))
        {
            double cx = Math.Clamp(_hover.Value.X, plot.Left, plot.Right);
            double cy = Math.Clamp(_hover.Value.Y, plot.Top, plot.Bottom);
            double normX = (cx - plot.X) / plot.Width;
            double hoverHz = lin
                ? normX * maxHz
                : AudioDspAnalyzerCore.SpectrumMinHz * Math.Pow(maxHz / AudioDspAnalyzerCore.SpectrumMinHz, normX);

            float hoverDb = SampleInterpolated(rawDbs, (float)normX);
            float curveNormY = Math.Clamp(SampleInterpolated(vals, (float)normX), 0f, 1f);
            double curveY = plot.Bottom - curveNormY * plot.Height;

            readout = AudioAnalysisFrame.FormatPitchLine(hoverDb, hoverHz);

            ctx.DrawLine(CursorPen, new Point(cx, plot.Top), new Point(cx, plot.Bottom));
            ctx.DrawLine(CursorPen, new Point(plot.Left, cy), new Point(plot.Right, cy));

            // Glowing dot snapped to exact curve value at cursor frequency
            ctx.DrawEllipse(HoverDotOuter, null, new Point(cx, curveY), 4.6, 4.6);
            ctx.DrawEllipse(HoverDotCore, null, new Point(cx, curveY), 2.0, 2.0);

            if (!compact)
            {
                string hzPill = hoverHz >= 1000 ? $"{hoverHz / 1000.0:F2}k" : $"{hoverHz:F0}";
                var hzFt = new FormattedText(hzPill, CultureInfo.InvariantCulture, FlowDirection.LeftToRight, MonoTiny, 8.2, AxisPillFg);
                double hx = Math.Clamp(cx - hzFt.Width * 0.5, plot.Left, Math.Max(plot.Left, plot.Right - hzFt.Width));
                ctx.DrawRectangle(AxisPillBg, null, new Rect(hx - 3, plot.Bottom + 1, hzFt.Width + 6, hzFt.Height + 2), 2, 2);
                ctx.DrawText(hzFt, new Point(hx, plot.Bottom + 2));

                double yNorm = 1.0 - (cy - plot.Top) / plot.Height;
                double cursorScaleDb = floorDb + yNorm * (0.0 - floorDb);
                var dbFt = new FormattedText($"{cursorScaleDb:F0}", CultureInfo.InvariantCulture, FlowDirection.LeftToRight, MonoTiny, 8.0, AxisPillFg);
                double dy = Math.Clamp(cy - dbFt.Height * 0.5, plot.Top, Math.Max(plot.Top, plot.Bottom - dbFt.Height));
                ctx.DrawRectangle(AxisPillBg, null, new Rect(1, dy - 1, Math.Max(22, dbFt.Width + 4), dbFt.Height + 2), 2, 2);
                ctx.DrawText(dbFt, new Point(3, dy));
            }
        }

        // 4. Clean MiniMeters Top Pitch/Frequency Pill Readout
        double fontSize = compact ? Math.Clamp(h * 0.132, 8.6, 10.0) : 10.5;
        var ft = new FormattedText(readout, CultureInfo.InvariantCulture, FlowDirection.LeftToRight, MonoBold, fontSize, HeaderFg);
        double bx = compact
            ? Math.Clamp((w - ft.Width) * 0.5, 5, Math.Max(5, w - ft.Width - 6))
            : Math.Max(plot.Left, (w - ft.Width) * 0.5);
        double pillW = Math.Min(w - 4, ft.Width + 10);
        var pillRect = new Rect(Math.Max(2, bx - 5), compact ? 3 : 2, pillW, ft.Height + 3);
        ctx.DrawRectangle(HeaderBg, null, pillRect, 2.5, 2.5);
        using (ctx.PushClip(pillRect))
            ctx.DrawText(ft, new Point(pillRect.X + 5, pillRect.Y + 1.5));

        // Top-left scale / channel badge in expanded view
        if (!compact)
        {
            string scaleTag = lin ? "LIN 0–24k" : "LOG 20–24k";
            string chTag = ChannelMode switch
            {
                1 => $"{scaleTag}  •  MID (CYAN) / SIDE (ROSE)",
                2 => $"{scaleTag}  •  LEFT (BLUE) / RIGHT (PINK)",
                _ => scaleTag,
            };
            var cFt = new FormattedText(chTag, CultureInfo.InvariantCulture, FlowDirection.LeftToRight, MonoTiny, 8.2, lin ? AirLabelBrush : AxisLabelBrush);
            ctx.DrawText(cFt, new Point(plot.Left + 4, 4.5));
        }
    }

    private void RenderPrimarySpectrum(DrawingContext ctx, float[] vals, float[] holds, Rect plot)
    {
        (IBrush fill, IBrush barBrush, Pen stroke, Pen? glow, Pen holdPen, IBrush? bottomFade) = ThemeIndex switch
        {
            1 => (MagmaFillBrush, MagmaBarBrush, MagmaStrokePen, MagmaGlowPen, MagmaHoldPen, (IBrush?)null),
            2 => (MultibandFillBrush, MultibandFillBrush, MultibandStrokePen, (Pen?)null, MultibandHoldPen, (IBrush?)BottomFadeOverlay),
            3 => (MonoFillBrush, MonoBarBrush, MonoStrokePen, MonoGlowPen, MonoHoldPen, (IBrush?)null),
            4 => (DockHeatFillBrush, DockHeatFillBrush, DockHeatStrokePen, (Pen?)null, DockHeatHoldPen, (IBrush?)DockHeatBottomFade),
            _ => (IceFillBrush, IceBarBrush, IceStrokePen, IceGlowPen, IceHoldPen, (IBrush?)null),
        };

        if (DrawStyle == 1)
        {
            DrawSmoothBars(ctx, vals, holds, plot, barBrush, ShowPeakHold, bottomFade is not null);
            return;
        }

        if (ShowPeakHold && holds.Length == vals.Length)
        {
            var holdGeo = BuildSmoothCurveGeometry(holds, plot, closeToBottom: false);
            ctx.DrawGeometry(null, holdPen, holdGeo);
        }

        if (DrawStyle == 0)
        {
            var areaGeo = BuildSmoothCurveGeometry(vals, plot, closeToBottom: true);
            ctx.DrawGeometry(fill, null, areaGeo);
            if (bottomFade is not null)
                ctx.DrawGeometry(bottomFade, null, areaGeo);
        }

        var lineGeo = BuildSmoothCurveGeometry(vals, plot, closeToBottom: false);
        if (glow is not null)
            ctx.DrawGeometry(null, glow, lineGeo);
        ctx.DrawGeometry(null, stroke, lineGeo);
    }

    private static void DrawChannelSpectrum(DrawingContext ctx, float[] vals, Rect plot, IBrush fill, Pen stroke, Pen? glow, int style)
    {
        if (style == 1)
        {
            DrawSmoothBars(ctx, vals, null, plot, fill, showPeakCaps: false, needsBottomFade: false);
            return;
        }

        if (style == 0)
        {
            var area = BuildSmoothCurveGeometry(vals, plot, closeToBottom: true);
            ctx.DrawGeometry(fill, null, area);
        }

        var line = BuildSmoothCurveGeometry(vals, plot, closeToBottom: false);
        if (glow is not null) ctx.DrawGeometry(null, glow, line);
        ctx.DrawGeometry(null, stroke, line);
    }

    private static void DrawSmoothBars(
        DrawingContext ctx, float[] vals, float[]? holds, Rect plot, IBrush barBrush, bool showPeakCaps, bool needsBottomFade)
    {
        int barCount = Math.Clamp((int)(plot.Width / 5.5), 40, 96);
        double step = plot.Width / barCount;
        double gap = step >= 5.0 ? 1.4 : 0.8;
        double bw = Math.Max(1.6, step - gap);

        for (int i = 0; i < barCount; i++)
        {
            float t0 = i / (float)barCount;
            float t1 = (i + 1) / (float)barCount;
            float mag = RangeMax(vals, t0, t1);
            double x = plot.X + i * step + gap * 0.5;

            if (mag > 0.008f)
            {
                double bh = mag * plot.Height;
                double y = plot.Bottom - bh;
                var rect = new Rect(x, y, bw, bh);
                ctx.DrawRectangle(barBrush, null, rect, 1.0, 1.0);
                if (needsBottomFade)
                    ctx.DrawRectangle(BottomFadeOverlay, null, rect, 1.0, 1.0);
            }

            if (showPeakCaps && holds is not null)
            {
                float hMag = RangeMax(holds, t0, t1);
                if (hMag > 0.015f)
                {
                    double hy = plot.Bottom - hMag * plot.Height;
                    ctx.DrawRectangle(BarHoldCapBrush, null, new Rect(x, hy - 1.2, bw, 1.5));
                }
            }
        }
    }

    private static void DrawGrid(DrawingContext ctx, Rect plot, double maxHz, double floorDb, bool linear, bool showLabels)
    {
        double logSpan = Math.Log(maxHz / AudioDspAnalyzerCore.SpectrumMinHz);
        double[] freqs = linear ? LinGridFreqs : LogGridFreqs;

        double lastLblRight = double.NegativeInfinity;
        foreach (double hz in freqs)
        {
            if (hz > maxHz + 1.0) continue;
            double normX = linear
                ? Math.Clamp(hz / maxHz, 0.0, 1.0)
                : Math.Clamp(Math.Log(hz / AudioDspAnalyzerCore.SpectrumMinHz) / logSpan, 0.0, 1.0);
            double x = plot.X + normX * plot.Width;
            bool is16k = Math.Abs(hz - 16000.0) < 1.0;
            bool major = linear ? (hz is 8000 or 16000 or 20000 or 24000) : (hz is 100 or 1000 or 10000 or 24000);
            Pen pen = is16k ? Air16kPen : (major ? MajorGridPen : MinorGridPen);
            ctx.DrawLine(pen, new Point(x, plot.Top), new Point(x, plot.Bottom));

            if (showLabels)
            {
                string lbl = hz >= 1000 ? $"{hz / 1000.0:0}k" : $"{hz:0}";
                var ft = new FormattedText(lbl, CultureInfo.InvariantCulture, FlowDirection.LeftToRight, MonoTiny, 8.0, is16k ? AirLabelBrush : AxisLabelBrush);
                double lx = Math.Clamp(x - ft.Width * 0.5, plot.Left, Math.Max(plot.Left, plot.Right - ft.Width));
                if (lx >= lastLblRight + 4.0)
                {
                    ctx.DrawText(ft, new Point(lx, plot.Bottom + 2));
                    lastLblRight = lx + ft.Width;
                }
            }
        }

        // Horizontal dB grid every 12 dB (0 down to FloorDb)
        double spanDb = Math.Max(24.0, 0.0 - floorDb);
        for (int db = 0; db >= (int)floorDb; db -= 12)
        {
            double normY = Math.Clamp((db - floorDb) / spanDb, 0.0, 1.0);
            double y = plot.Bottom - normY * plot.Height;
            ctx.DrawLine(db is 0 or -24 or -48 ? MajorGridPen : MinorGridPen, new Point(plot.Left, y), new Point(plot.Right, y));

            if (showLabels && db < 0 && y > plot.Top + 4 && y < plot.Bottom - 4)
            {
                var ft = new FormattedText($"{db}", CultureInfo.InvariantCulture, FlowDirection.LeftToRight, MonoTiny, 7.8, AxisLabelBrush);
                ctx.DrawText(ft, new Point(Math.Max(2, plot.Left - ft.Width - 4), y - ft.Height * 0.5));
            }
        }
    }

    private static StreamGeometry BuildSmoothCurveGeometry(float[] vals, Rect plot, bool closeToBottom)
    {
        int n = vals.Length;
        // Keep ~1 control point per 1.5-2.0 px so 512-pt FFT 65536 detail stays razor-sharp at 60 FPS
        int targetPts = Math.Clamp((int)(plot.Width / 1.8), 96, n);
        int stride = Math.Max(1, n / targetPts);
        int count = ((n - 1) / stride) + 1;
        if (count < 2) count = 2;

        Span<double> xs = stackalloc double[count];
        Span<double> ys = stackalloc double[count];

        for (int i = 0; i < count; i++)
        {
            int srcIdx = (i == count - 1) ? (n - 1) : (i * stride);
            double frac = srcIdx / (double)(n - 1);
            xs[i] = plot.X + frac * plot.Width;
            ys[i] = plot.Bottom - Math.Clamp(vals[srcIdx], 0f, 1f) * plot.Height;
        }

        var geo = new StreamGeometry();
        using var g = geo.Open();

        if (closeToBottom)
        {
            g.BeginFigure(new Point(xs[0], plot.Bottom), true);
            g.LineTo(new Point(xs[0], ys[0]));
        }
        else
        {
            g.BeginFigure(new Point(xs[0], ys[0]), false);
        }

        for (int i = 0; i < count - 1; i++)
        {
            int i0 = Math.Max(0, i - 1);
            int i1 = i;
            int i2 = i + 1;
            int i3 = Math.Min(count - 1, i + 2);

            double cp1x = xs[i1] + (xs[i2] - xs[i0]) / 6.0;
            double cp1y = Math.Clamp(ys[i1] + (ys[i2] - ys[i0]) / 6.0, plot.Top, plot.Bottom);
            double cp2x = xs[i2] - (xs[i3] - xs[i1]) / 6.0;
            double cp2y = Math.Clamp(ys[i2] - (ys[i3] - ys[i1]) / 6.0, plot.Top, plot.Bottom);

            g.CubicBezierTo(new Point(cp1x, cp1y), new Point(cp2x, cp2y), new Point(xs[i2], ys[i2]));
        }

        if (closeToBottom)
        {
            g.LineTo(new Point(xs[count - 1], plot.Bottom));
            g.EndFigure(true);
        }
        else
        {
            g.EndFigure(false);
        }

        return geo;
    }

    private static float RangeMax(float[] arr, float t0, float t1)
    {
        int n = arr.Length;
        int i0 = Math.Clamp((int)(t0 * (n - 1)), 0, n - 1);
        int i1 = Math.Clamp((int)MathF.Ceiling(t1 * (n - 1)), i0, n - 1);
        float best = 0f;
        for (int i = i0; i <= i1; i++)
        {
            float v = Math.Clamp(arr[i], 0f, 1f);
            if (v > best) best = v;
        }
        return best;
    }

    private static float SampleInterpolated(float[] arr, float normX)
    {
        if (arr.Length == 0) return -120f;
        float pos = Math.Clamp(normX, 0f, 1f) * (arr.Length - 1);
        int i0 = Math.Clamp((int)pos, 0, arr.Length - 1);
        int i1 = Math.Min(arr.Length - 1, i0 + 1);
        float f = pos - i0;
        return arr[i0] * (1f - f) + arr[i1] * f;
    }

    private static LinearGradientBrush CreateVerticalFill(string topHex, string midHex, string botHex) => new()
    {
        StartPoint = new RelativePoint(0, 0, RelativeUnit.Relative),
        EndPoint = new RelativePoint(0, 1, RelativeUnit.Relative),
        GradientStops =
        {
            new GradientStop(Color.Parse(topHex), 0.00),
            new GradientStop(Color.Parse(midHex), 0.56),
            new GradientStop(Color.Parse(botHex), 1.00),
        },
    };
}

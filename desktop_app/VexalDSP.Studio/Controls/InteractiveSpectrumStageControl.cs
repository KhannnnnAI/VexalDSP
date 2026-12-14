using System;
using System.Collections.Generic;
using System.Globalization;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Data;
using Avalonia.Input;
using Avalonia.Media;
using VexalDSP.Studio.Models;

namespace VexalDSP.Studio.Controls;

/// <summary>
/// Hero Center Interactive Studio Stage (FabFilter Pro-Q 3 / iZotope Ozone 11 style):
/// - Real-time 0-24 kHz smooth filled RTA Spectrum + Peak-Hold Trace
/// - Real visual LPF 36 dB/oct roll-off curve + DRAGGABLE Rose Handle for Studio LPF (16.5-22.0 kHz)
/// - DRAGGABLE Amber Handle for FIR Crossover (8.0-16.0 kHz when manual)
/// - Input Spectral Cutoff reference line + 16 kHz AI Air boundary
/// - Integrated Seekable Stereo Waveform strip at bottom (Split / RTA / Waveform modes)
/// </summary>
public sealed class InteractiveSpectrumStageControl : Control
{
    public static readonly StyledProperty<AudioAnalysisFrame?> AnalysisFrameProperty =
        AvaloniaProperty.Register<InteractiveSpectrumStageControl, AudioAnalysisFrame?>(nameof(AnalysisFrame));

    public static readonly StyledProperty<IReadOnlyList<float>?> WaveformPeaksProperty =
        AvaloniaProperty.Register<InteractiveSpectrumStageControl, IReadOnlyList<float>?>(nameof(WaveformPeaks));

    public static readonly StyledProperty<StereoWaveformData?> StereoWaveformProperty =
        AvaloniaProperty.Register<InteractiveSpectrumStageControl, StereoWaveformData?>(nameof(StereoWaveform));

    public static readonly StyledProperty<double> PlaybackProgressProperty =
        AvaloniaProperty.Register<InteractiveSpectrumStageControl, double>(nameof(PlaybackProgress), 0.0);

    public static readonly StyledProperty<double> InputCutoffHzProperty =
        AvaloniaProperty.Register<InteractiveSpectrumStageControl, double>(nameof(InputCutoffHz), 15200.0);

    public static readonly StyledProperty<double> GenreLpfKhzProperty =
        AvaloniaProperty.Register<InteractiveSpectrumStageControl, double>(
            nameof(GenreLpfKhz), 19.8, defaultBindingMode: BindingMode.TwoWay);

    public static readonly StyledProperty<double> CrossoverHzProperty =
        AvaloniaProperty.Register<InteractiveSpectrumStageControl, double>(
            nameof(CrossoverHz), 10000.0, defaultBindingMode: BindingMode.TwoWay);

    public static readonly StyledProperty<bool> IsAutoCrossoverProperty =
        AvaloniaProperty.Register<InteractiveSpectrumStageControl, bool>(nameof(IsAutoCrossover), true);

    public static readonly StyledProperty<int> ViewModeProperty =
        AvaloniaProperty.Register<InteractiveSpectrumStageControl, int>(nameof(ViewMode), 0); // 0=Split, 1=RTA Only, 2=Waveform Only

    public event Action<double>? SeekRequested;

    private enum DragTarget { None, LpfHandle, CrossoverHandle, WaveformSeek }
    private DragTarget _dragTarget = DragTarget.None;
    private Point? _hoverPos;

    private static readonly Typeface MonoSmall = new("Cascadia Mono, Consolas, monospace", FontStyle.Normal, FontWeight.SemiBold);
    private static readonly IBrush CanvasBg = new SolidColorBrush(Color.Parse("#05070C"));
    private static readonly IBrush WaveBg = new SolidColorBrush(Color.Parse("#080B13"));
    private static readonly Pen GridMajorPen = new(new SolidColorBrush(Color.Parse("#1A2336")), 1.0);
    private static readonly Pen GridSubPen = new(new SolidColorBrush(Color.Parse("#101726")), 1.0);
    private static readonly Pen DividerPen = new(new SolidColorBrush(Color.Parse("#232E45")), 1.0);

    private static readonly LinearGradientBrush RtaFillBrush = new()
    {
        StartPoint = new RelativePoint(0, 0, RelativeUnit.Relative),
        EndPoint = new RelativePoint(0, 1, RelativeUnit.Relative),
        GradientStops =
        {
            new GradientStop(Color.Parse("#6693C5FD"), 0.0),
            new GradientStop(Color.Parse("#364F46E5"), 0.52),
            new GradientStop(Color.Parse("#080B1426"), 1.0),
        },
    };
    private static readonly Pen RtaGlowPen = new(new SolidColorBrush(Color.Parse("#3038BDF8")), 4.0, lineCap: PenLineCap.Round, lineJoin: PenLineJoin.Round);
    private static readonly Pen RtaLinePen = new(new SolidColorBrush(Color.Parse("#E6F2FF")), 1.6, lineCap: PenLineCap.Round, lineJoin: PenLineJoin.Round);
    private static readonly Pen PeakHoldPen = new(new SolidColorBrush(Color.Parse("#55CBD5E1")), 0.95);

    private static readonly Pen LpfCurvePen = new(new SolidColorBrush(Color.Parse("#F43F5E")), 2.0);
    private static readonly IBrush LpfCutShadeBrush = new SolidColorBrush(Color.Parse("#1DF43F5E"));
    private static readonly IBrush LpfHandleBrush = new SolidColorBrush(Color.Parse("#F43F5E"));

    private static readonly Pen CrossoverPen = new(new SolidColorBrush(Color.Parse("#CCF59E0B")), 1.5, DashStyle.Dash);
    private static readonly IBrush CrossoverHandleBrush = new SolidColorBrush(Color.Parse("#F59E0B"));

    private static readonly Pen InputCutoffPen = new(new SolidColorBrush(Color.Parse("#8894A3B8")), 1.1, DashStyle.Dot);
    private static readonly Pen Boundary16kPen = new(new SolidColorBrush(Color.Parse("#5522D3EE")), 1.1, DashStyle.Dash);

    private static readonly IBrush WavePlayedBrush = new SolidColorBrush(Color.Parse("#10B981"));
    private static readonly IBrush WaveUnplayedBrush = new SolidColorBrush(Color.Parse("#334155"));
    private static readonly Pen PlayheadPen = new(new SolidColorBrush(Color.Parse("#F8FAFC")), 1.8);

    private static readonly IBrush TextDimBrush = new SolidColorBrush(Color.Parse("#64748B"));
    private static readonly IBrush TextCyanBrush = new SolidColorBrush(Color.Parse("#22D3EE"));
    private static readonly IBrush TextRoseBrush = new SolidColorBrush(Color.Parse("#FB7185"));
    private static readonly IBrush TextAmberBrush = new SolidColorBrush(Color.Parse("#FBBF24"));
    private static readonly IBrush BadgeBgBrush = new SolidColorBrush(Color.Parse("#CC0A0F1A"));

    static InteractiveSpectrumStageControl()
    {
        AffectsRender<InteractiveSpectrumStageControl>(
            AnalysisFrameProperty, WaveformPeaksProperty, StereoWaveformProperty, PlaybackProgressProperty,
            InputCutoffHzProperty, GenreLpfKhzProperty, CrossoverHzProperty,
            IsAutoCrossoverProperty, ViewModeProperty);
    }

    public AudioAnalysisFrame? AnalysisFrame { get => GetValue(AnalysisFrameProperty); set => SetValue(AnalysisFrameProperty, value); }
    public IReadOnlyList<float>? WaveformPeaks { get => GetValue(WaveformPeaksProperty); set => SetValue(WaveformPeaksProperty, value); }
    public StereoWaveformData? StereoWaveform { get => GetValue(StereoWaveformProperty); set => SetValue(StereoWaveformProperty, value); }
    public double PlaybackProgress { get => GetValue(PlaybackProgressProperty); set => SetValue(PlaybackProgressProperty, value); }
    public double InputCutoffHz { get => GetValue(InputCutoffHzProperty); set => SetValue(InputCutoffHzProperty, value); }
    public double GenreLpfKhz { get => GetValue(GenreLpfKhzProperty); set => SetValue(GenreLpfKhzProperty, value); }
    public double CrossoverHz { get => GetValue(CrossoverHzProperty); set => SetValue(CrossoverHzProperty, value); }
    public bool IsAutoCrossover { get => GetValue(IsAutoCrossoverProperty); set => SetValue(IsAutoCrossoverProperty, value); }
    public int ViewMode { get => GetValue(ViewModeProperty); set => SetValue(ViewModeProperty, value); }

    private void GetLayout(out Rect rtaRect, out Rect waveRect)
    {
        double w = Bounds.Width;
        double h = Bounds.Height;
        if (ViewMode == 1) // RTA Only
        {
            rtaRect = new Rect(0, 0, w, h);
            waveRect = default;
        }
        else if (ViewMode == 2) // Waveform Only
        {
            rtaRect = default;
            waveRect = new Rect(0, 0, w, h);
        }
        else // Split (67% RTA / 33% Stereo L/R Multiband Waveform)
        {
            double waveH = Math.Clamp(h * 0.33, 66, 98);
            rtaRect = new Rect(0, 0, w, Math.Max(40, h - waveH));
            waveRect = new Rect(0, rtaRect.Height, w, waveH);
        }
    }

    protected override void OnPointerMoved(PointerEventArgs e)
    {
        base.OnPointerMoved(e);
        var pos = e.GetPosition(this);
        _hoverPos = pos;
        GetLayout(out var rtaRect, out var waveRect);

        if (_dragTarget == DragTarget.LpfHandle && rtaRect.Width > 10)
        {
            double hz = XToFreq(pos.X, rtaRect);
            double khz = Math.Round(Math.Clamp(hz / 1000.0, 16.5, 24.0), 1);
            SetCurrentValue(GenreLpfKhzProperty, khz);
            e.Handled = true;
            return;
        }
        if (_dragTarget == DragTarget.CrossoverHandle && rtaRect.Width > 10)
        {
            double hz = Math.Round(Math.Clamp(XToFreq(pos.X, rtaRect), 8000.0, 16000.0) / 200.0) * 200.0;
            SetCurrentValue(CrossoverHzProperty, hz);
            e.Handled = true;
            return;
        }
        if (_dragTarget == DragTarget.WaveformSeek && waveRect.Width > 10)
        {
            double ratio = Math.Clamp((pos.X - waveRect.X) / waveRect.Width, 0.0, 1.0);
            PlaybackProgress = ratio;
            SeekRequested?.Invoke(ratio);
            e.Handled = true;
            return;
        }

        // Hover cursor hints
        if (rtaRect.Height > 10 && rtaRect.Contains(pos))
        {
            double lpfX = FreqToX(GenreLpfKhz * 1000.0, rtaRect);
            double xoX = FreqToX(CrossoverHz, rtaRect);
            if (Math.Abs(pos.X - lpfX) <= 12 || (!IsAutoCrossover && Math.Abs(pos.X - xoX) <= 12))
                Cursor = new Cursor(StandardCursorType.SizeWestEast);
            else
                Cursor = new Cursor(StandardCursorType.Cross);
        }
        else if (waveRect.Height > 10 && waveRect.Contains(pos))
        {
            Cursor = new Cursor(StandardCursorType.Hand);
        }
        else
        {
            Cursor = Cursor.Default;
        }

        InvalidateVisual();
    }

    protected override void OnPointerExited(PointerEventArgs e)
    {
        base.OnPointerExited(e);
        _hoverPos = null;
        InvalidateVisual();
    }

    protected override void OnPointerPressed(PointerPressedEventArgs e)
    {
        base.OnPointerPressed(e);
        var pos = e.GetPosition(this);
        GetLayout(out var rtaRect, out var waveRect);

        if (rtaRect.Height > 10 && rtaRect.Contains(pos))
        {
            double lpfX = FreqToX(GenreLpfKhz * 1000.0, rtaRect);
            double xoX = FreqToX(CrossoverHz, rtaRect);

            if (Math.Abs(pos.X - lpfX) <= 14)
            {
                _dragTarget = DragTarget.LpfHandle;
                e.Pointer.Capture(this);
                e.Handled = true;
                return;
            }
            if (!IsAutoCrossover && Math.Abs(pos.X - xoX) <= 14)
            {
                _dragTarget = DragTarget.CrossoverHandle;
                e.Pointer.Capture(this);
                e.Handled = true;
                return;
            }
        }

        if (waveRect.Height > 10 && waveRect.Contains(pos))
        {
            _dragTarget = DragTarget.WaveformSeek;
            e.Pointer.Capture(this);
            double ratio = Math.Clamp((pos.X - waveRect.X) / waveRect.Width, 0.0, 1.0);
            PlaybackProgress = ratio;
            SeekRequested?.Invoke(ratio);
            e.Handled = true;
        }
    }

    protected override void OnPointerReleased(PointerReleasedEventArgs e)
    {
        base.OnPointerReleased(e);
        if (_dragTarget != DragTarget.None)
        {
            _dragTarget = DragTarget.None;
            e.Pointer.Capture(null);
            e.Handled = true;
        }
    }

    public override void Render(DrawingContext ctx)
    {
        double w = Bounds.Width;
        double h = Bounds.Height;
        if (w < 40 || h < 40) return;

        GetLayout(out var rtaRect, out var waveRect);

        if (rtaRect.Height > 10)
            RenderRtaStage(ctx, rtaRect);

        if (waveRect.Height > 10)
        {
            if (rtaRect.Height > 10)
                ctx.DrawLine(DividerPen, new Point(0, waveRect.Y), new Point(w, waveRect.Y));
            RenderWaveformStrip(ctx, waveRect);
        }
    }

    private void RenderRtaStage(DrawingContext ctx, Rect rect)
    {
        ctx.DrawRectangle(CanvasBg, null, rect);

        double padL = 34;
        double padR = 10;
        double padT = 20;
        double padB = 18;
        var plot = new Rect(rect.X + padL, rect.Y + padT, Math.Max(20, rect.Width - padL - padR), Math.Max(20, rect.Height - padT - padB));

        // Horizontal dB Grid (-72, -54, -36, -18, 0 dB)
        int[] dbTicks = { 0, -18, -36, -54, -72 };
        for (int i = 0; i < dbTicks.Length; i++)
        {
            double gy = plot.Y + (i / (double)(dbTicks.Length - 1)) * plot.Height;
            ctx.DrawLine(i == 0 ? GridMajorPen : GridSubPen, new Point(plot.X, gy), new Point(plot.Right, gy));
            var ft = new FormattedText($"{dbTicks[i]}", CultureInfo.InvariantCulture, FlowDirection.LeftToRight, MonoSmall, 8.8, TextDimBrush);
            ctx.DrawText(ft, new Point(plot.X - ft.Width - 5, gy - ft.Height * 0.5));
        }

        // Frequency Grid (2k, 4k, 8k, 10k, 12k, 16k, 18k, 20k, 22k, 24k)
        double[] freqTicks = { 2000, 4000, 8000, 10000, 12000, 16000, 18000, 20000, 22000, 24000 };
        foreach (double f in freqTicks)
        {
            double tx = FreqToX(f, plot);
            ctx.DrawLine(f == 16000 ? Boundary16kPen : GridSubPen, new Point(tx, plot.Y), new Point(tx, plot.Bottom));
            var ft = new FormattedText($"{(int)(f / 1000)}k", CultureInfo.InvariantCulture, FlowDirection.LeftToRight, MonoSmall, 8.8, f == 16000 ? TextCyanBrush : TextDimBrush);
            ctx.DrawText(ft, new Point(Math.Clamp(tx - ft.Width * 0.5, plot.X, plot.Right - ft.Width), plot.Bottom + 3));
        }

        // Shaded attenuation region above Studio LPF (bypassed at 24.0 kHz Full Upscale!)
        double lpfHz = Math.Clamp(GenreLpfKhz * 1000.0, 16500.0, 24000.0);
        double lpfX = FreqToX(lpfHz, plot);
        if (lpfHz < 23600.0 && lpfX < plot.Right)
            ctx.DrawRectangle(LpfCutShadeBrush, null, new Rect(lpfX, plot.Y, plot.Right - lpfX, plot.Height));

        // Live High-Res 256-Band 0-24 kHz Cubic Bezier RTA & Peak Hold Trace
        var frame = AnalysisFrame;
        if (frame is not null && frame.LinearSpectrum256.Length > 2)
        {
            DrawSmoothArea(ctx, plot, frame.LinearSpectrum256, RtaFillBrush, RtaGlowPen, RtaLinePen);
            if (frame.LinearPeakHold256.Length == frame.LinearSpectrum256.Length)
                DrawSmoothPolyline(ctx, plot, frame.LinearPeakHold256, PeakHoldPen);
        }

        // Real-time visual LPF Roll-off Curve (hidden when 24.0 kHz Full Upscale Bypass is active)
        if (lpfHz < 23600.0)
            DrawLpfResponseCurve(ctx, plot, lpfHz);

        // Input Spectral Ceiling Line
        if (InputCutoffHz is >= 4000 and <= 22000)
        {
            double inX = FreqToX(InputCutoffHz, plot);
            ctx.DrawLine(InputCutoffPen, new Point(inX, plot.Y), new Point(inX, plot.Bottom));
            DrawTopPill(ctx, $"IN {InputCutoffHz / 1000.0:F1}k", inX, plot.Y - 15, TextDimBrush, plot);
        }

        // Crossover Vertical Line + Handle
        double effectiveXoHz = IsAutoCrossover ? Math.Clamp(InputCutoffHz - 600.0, 9200.0, 15200.0) : CrossoverHz;
        double xoX = FreqToX(effectiveXoHz, plot);
        ctx.DrawLine(CrossoverPen, new Point(xoX, plot.Y), new Point(xoX, plot.Bottom));
        if (!IsAutoCrossover)
        {
            ctx.DrawEllipse(CrossoverHandleBrush, new Pen(Brushes.White, 1.4), new Point(xoX, plot.Y + plot.Height * 0.42), 5.5, 5.5);
        }
        DrawTopPill(ctx, IsAutoCrossover ? $"AUTO XO {effectiveXoHz / 1000.0:F1}k" : $"XO {effectiveXoHz / 1000.0:F1}k ⇄", xoX, plot.Y - 15, TextAmberBrush, plot);

        // Draggable Studio LPF Handle
        double handleY = plot.Y + plot.Height * 0.22;
        ctx.DrawEllipse(new SolidColorBrush(Color.Parse("#44F43F5E")), null, new Point(lpfX, handleY), 11, 11);
        ctx.DrawEllipse(LpfHandleBrush, new Pen(Brushes.White, 1.6), new Point(lpfX, handleY), 6, 6);
        DrawTopPill(ctx, $"LPF {GenreLpfKhz:F1}k ⇄", lpfX, plot.Y - 15, TextRoseBrush, plot);

        // Hover crosshair frequency & true raw dBFS pitch readout
        if (_hoverPos.HasValue && plot.Contains(_hoverPos.Value))
        {
            double normX = Math.Clamp((_hoverPos.Value.X - plot.X) / Math.Max(1.0, plot.Width), 0.0, 1.0);
            double hoverHz = normX * 24000.0;
            double hoverDb = frame is not null && frame.LinearRawDb256.Length > 1
                ? SampleRawDb(frame.LinearRawDb256, normX)
                : -((_hoverPos.Value.Y - plot.Y) / plot.Height) * 84.0;
            string tip = hoverDb <= -95.0
                ? $"{hoverHz / 1000.0:F2} kHz  •  -inf dB  •  {AudioAnalysisFrame.FormatNoteAndCents(hoverHz)}"
                : $"{hoverHz / 1000.0:F2} kHz  •  {hoverDb:F1} dBFS  •  {AudioAnalysisFrame.FormatNoteAndCents(hoverHz)}";
            var ft = new FormattedText(tip, CultureInfo.InvariantCulture, FlowDirection.LeftToRight, MonoSmall, 9.5, TextCyanBrush);
            double bx = Math.Clamp(_hoverPos.Value.X + 10, plot.X + 4, plot.Right - ft.Width - 14);
            double by = Math.Clamp(_hoverPos.Value.Y - 22, plot.Y + 4, plot.Bottom - 20);
            ctx.DrawRectangle(BadgeBgBrush, GridMajorPen, new Rect(bx - 5, by - 2, ft.Width + 10, ft.Height + 4), 4, 4);
            ctx.DrawText(ft, new Point(bx, by));
        }
    }

    private static void DrawLpfResponseCurve(DrawingContext ctx, Rect plot, double lpfHz)
    {
        var geo = new StreamGeometry();
        using (var g = geo.Open())
        {
            const int steps = 80;
            double passY = plot.Y + plot.Height * 0.22;
            for (int i = 0; i <= steps; i++)
            {
                double t = i / (double)steps;
                double f = t * 24000.0;
                double x = plot.X + t * plot.Width;
                // 6th-order Butterworth magnitude response
                double ratio = f / Math.Max(1000.0, lpfHz);
                double attenDb = -10.0 * Math.Log10(1.0 + Math.Pow(ratio, 12.0));
                double y = Math.Clamp(passY - (attenDb / 78.0) * (plot.Bottom - passY), passY, plot.Bottom);
                if (i == 0) g.BeginFigure(new Point(x, y), false);
                else g.LineTo(new Point(x, y));
            }
            g.EndFigure(false);
        }
        ctx.DrawGeometry(null, LpfCurvePen, geo);
    }

    private static void DrawSmoothArea(DrawingContext ctx, Rect plot, float[] vals, IBrush fill, Pen glow, Pen stroke)
    {
        var area = BuildCubicGeometry(plot, vals, closeToBottom: true);
        var line = BuildCubicGeometry(plot, vals, closeToBottom: false);
        ctx.DrawGeometry(fill, null, area);
        ctx.DrawGeometry(null, glow, line);
        ctx.DrawGeometry(null, stroke, line);
    }

    private static void DrawSmoothPolyline(DrawingContext ctx, Rect plot, float[] vals, Pen stroke)
    {
        var geo = BuildCubicGeometry(plot, vals, closeToBottom: false);
        ctx.DrawGeometry(null, stroke, geo);
    }

    private static StreamGeometry BuildCubicGeometry(Rect plot, float[] vals, bool closeToBottom)
    {
        int n = vals.Length;
        Span<double> xs = stackalloc double[n];
        Span<double> ys = stackalloc double[n];
        for (int i = 0; i < n; i++)
        {
            xs[i] = plot.X + (i / (double)(n - 1)) * plot.Width;
            ys[i] = plot.Bottom - Math.Clamp(vals[i], 0f, 1f) * plot.Height;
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

        for (int i = 0; i < n - 1; i++)
        {
            int i0 = Math.Max(0, i - 1);
            int i2 = i + 1;
            int i3 = Math.Min(n - 1, i + 2);
            double cp1x = xs[i] + (xs[i2] - xs[i0]) / 6.0;
            double cp1y = Math.Clamp(ys[i] + (ys[i2] - ys[i0]) / 6.0, plot.Top, plot.Bottom);
            double cp2x = xs[i2] - (xs[i3] - xs[i]) / 6.0;
            double cp2y = Math.Clamp(ys[i2] - (ys[i3] - ys[i]) / 6.0, plot.Top, plot.Bottom);
            g.CubicBezierTo(new Point(cp1x, cp1y), new Point(cp2x, cp2y), new Point(xs[i2], ys[i2]));
        }

        if (closeToBottom)
        {
            g.LineTo(new Point(xs[n - 1], plot.Bottom));
            g.EndFigure(true);
        }
        else
        {
            g.EndFigure(false);
        }
        return geo;
    }

    private static double SampleRawDb(float[] arr, double normX)
    {
        double pos = Math.Clamp(normX, 0.0, 1.0) * (arr.Length - 1);
        int i0 = Math.Clamp((int)pos, 0, arr.Length - 1);
        int i1 = Math.Min(arr.Length - 1, i0 + 1);
        double f = pos - i0;
        return arr[i0] * (1.0 - f) + arr[i1] * f;
    }

    private readonly TimelineWaveBitmapCache _timelineCache = new();

    private void RenderWaveformStrip(DrawingContext ctx, Rect rect)
    {
        ctx.DrawRectangle(Brushes.Black, null, rect);

        double laneH = rect.Height * 0.5;
        double midL = rect.Y + laneH * 0.5;
        double midR = rect.Y + laneH + laneH * 0.5;
        double splitY = rect.Y + laneH;

        double prog = Math.Clamp(PlaybackProgress, 0.0, 1.0);
        double playX = rect.X + prog * rect.Width;

        var sw = StereoWaveform;
        if (sw is not null && sw.Count > 0)
        {
            // Pixel-accurate MiniMeters timeline: dimmed full track + bright played region via clip
            double scale = TopLevel.GetTopLevel(this)?.RenderScaling ?? 1.0;
            int pw = Math.Max(8, (int)Math.Round(rect.Width * scale));
            int ph = Math.Max(8, (int)Math.Round(rect.Height * scale));
            _timelineCache.Ensure(sw, pw, ph);

            var src = new Rect(0, 0, _timelineCache.PixelWidth, _timelineCache.PixelHeight);
            ctx.DrawImage(_timelineCache.Dim!, src, rect);
            if (playX > rect.X + 0.5)
            {
                using (ctx.PushClip(new Rect(rect.X, rect.Y, playX - rect.X, rect.Height)))
                    ctx.DrawImage(_timelineCache.Bright!, src, rect);
            }

            DrawChannelBadge(ctx, "L", rect.X + 4, rect.Y + 3);
            DrawChannelBadge(ctx, "R", rect.X + 4, splitY + 3);
        }
        else if (WaveformPeaks is { Count: > 0 } peaks)
        {
            // Fallback mono peaks until the Stereo MiniMeters analysis finishes (~150 ms)
            int n = peaks.Count;
            double step = rect.Width / n;
            double barW = Math.Max(1.3, step - 0.8);
            double maxHalf = Math.Max(4.0, (laneH - 6.0) * 0.46);
            for (int i = 0; i < n; i++)
            {
                float p = Math.Clamp(peaks[i], 0.04f, 1.0f);
                double x = rect.X + i * step;
                double hh = Math.Max(1.2, p * maxHalf);
                IBrush b = (x + barW * 0.5) <= playX ? WavePlayedBrush : WaveUnplayedBrush;
                ctx.DrawRectangle(b, null, new Rect(x, midL - hh, barW, hh * 2.0), 0.8, 0.8);
                ctx.DrawRectangle(b, null, new Rect(x, midR - hh, barW, hh * 2.0), 0.8, 0.8);
            }
            DrawChannelBadge(ctx, "L", rect.X + 4, rect.Y + 3);
            DrawChannelBadge(ctx, "R", rect.X + 4, splitY + 3);
        }
        else
        {
            var ft = new FormattedText("DRAG & DROP AUDIO ANYWHERE  •  STEREO L/R MINIMETERS TIMELINE", CultureInfo.InvariantCulture, FlowDirection.LeftToRight, MonoSmall, 9.5, TextDimBrush);
            ctx.DrawText(ft, new Point(rect.X + (rect.Width - ft.Width) * 0.5, splitY - ft.Height * 0.5));
        }

        // Crisp full-height Playhead
        ctx.DrawLine(PlayheadPen, new Point(playX, rect.Y + 1), new Point(playX, rect.Bottom - 1));
    }

    private static void DrawChannelBadge(DrawingContext ctx, string label, double x, double y)
    {
        ctx.DrawRectangle(BadgeBgBrush, GridMajorPen, new Rect(x, y, 14, 13), 3, 3);
        var ft = new FormattedText(label, CultureInfo.InvariantCulture, FlowDirection.LeftToRight, MonoSmall, 8.5, Brushes.White);
        ctx.DrawText(ft, new Point(x + (14 - ft.Width) * 0.5, y + 1));
    }

    private static double FreqToX(double hz, Rect plot)
        => plot.X + Math.Clamp(hz / 24000.0, 0.0, 1.0) * plot.Width;

    private static double XToFreq(double x, Rect plot)
        => Math.Clamp((x - plot.X) / Math.Max(1.0, plot.Width), 0.0, 1.0) * 24000.0;

    private static void DrawTopPill(DrawingContext ctx, string text, double centerX, double y, IBrush fg, Rect bounds)
    {
        var ft = new FormattedText(text, CultureInfo.InvariantCulture, FlowDirection.LeftToRight, MonoSmall, 9.0, fg);
        double x = Math.Clamp(centerX - ft.Width * 0.5, bounds.X, Math.Max(bounds.X, bounds.Right - ft.Width));
        ctx.DrawText(ft, new Point(x, y));
    }
}

using System;
using System.Collections.Generic;
using System.Globalization;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Media;
using VexalDSP.Studio.Models;

namespace VexalDSP.Studio.Controls;

/// <summary>
/// Circular Broadcast Phase Analysis Wheel (Adobe Audition Phase Wheel style):
/// - 100% geometrically circular concentric green radar rings (rx == ry)
/// - Deep red crosshair axes with Mono / Inverse / Left / Right labels
/// - Outer precision numeric rulers (-0.9 .. 0.0 .. 1.0) on expanded views
/// - Smooth white polar Phase Wheel lobe (Stokes double-angle mapping: x=(R²-L²)/(L²+R²), y=2LR/(L²+R²))
///   OR Polar phosphor scatter dots when DotMode is enabled
/// - Glowing 3D emerald-green center-of-gravity orb tracking live stereo balance &amp; phase correlation
/// </summary>
public sealed class VectorscopeControl : Control
{
    public static readonly StyledProperty<AudioAnalysisFrame?> AnalysisFrameProperty =
        AvaloniaProperty.Register<VectorscopeControl, AudioAnalysisFrame?>(nameof(AnalysisFrame));

    public static readonly StyledProperty<bool> IsFrozenProperty =
        AvaloniaProperty.Register<VectorscopeControl, bool>(nameof(IsFrozen), false);

    public static readonly StyledProperty<bool> DotModeProperty =
        AvaloniaProperty.Register<VectorscopeControl, bool>(nameof(DotMode), false);

    public static readonly StyledProperty<int> PersistenceFramesProperty =
        AvaloniaProperty.Register<VectorscopeControl, int>(nameof(PersistenceFrames), 5);

    public static readonly StyledProperty<bool> IsMiniMetersStyleProperty =
        AvaloniaProperty.Register<VectorscopeControl, bool>(nameof(IsMiniMetersStyle), false);

    private const int AngularBins = 72; // 5 degrees per sector around 360°
    private readonly float[] _binRaw = new float[AngularBins];
    private readonly float[] _binSmoothed = new float[AngularBins];
    private readonly float[] _binDisplay = new float[AngularBins];
    private readonly Queue<(float[] l, float[] r)> _trails = new();

    private float _orbX;
    private float _orbY;
    private bool _isActive;

    private static readonly Typeface UiAxisFont = new("Segoe UI, Inter, sans-serif", FontStyle.Normal, FontWeight.SemiBold);
    private static readonly Typeface MonoTiny = new("Cascadia Mono, Consolas, monospace", FontStyle.Normal, FontWeight.SemiBold);

    private static readonly Pen RadarRingPen = new(new SolidColorBrush(Color.Parse("#145C1D")), 0.85);
    private static readonly Pen RadarOuterRingPen = new(new SolidColorBrush(Color.Parse("#1D7A28")), 0.95);
    private static readonly Pen AxisRedPen = new(new SolidColorBrush(Color.Parse("#9E1C1C")), 1.0);
    private static readonly IBrush AxisRedLabel = new SolidColorBrush(Color.Parse("#DC2626"));
    private static readonly Pen RulerTickPen = new(new SolidColorBrush(Color.Parse("#8A94A6")), 0.85);
    private static readonly Pen RulerMinorTickPen = new(new SolidColorBrush(Color.Parse("#4B5563")), 0.75);
    private static readonly IBrush RulerTextBrush = new SolidColorBrush(Color.Parse("#9CA3AF"));

    private static readonly Pen WheelGlowPen = new(new SolidColorBrush(Color.Parse("#36FFFFFF")), 3.2, lineCap: PenLineCap.Round, lineJoin: PenLineJoin.Round);
    private static readonly Pen WheelLinePen = new(new SolidColorBrush(Color.Parse("#F1F5F9")), 1.25, lineCap: PenLineCap.Round, lineJoin: PenLineJoin.Round);

    private static readonly IBrush OrbHaloBrush = new SolidColorBrush(Color.Parse("#4022C55E"));
    private static readonly RadialGradientBrush OrbSphereBrush = new()
    {
        Center = new RelativePoint(0.36, 0.34, RelativeUnit.Relative),
        GradientOrigin = new RelativePoint(0.32, 0.30, RelativeUnit.Relative),
        RadiusX = new RelativeScalar(0.68, RelativeUnit.Relative),
        RadiusY = new RelativeScalar(0.68, RelativeUnit.Relative),
        GradientStops =
        {
            new GradientStop(Color.Parse("#E6FFED"), 0.00),
            new GradientStop(Color.Parse("#4ADE80"), 0.38),
            new GradientStop(Color.Parse("#16A34A"), 0.78),
            new GradientStop(Color.Parse("#14532D"), 1.00),
        },
    };

    static VectorscopeControl()
    {
        AnalysisFrameProperty.Changed.AddClassHandler<VectorscopeControl>((c, e) => c.OnFrame(e.NewValue as AudioAnalysisFrame));
        AffectsRender<VectorscopeControl>(DotModeProperty, PersistenceFramesProperty, IsMiniMetersStyleProperty);
    }

    public AudioAnalysisFrame? AnalysisFrame { get => GetValue(AnalysisFrameProperty); set => SetValue(AnalysisFrameProperty, value); }
    public bool IsFrozen { get => GetValue(IsFrozenProperty); set => SetValue(IsFrozenProperty, value); }
    public bool DotMode { get => GetValue(DotModeProperty); set => SetValue(DotModeProperty, value); }
    public int PersistenceFrames { get => GetValue(PersistenceFramesProperty); set => SetValue(PersistenceFramesProperty, value); }
    public bool IsMiniMetersStyle { get => GetValue(IsMiniMetersStyleProperty); set => SetValue(IsMiniMetersStyleProperty, value); }

    private void OnFrame(AudioAnalysisFrame? f)
    {
        if (IsFrozen || f is null || !IsEffectivelyVisible) return;

        _isActive = f.IsActive;
        float decay = PersistenceFrames switch
        {
            <= 3 => 0.72f,
            >= 9 => 0.91f,
            _ => 0.83f,
        };

        Array.Clear(_binRaw, 0, AngularBins);

        float maxAmp = 0f;
        if (f.IsActive && f.VectorL.Length > 0)
        {
            var arrL = f.VectorL;
            var arrR = f.VectorR;
            int n = Math.Min(arrL.Length, arrR.Length);

            _trails.Enqueue((arrL, arrR));
            int cap = Math.Clamp(PersistenceFrames, 2, 12);
            while (_trails.Count > cap)
                _trails.Dequeue();

            for (int i = 0; i < n; i++)
            {
                float l = arrL[i];
                float r = arrR[i];
                float p2 = l * l + r * r;
                if (p2 < 1e-6f) continue;

                float amp = MathF.Sqrt(0.5f * p2);
                if (amp > maxAmp) maxAmp = amp;

                // Exact Stokes double-angle polar mapping:
                // Mono (L==R) -> (0, +1) Top | Inverse (L==-R) -> (0, -1) Bottom
                // Left (R==0) -> (-1, 0) Left | Right (L==0) -> (+1, 0) Right
                float px = (r * r - l * l) / p2;
                float py = (2f * l * r) / p2;

                float angle = MathF.Atan2(px, py); // [-pi, +pi], 0 = top (Mono)
                float normAng = (angle + MathF.PI) / (2f * MathF.PI); // [0, 1]
                int bin = (int)MathF.Floor(normAng * AngularBins) % AngularBins;
                if (bin < 0) bin += AngularBins;

                // True linear amplitude (no artificial gamma inflation!)
                float linearMag = MathF.Min(1.0f, amp);
                if (linearMag > _binRaw[bin])
                    _binRaw[bin] = linearMag;
            }
        }
        else if (!f.IsActive)
        {
            if (_trails.Count > 0)
                _trails.Dequeue();
        }

        // Light single-pass 3-tap circular smoothing (keeps curve clean without faking stereo width)
        for (int i = 0; i < AngularBins; i++)
        {
            int im1 = (i - 1 + AngularBins) % AngularBins;
            int ip1 = (i + 1) % AngularBins;
            float spatial = _binRaw[im1] * 0.20f + _binRaw[i] * 0.60f + _binRaw[ip1] * 0.20f;

            float prev = _binSmoothed[i];
            float next = spatial > prev
                ? prev + (spatial - prev) * 0.60f
                : prev * decay;
            _binSmoothed[i] = next < 0.003f ? 0f : next;
            _binDisplay[i] = _binSmoothed[i];
        }

        // True center-of-gravity green orb synced directly with real StereoBalance & PhaseCorrelation
        bool hasAudio = f.IsActive && maxAmp > 0.002f;
        float targetX = hasAudio ? Math.Clamp(f.StereoBalance, -0.95f, 0.95f) : 0f;
        float targetY = hasAudio ? Math.Clamp(f.PhaseCorrelation * MathF.Min(1.0f, maxAmp * 1.15f), -0.95f, 0.95f) : 0f;

        _orbX += (targetX - _orbX) * 0.25f;
        _orbY += (targetY - _orbY) * 0.25f;

        InvalidateVisual();
    }

    public override void Render(DrawingContext ctx)
    {
        double w = Bounds.Width;
        double h = Bounds.Height;
        if (w < 32 || h < 32) return;

        // Pure OLED black canvas
        ctx.DrawRectangle(Brushes.Black, null, new Rect(0, 0, w, h));

        if (IsMiniMetersStyle)
        {
            RenderMiniMetersLissajous(ctx, w, h);
            return;
        }

        bool showRulers = w >= 250 && h >= 200;
        double rightRulerW = showRulers ? 28.0 : 0.0;
        double bottomRulerH = showRulers ? 18.0 : 0.0;
        double pad = showRulers ? 4.0 : 3.0;

        var plot = new Rect(
            pad,
            pad,
            Math.Max(24, w - pad * 2 - rightRulerW),
            Math.Max(24, h - pad * 2 - bottomRulerH));

        double cx = plot.X + plot.Width * 0.5;
        double cy = plot.Y + plot.Height * 0.5;
        // True 1:1 circular radius (as large & round as possible!)
        double r = Math.Min(plot.Width, plot.Height) * 0.5 - (showRulers ? 1.0 : 2.0);
        if (r < 10) return;

        using (ctx.PushClip(plot))
        {
            // 1. Perfectly circular concentric green radar rings (rx == ry == ringR)
            // Keep authentic 10 concentric green rings (matching Audition Phase Wheel screenshot) unless ultra-tiny
            double cornerDist = Math.Sqrt((plot.Width * 0.5) * (plot.Width * 0.5) + (plot.Height * 0.5) * (plot.Height * 0.5));
            int ringsPerUnit = r < 26 ? 6 : 10;
            int maxRings = Math.Clamp((int)Math.Ceiling((cornerDist / r) * ringsPerUnit), ringsPerUnit, 18);
            for (int k = 1; k <= maxRings; k++)
            {
                double ringR = r * (k / (double)ringsPerUnit);
                ctx.DrawEllipse(null, k == ringsPerUnit ? RadarOuterRingPen : RadarRingPen, new Point(cx, cy), ringR, ringR);
            }

            // 2. Crisp red horizontal & vertical axes
            ctx.DrawLine(AxisRedPen, new Point(cx, plot.Top), new Point(cx, plot.Bottom));
            ctx.DrawLine(AxisRedPen, new Point(plot.Left, cy), new Point(plot.Right, cy));

            // 3. Red cardinal labels (Mono / Inverse / Left / Right)
            double lblSize = showRulers ? 10.2 : (r >= 68 ? 9.0 : (r >= 42 ? 8.0 : 7.0));
            double vPad = r < 42 ? 1.5 : 2.5;
            DrawRedLabel(ctx, "Mono", cx, plot.Top + vPad, lblSize, centerH: true);
            DrawRedLabel(ctx, "Inverse", cx, plot.Bottom - lblSize - (r < 42 ? 3.5 : 5.0), lblSize, centerH: true);
            DrawRedLabel(ctx, "Left", plot.Left + (r < 42 ? 2.5 : 4.0), cy - lblSize - (r < 42 ? 2.5 : 4.0), lblSize, centerH: false);
            DrawRedLabelRight(ctx, "Right", plot.Right - (r < 42 ? 2.5 : 4.0), cy - lblSize - (r < 42 ? 2.5 : 4.0), lblSize);

            // 4. Signal Visualization: Smooth White Phase Wheel Curve OR Polar Phosphor Dots
            if (DotMode)
            {
                RenderPolarDots(ctx, cx, cy, r);
            }
            else
            {
                RenderPhaseWheelCurve(ctx, cx, cy, r);
            }

            // 5. Glowing 3D Emerald-Green Center-of-Gravity Orb
            double ox = cx + _orbX * r;
            double oy = cy - _orbY * r;
            double orbR = showRulers ? 5.8 : (r >= 68 ? 4.8 : (r >= 42 ? 4.0 : 3.3));
            if (_isActive || (Math.Abs(_orbX) + Math.Abs(_orbY) > 0.01f))
            {
                ctx.DrawEllipse(OrbHaloBrush, null, new Point(ox, oy), orbR * 1.75, orbR * 1.75);
            }
            ctx.DrawEllipse(OrbSphereBrush, null, new Point(ox, oy), orbR, orbR);
        }

        // 6. Outer Precision Numeric Rulers (Expanded Grid Mode, matching Adobe Audition Image 2)
        if (showRulers)
        {
            RenderRulers(ctx, plot, cx, cy, r);
        }
    }

    private void RenderPhaseWheelCurve(DrawingContext ctx, double cx, double cy, double r)
    {
        // Build closed smooth cubic Bezier loop from the 72 polar angular bins
        Span<Point> pts = stackalloc Point[AngularBins];
        float maxBin = 0f;
        for (int i = 0; i < AngularBins; i++)
        {
            float mag = Math.Clamp(_binDisplay[i], 0f, 1.0f);
            if (mag > maxBin) maxBin = mag;

            // Bin center angle in [-pi, +pi], where 0 = top (Mono)
            double angle = ((i + 0.5) / AngularBins) * (2.0 * Math.PI) - Math.PI;
            double rad = mag * r;
            double x = cx + Math.Sin(angle) * rad;
            double y = cy - Math.Cos(angle) * rad;
            pts[i] = new Point(x, y);
        }

        if (maxBin < 0.01f) return;

        var geo = new StreamGeometry();
        using (var g = geo.Open())
        {
            g.BeginFigure(pts[0], false);
            for (int i = 0; i < AngularBins; i++)
            {
                var p0 = pts[(i - 1 + AngularBins) % AngularBins];
                var p1 = pts[i];
                var p2 = pts[(i + 1) % AngularBins];
                var p3 = pts[(i + 2) % AngularBins];

                var cp1 = new Point(p1.X + (p2.X - p0.X) / 6.0, p1.Y + (p2.Y - p0.Y) / 6.0);
                var cp2 = new Point(p2.X - (p3.X - p1.X) / 6.0, p2.Y - (p3.Y - p1.Y) / 6.0);
                g.CubicBezierTo(cp1, cp2, p2);
            }
            g.EndFigure(true);
        }

        ctx.DrawGeometry(null, WheelGlowPen, geo);
        ctx.DrawGeometry(null, WheelLinePen, geo);
    }

    private void RenderMiniMetersLissajous(DrawingContext ctx, double w, double h)
    {
        double pad = 2.0;
        double cx = w * 0.5;
        double cy = h * 0.5;
        double rx = Math.Max(8.0, (Math.Min(w, h) * 0.5) - pad);
        double ry = Math.Max(8.0, (h * 0.5) - pad);

        int age = 0;
        int total = _trails.Count;
        foreach (var (arrL, arrR) in _trails)
        {
            age++;
            double ratio = age / (double)Math.Max(1, total);
            byte alpha = (byte)Math.Clamp((int)(42 + ratio * 208), 35, 250);
            var dotBrush = new SolidColorBrush(Color.FromArgb(alpha, 186, 212, 245));
            double sz = age == total ? 1.85 : 1.35;
            int n = Math.Min(arrL.Length, arrR.Length);

            for (int i = 0; i < n; i++)
            {
                float l = arrL[i];
                float rv = arrR[i];
                if (MathF.Abs(l) + MathF.Abs(rv) < 0.002f) continue;

                // Rotated 45° stereo Lissajous: Mid = vertical axis, Side = horizontal axis
                double mid = (l + rv) * 0.70710678;
                double side = (rv - l) * 0.70710678;
                double x = cx + Math.Clamp(side, -1.0, 1.0) * rx;
                double y = cy - Math.Clamp(mid, -1.0, 1.0) * ry;
                ctx.DrawRectangle(dotBrush, null, new Rect(x - sz * 0.5, y - sz * 0.5, sz, sz));
            }
        }
    }

    private void RenderPolarDots(DrawingContext ctx, double cx, double cy, double r)
    {
        int age = 0;
        int total = _trails.Count;
        foreach (var (arrL, arrR) in _trails)
        {
            age++;
            byte alpha = (byte)(40 + (age / (double)Math.Max(1, total)) * 210);
            var dotBrush = new SolidColorBrush(Color.FromArgb(alpha, 226, 248, 236));
            double sz = age == total ? 2.2 : 1.5;
            int n = Math.Min(arrL.Length, arrR.Length);

            for (int i = 0; i < n; i++)
            {
                float l = arrL[i];
                float rv = arrR[i];
                float p2 = l * l + rv * rv;
                if (p2 < 1e-5f) continue;

                float amp = MathF.Min(1.0f, MathF.Pow(MathF.Sqrt(0.5f * p2) * 1.25f, 0.72f));
                double px = (rv * rv - l * l) / p2;
                double py = (2.0 * l * rv) / p2;

                double x = cx + px * amp * r;
                double y = cy - py * amp * r;
                ctx.DrawRectangle(dotBrush, null, new Rect(x - sz * 0.5, y - sz * 0.5, sz, sz));
            }
        }
    }

    private static void RenderRulers(DrawingContext ctx, Rect plot, double cx, double cy, double r)
    {
        // Bottom X-axis ruler (-0.9 .. 0.0 .. 1.0)
        double by = plot.Bottom;
        ctx.DrawLine(RulerMinorTickPen, new Point(plot.Left, by), new Point(plot.Right, by));
        bool denseX = r * 2.0 >= 320;
        for (int half = -20; half <= 20; half++)
        {
            double val = half * 0.05;
            double x = cx + val * r;
            if (x < plot.Left - 0.5 || x > plot.Right + 0.5) continue;

            bool major = (half % 2) == 0;
            ctx.DrawLine(major ? RulerTickPen : RulerMinorTickPen, new Point(x, by), new Point(x, by + (major ? 5.0 : 2.8)));

            if (major && half > -20)
            {
                int tenth = half / 2;
                if (!denseX && (tenth % 2 != 0) && tenth != 10) continue;
                string lbl = tenth == 0 ? "0.0" : (tenth == 10 ? "1.0" : $"{tenth * 0.1:0.0}");
                var ft = new FormattedText(lbl, CultureInfo.InvariantCulture, FlowDirection.LeftToRight, MonoTiny, 7.4, RulerTextBrush);
                double lx = Math.Clamp(x - ft.Width * 0.5, plot.Left, plot.Right - ft.Width);
                ctx.DrawText(ft, new Point(lx, by + 5.5));
            }
        }

        // Right Y-axis ruler (-0.9 top .. 0.0 middle .. 1.0 bottom, matching Adobe Audition Image 2)
        double rx = plot.Right;
        ctx.DrawLine(RulerMinorTickPen, new Point(rx, plot.Top), new Point(rx, plot.Bottom));
        bool denseY = r * 2.0 >= 200;
        for (int half = -20; half <= 20; half++)
        {
            double val = half * 0.05; // -1.0 top .. +1.0 bottom
            double y = cy + val * r;
            if (y < plot.Top - 0.5 || y > plot.Bottom + 0.5) continue;

            bool major = (half % 2) == 0;
            ctx.DrawLine(major ? RulerTickPen : RulerMinorTickPen, new Point(rx, y), new Point(rx + (major ? 5.0 : 2.8), y));

            if (major && half > -20)
            {
                int tenth = half / 2;
                if (!denseY && (tenth % 2 != 0) && tenth != 10) continue;
                string lbl = tenth == 0 ? "0.0" : (tenth == 10 ? "1.0" : $"{tenth * 0.1:0.0}");
                var ft = new FormattedText(lbl, CultureInfo.InvariantCulture, FlowDirection.LeftToRight, MonoTiny, 7.4, RulerTextBrush);
                double ly = Math.Clamp(y - ft.Height * 0.5, plot.Top, plot.Bottom - ft.Height);
                ctx.DrawText(ft, new Point(rx + 6.0, ly));
            }
        }
    }

    private static void DrawRedLabel(DrawingContext ctx, string s, double x, double y, double size, bool centerH)
    {
        var ft = new FormattedText(s, CultureInfo.InvariantCulture, FlowDirection.LeftToRight, UiAxisFont, size, AxisRedLabel);
        double dx = centerH ? x - ft.Width * 0.5 : x;
        ctx.DrawText(ft, new Point(Math.Max(2, dx), Math.Max(1, y)));
    }

    private static void DrawRedLabelRight(DrawingContext ctx, string s, double rightX, double y, double size)
    {
        var ft = new FormattedText(s, CultureInfo.InvariantCulture, FlowDirection.LeftToRight, UiAxisFont, size, AxisRedLabel);
        ctx.DrawText(ft, new Point(Math.Max(2, rightX - ft.Width), Math.Max(1, y)));
    }
}

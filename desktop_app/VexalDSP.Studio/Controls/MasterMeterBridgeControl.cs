using System;
using System.Globalization;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Media;
using VexalDSP.Studio.Models;

namespace VexalDSP.Studio.Controls;

/// <summary>
/// Horizontal Bottom-Dock Master Out Meter Bridge (DJ / Broadcast Control Room style):
/// - Left cluster: MASTER OUT header, clickable CLIP latch LED, and 2-decimal LUFS LCD synced to LoudnessMode
/// - Center-Left (50%): Dual Horizontal Stereo L / R Segmented LED Peak + RMS Ladder (-60 .. 0 dBFS) + Peak Hold
/// - Center-Right (50%): Broadcast Gradient Phase Meter (-1.0 .. 0.0 .. +1.0, Red -> Yellow -> Green,
///   0.1 grid divisions, -0.9..1.0 numeric scale, dynamic phase-spread highlight window, and live white needle)
/// </summary>
public sealed class MasterMeterBridgeControl : Control
{
    public static readonly StyledProperty<AudioAnalysisFrame?> AnalysisFrameProperty =
        AvaloniaProperty.Register<MasterMeterBridgeControl, AudioAnalysisFrame?>(nameof(AnalysisFrame));

    public static readonly StyledProperty<int> LoudnessModeProperty =
        AvaloniaProperty.Register<MasterMeterBridgeControl, int>(nameof(LoudnessMode), 1);

    public event Action? ClipResetRequested;

    private Rect _clipRect;
    private float _phaseMinEnv = 0.0f;
    private float _phaseMaxEnv = 0.0f;
    private bool _phaseInit;

    private static readonly Typeface MonoBold = new("Cascadia Mono, Consolas, monospace", FontStyle.Normal, FontWeight.Bold);
    private static readonly Typeface MonoSmall = new("Cascadia Mono, Consolas, monospace", FontStyle.Normal, FontWeight.SemiBold);
    private static readonly Typeface UiHeader = new("Segoe UI, Inter, sans-serif", FontStyle.Normal, FontWeight.SemiBold);

    private static readonly IBrush WellBg = new SolidColorBrush(Color.Parse("#05070C"));
    private static readonly Pen WellBorder = new(new SolidColorBrush(Color.Parse("#1C2436")), 1);
    private static readonly IBrush OffSegBrush = new SolidColorBrush(Color.Parse("#121826"));
    private static readonly IBrush GreenSeg = new SolidColorBrush(Color.Parse("#10B981"));
    private static readonly IBrush AmberSeg = new SolidColorBrush(Color.Parse("#F59E0B"));
    private static readonly IBrush RedSeg = new SolidColorBrush(Color.Parse("#EF4444"));
    private static readonly IBrush CyanRms = new SolidColorBrush(Color.Parse("#6622D3EE"));
    private static readonly IBrush PeakHoldBrush = new SolidColorBrush(Color.Parse("#F8FAFC"));
    private static readonly IBrush DimText = new SolidColorBrush(Color.Parse("#64748B"));
    private static readonly IBrush ScaleText = new SolidColorBrush(Color.Parse("#94A3B8"));
    private static readonly IBrush BrightText = new SolidColorBrush(Color.Parse("#E2E8F0"));
    private static readonly IBrush CyanText = new SolidColorBrush(Color.Parse("#22D3EE"));

    // Broadcast Phase Meter Gradient (-1.0 Red -> -0.5 Orange -> 0.0 Olive-Yellow -> +0.5 Lime -> +1.0 Vivid Green)
    private static readonly LinearGradientBrush PhaseGradientBrush = new()
    {
        StartPoint = new RelativePoint(0, 0.5, RelativeUnit.Relative),
        EndPoint = new RelativePoint(1, 0.5, RelativeUnit.Relative),
        GradientStops =
        {
            new GradientStop(Color.Parse("#B01616"), 0.00),
            new GradientStop(Color.Parse("#BA3B0E"), 0.16),
            new GradientStop(Color.Parse("#A86B0A"), 0.34),
            new GradientStop(Color.Parse("#A4A208"), 0.50),
            new GradientStop(Color.Parse("#7AA80F"), 0.67),
            new GradientStop(Color.Parse("#36A314"), 0.84),
            new GradientStop(Color.Parse("#0E9E12"), 1.00),
        },
    };

    private static readonly IBrush PhaseDimMask = new SolidColorBrush(Color.Parse("#3805070B"));
    private static readonly IBrush PhaseActiveTint = new SolidColorBrush(Color.Parse("#22FFFFFF"));
    private static readonly Pen PhaseActiveEdge = new(new SolidColorBrush(Color.Parse("#88F8FAFC")), 0.9);
    private static readonly Pen PhaseGridPen = new(new SolidColorBrush(Color.Parse("#48FFFFFF")), 0.85);
    private static readonly Pen PhaseZeroPen = new(new SolidColorBrush(Color.Parse("#ECFFFFFF")), 1.8);
    private static readonly Pen PhaseBarBorder = new(new SolidColorBrush(Color.Parse("#38FFFFFF")), 0.8);
    private static readonly Pen PhaseTickPen = new(new SolidColorBrush(Color.Parse("#7E8DA6")), 0.9);
    private static readonly Pen PhaseMinorTickPen = new(new SolidColorBrush(Color.Parse("#475569")), 0.75);
    private static readonly Pen PhaseNeedleGlow = new(new SolidColorBrush(Color.Parse("#55FFFFFF")), 4.0);
    private static readonly Pen PhaseNeedleCore = new(new SolidColorBrush(Color.Parse("#FFFFFF")), 1.8);
    private static readonly Pen RedTickPen = new(RedSeg, 1.0);
    private static readonly int[] DbMarks = { -60, -48, -36, -24, -12, -6, 0 };

    // Cached static FormattedText instances (eliminates ~35 text-shaping allocations/frame @ 60 FPS!)
    private static FormattedText? _ftClipSafe, _ftClipReset;
    private static FormattedText? _ftStereoTitle, _ftPhaseTitle, _ftL, _ftR;
    private static FormattedText[]? _ftLufsCaptions;
    private static FormattedText[]? _ftDbMarks;
    private static FormattedText[]? _ftPhaseTenths; // index 0..19 corresponds to tenth = -9..+10

    private static void EnsureStaticLabels()
    {
        if (_ftClipSafe is not null) return;
        _ftClipSafe = new FormattedText("MASTER • SAFE", CultureInfo.InvariantCulture, FlowDirection.LeftToRight, MonoSmall, 8.6, ScaleText);
        _ftClipReset = new FormattedText("CLIP (RESET)", CultureInfo.InvariantCulture, FlowDirection.LeftToRight, MonoSmall, 8.6, Brushes.White);
        _ftStereoTitle = new FormattedText("Stereo Level (L / R)", CultureInfo.InvariantCulture, FlowDirection.LeftToRight, UiHeader, 9.2, BrightText);
        _ftPhaseTitle = new FormattedText("Phase Meter", CultureInfo.InvariantCulture, FlowDirection.LeftToRight, UiHeader, 9.5, BrightText);
        _ftL = new FormattedText("L", CultureInfo.InvariantCulture, FlowDirection.LeftToRight, MonoBold, 8.8, BrightText);
        _ftR = new FormattedText("R", CultureInfo.InvariantCulture, FlowDirection.LeftToRight, MonoBold, 8.8, BrightText);
        _ftLufsCaptions = new[]
        {
            new FormattedText("ST LUFS", CultureInfo.InvariantCulture, FlowDirection.LeftToRight, MonoSmall, 7.6, DimText),
            new FormattedText("MOM LUFS", CultureInfo.InvariantCulture, FlowDirection.LeftToRight, MonoSmall, 7.6, DimText),
            new FormattedText("INT LUFS", CultureInfo.InvariantCulture, FlowDirection.LeftToRight, MonoSmall, 7.6, DimText),
            new FormattedText("RMS dBFS", CultureInfo.InvariantCulture, FlowDirection.LeftToRight, MonoSmall, 7.6, DimText),
        };
        _ftDbMarks = new FormattedText[DbMarks.Length];
        for (int i = 0; i < DbMarks.Length; i++)
        {
            int db = DbMarks[i];
            _ftDbMarks[i] = new FormattedText($"{db}", CultureInfo.InvariantCulture, FlowDirection.LeftToRight, MonoSmall, 7.8, db >= -3 ? RedSeg : ScaleText);
        }
        _ftPhaseTenths = new FormattedText[20];
        for (int idx = 0; idx < 20; idx++)
        {
            int tenth = idx - 9; // -9 .. +10
            string lbl = tenth == 0 ? "0.0" : (tenth == 10 ? "1.0" : $"{tenth * 0.1:0.0}");
            _ftPhaseTenths[idx] = new FormattedText(lbl, CultureInfo.InvariantCulture, FlowDirection.LeftToRight, MonoSmall, 7.6, tenth == 0 ? BrightText : ScaleText);
        }
    }

    static MasterMeterBridgeControl()
    {
        AnalysisFrameProperty.Changed.AddClassHandler<MasterMeterBridgeControl>((c, e) => c.OnFrame(e.NewValue as AudioAnalysisFrame));
        AffectsRender<MasterMeterBridgeControl>(LoudnessModeProperty);
    }

    public AudioAnalysisFrame? AnalysisFrame
    {
        get => GetValue(AnalysisFrameProperty);
        set => SetValue(AnalysisFrameProperty, value);
    }

    public int LoudnessMode
    {
        get => GetValue(LoudnessModeProperty);
        set => SetValue(LoudnessModeProperty, value);
    }

    private void OnFrame(AudioAnalysisFrame? f)
    {
        if (!IsEffectivelyVisible) return;
        if (f is not null && f.IsActive)
        {
            float ph = Math.Clamp(f.PhaseCorrelation, -1f, 1f);
            if (!_phaseInit)
            {
                _phaseMinEnv = Math.Max(-1f, ph - 0.08f);
                _phaseMaxEnv = Math.Min(1f, ph + 0.08f);
                _phaseInit = true;
            }
            else
            {
                // Expand instantly on stereo excursions, gently contract (~350ms @ 60fps) for smooth Audition-style spread window
                _phaseMinEnv = ph < _phaseMinEnv ? ph : _phaseMinEnv + (ph - _phaseMinEnv) * 0.065f;
                _phaseMaxEnv = ph > _phaseMaxEnv ? ph : _phaseMaxEnv + (ph - _phaseMaxEnv) * 0.065f;
            }
        }
        else if (f is not null && !f.IsActive)
        {
            _phaseMinEnv += (0f - _phaseMinEnv) * 0.08f;
            _phaseMaxEnv += (0f - _phaseMaxEnv) * 0.08f;
        }

        InvalidateVisual();
    }

    protected override void OnPointerPressed(PointerPressedEventArgs e)
    {
        base.OnPointerPressed(e);
        if (_clipRect.Contains(e.GetPosition(this)))
        {
            ClipResetRequested?.Invoke();
            e.Handled = true;
        }
    }

    public override void Render(DrawingContext ctx)
    {
        double w = Bounds.Width;
        double h = Bounds.Height;
        if (w < 320 || h < 44) return;
        EnsureStaticLabels();

        var f = AnalysisFrame ?? AudioAnalysisFrame.Empty;

        // ==================== 1. LEFT CLUSTER: MASTER OUT + CLIP + LUFS LCD ====================
        double leftW = Math.Clamp(w * 0.135, 138, 162);
        double clipH = 19;
        _clipRect = new Rect(2, 1, leftW - 4, clipH);
        IBrush clipBg = f.IsClipped ? RedSeg : OffSegBrush;
        ctx.DrawRectangle(clipBg, WellBorder, _clipRect, 4, 4);

        var clipFt = f.IsClipped ? _ftClipReset! : _ftClipSafe!;
        ctx.DrawText(clipFt, new Point(_clipRect.X + (_clipRect.Width - clipFt.Width) * 0.5, _clipRect.Y + (_clipRect.Height - clipFt.Height) * 0.5));

        double lufsTop = _clipRect.Bottom + 4;
        var lufsRect = new Rect(2, lufsTop, leftW - 4, Math.Max(24, h - lufsTop - 1));
        ctx.DrawRectangle(WellBg, WellBorder, lufsRect, 5, 5);

        float activeLufs = LoudnessMode switch
        {
            1 => f.MomentaryLufs,
            2 => f.IntegratedLufs,
            3 => f.RmsFastDb,
            _ => f.ShortTermLufs,
        };
        int capIdx = LoudnessMode is >= 1 and <= 3 ? LoudnessMode : 0;
        string lufsStr = activeLufs <= -69f ? "--.--" : $"{activeLufs:F2}";
        var lufsVal = new FormattedText(lufsStr, CultureInfo.InvariantCulture, FlowDirection.LeftToRight, MonoBold, 14.5, CyanText);
        var lufsLbl = _ftLufsCaptions![capIdx];
        ctx.DrawText(lufsVal, new Point(lufsRect.X + (lufsRect.Width - lufsVal.Width) * 0.5, lufsRect.Y + 3));
        ctx.DrawText(lufsLbl, new Point(lufsRect.X + (lufsRect.Width - lufsLbl.Width) * 0.5, lufsRect.Bottom - 12));

        // ==================== 2. CENTER DUAL STAGE: 50% L/R + 50% PHASE METER ====================
        double centerX = leftW + 8;
        double centerW = Math.Max(160, w - centerX - 2);
        const double midGap = 10;
        double halfW = (centerW - midGap) * 0.5;

        var lrRect = new Rect(centerX, 1, halfW, h - 2);
        var phRect = new Rect(centerX + halfW + midGap, 1, halfW, h - 2);

        RenderHorizontalLrMeter(ctx, lrRect, f);
        RenderBroadcastPhaseMeter(ctx, phRect, f);
    }

    private static void RenderHorizontalLrMeter(DrawingContext ctx, Rect well, AudioAnalysisFrame f)
    {
        ctx.DrawRectangle(WellBg, WellBorder, well, 5, 5);

        // Header row: STEREO OUT (L / R) + live Peak L/R readout
        ctx.DrawText(_ftStereoTitle!, new Point(well.X + 8, well.Y + 2.5));

        string peakTxt = (f.PeakDbL <= -65f && f.PeakDbR <= -65f)
            ? "-∞ dBFS"
            : $"L {f.PeakDbL:F1}  R {f.PeakDbR:F1} dB";
        var peakFt = new FormattedText(peakTxt, CultureInfo.InvariantCulture, FlowDirection.LeftToRight, MonoSmall, 8.2, ScaleText);
        ctx.DrawText(peakFt, new Point(well.Right - peakFt.Width - 8, well.Y + 3.5));

        // Two horizontal segmented LED lanes
        double labelColW = 16;
        double barX = well.X + 8 + labelColW;
        double barW = Math.Max(40, well.Width - labelColW - 18);
        double barsTop = well.Y + 17;
        double scaleH = 14;
        double availH = Math.Max(18, well.Height - 19 - scaleH);
        double laneGap = 3.0;
        double laneH = Math.Max(7.0, (availH - laneGap) * 0.5);

        var rectL = new Rect(barX, barsTop, barW, laneH);
        var rectR = new Rect(barX, barsTop + laneH + laneGap, barW, laneH);

        var lFt = _ftL!;
        var rFt = _ftR!;
        ctx.DrawText(lFt, new Point(well.X + 9, rectL.Y + (laneH - lFt.Height) * 0.5));
        ctx.DrawText(rFt, new Point(well.X + 9, rectR.Y + (laneH - rFt.Height) * 0.5));

        DrawHorizontalLedRow(ctx, rectL, f.PeakDbL, f.RmsDbL, f.PeakHoldDbL);
        DrawHorizontalLedRow(ctx, rectR, f.PeakDbR, f.RmsDbR, f.PeakHoldDbR);

        // Horizontal dB scale marks (-60 .. 0 dB)
        double tickY = rectR.Bottom + 1.5;
        for (int i = 0; i < DbMarks.Length; i++)
        {
            int db = DbMarks[i];
            double x = DbToX(db, barX, barW);
            ctx.DrawLine(db >= -3 ? RedTickPen : PhaseTickPen, new Point(x, tickY), new Point(x, tickY + 3.5));
            var ft = _ftDbMarks![i];
            double lx = Math.Clamp(x - ft.Width * 0.5, barX, barX + barW - ft.Width);
            ctx.DrawText(ft, new Point(lx, tickY + 3.5));
        }
    }

    private static void DrawHorizontalLedRow(DrawingContext ctx, Rect r, float peakDb, float rmsDb, float holdDb)
    {
        int segs = Math.Clamp((int)(r.Width / 7.0), 32, 64);
        const double gap = 1.5;
        double segW = Math.Max(2.0, (r.Width - gap * (segs - 1)) / segs);
        double peakNorm = DbToNorm(peakDb);
        double rmsNorm = DbToNorm(rmsDb);

        for (int i = 0; i < segs; i++)
        {
            double frac = (i + 1) / (double)segs; // left=-60dB .. right=0dB
            double x = r.X + i * (segW + gap);
            var segRect = new Rect(x, r.Y, segW, r.Height);

            bool lit = frac <= peakNorm;
            IBrush brush = OffSegBrush;
            if (lit)
            {
                brush = frac >= 0.92 ? RedSeg : (frac >= 0.78 ? AmberSeg : GreenSeg);
            }
            ctx.DrawRectangle(brush, null, segRect, 1, 1);

            if (frac <= rmsNorm)
            {
                ctx.DrawRectangle(CyanRms, null, new Rect(x, r.Y + r.Height * 0.28, segW, r.Height * 0.44));
            }
        }

        // Crisp vertical Peak-Hold marker
        if (holdDb > -60f)
        {
            double hx = DbToX(holdDb, r.X, r.Width);
            ctx.DrawRectangle(PeakHoldBrush, null, new Rect(hx - 1.0, r.Y, 2.0, r.Height));
        }
    }

    private void RenderBroadcastPhaseMeter(DrawingContext ctx, Rect well, AudioAnalysisFrame f)
    {
        ctx.DrawRectangle(WellBg, WellBorder, well, 5, 5);

        // Header matching reference image: "Phase Meter" (left) + live numeric correlation (right)
        ctx.DrawText(_ftPhaseTitle!, new Point(well.X + 10, well.Y + 2.0));

        float ph = Math.Clamp(f.PhaseCorrelation, -1f, 1f);
        IBrush phColor = ph >= 0.25f ? GreenSeg : (ph >= 0f ? AmberSeg : RedSeg);
        string phReadout = f.IsActive ? $"{ph:+0.00;-0.00}" : " 0.00";
        var phValFt = new FormattedText(phReadout, CultureInfo.InvariantCulture, FlowDirection.LeftToRight, MonoBold, 8.8, phColor);
        ctx.DrawText(phValFt, new Point(well.Right - phValFt.Width - 10, well.Y + 3.0));

        // Full-range Red -> Yellow -> Green gradient bar (-1.0 .. +1.0)
        double padX = 10;
        double barTop = well.Y + 17;
        double scaleH = 16;
        double barH = Math.Max(18, well.Height - 19 - scaleH);
        var barRect = new Rect(well.X + padX, barTop, Math.Max(60, well.Width - padX * 2), barH);

        ctx.DrawRectangle(PhaseGradientBrush, null, barRect);

        // Dynamic phase spread highlight window (like Audition's bright centered window around active phase range)
        double minVal = f.IsActive ? Math.Clamp(Math.Min(_phaseMinEnv, ph - 0.03f), -1.0, 1.0) : -0.2;
        double maxVal = f.IsActive ? Math.Clamp(Math.Max(_phaseMaxEnv, ph + 0.03f), -1.0, 1.0) : 0.2;
        double winLeftX = PhaseToX(minVal, barRect.X, barRect.Width);
        double winRightX = PhaseToX(maxVal, barRect.X, barRect.Width);

        if (winLeftX > barRect.Left)
            ctx.DrawRectangle(PhaseDimMask, null, new Rect(barRect.Left, barRect.Top, winLeftX - barRect.Left, barRect.Height));
        if (winRightX < barRect.Right)
            ctx.DrawRectangle(PhaseDimMask, null, new Rect(winRightX, barRect.Top, barRect.Right - winRightX, barRect.Height));

        var activeRect = new Rect(winLeftX, barRect.Top, Math.Max(2, winRightX - winLeftX), barRect.Height);
        ctx.DrawRectangle(PhaseActiveTint, PhaseActiveEdge, activeRect);

        // Vertical 0.1 grid divisions inside the bar (-0.9 .. +0.9), with bright thick 0.0 center line
        for (int step = -9; step <= 9; step++)
        {
            double val = step * 0.1;
            double gx = PhaseToX(val, barRect.X, barRect.Width);
            ctx.DrawLine(step == 0 ? PhaseZeroPen : PhaseGridPen, new Point(gx, barRect.Top), new Point(gx, barRect.Bottom));
        }

        // Crisp outer bar border
        ctx.DrawRectangle(null, PhaseBarBorder, barRect);

        // Live Phase Needle when active
        if (f.IsActive)
        {
            double nx = PhaseToX(ph, barRect.X, barRect.Width);
            ctx.DrawLine(PhaseNeedleGlow, new Point(nx, barRect.Top), new Point(nx, barRect.Bottom));
            ctx.DrawLine(PhaseNeedleCore, new Point(nx, barRect.Top), new Point(nx, barRect.Bottom));
        }

        // Precision tick ruler & numeric labels (-0.9 .. 0.0 .. 1.0) matching reference image
        double tickTop = barRect.Bottom;
        bool denseLabels = barRect.Width >= 340;
        for (int halfStep = -20; halfStep <= 20; halfStep++)
        {
            double val = halfStep * 0.05;
            double tx = PhaseToX(val, barRect.X, barRect.Width);
            bool isMajor = (halfStep % 2) == 0;
            double tickLen = isMajor ? 4.2 : 2.2;
            ctx.DrawLine(isMajor ? PhaseTickPen : PhaseMinorTickPen, new Point(tx, tickTop), new Point(tx, tickTop + tickLen));

            if (isMajor && halfStep > -20) // -0.9 .. 1.0 (matches reference image!)
            {
                int tenth = halfStep / 2;
                if (!denseLabels && (tenth % 2 != 0) && tenth != 10)
                    continue;

                var ft = _ftPhaseTenths![tenth + 9];
                double lx = Math.Clamp(tx - ft.Width * 0.5, barRect.Left, barRect.Right - ft.Width);
                ctx.DrawText(ft, new Point(lx, tickTop + 4.5));
            }
        }
    }

    private static double DbToNorm(float db) => Math.Clamp((db + 60.0) / 60.0, 0.0, 1.0);
    private static double DbToX(double db, double left, double width) => left + Math.Clamp((db + 60.0) / 60.0, 0.0, 1.0) * width;
    private static double PhaseToX(double phase, double left, double width) => left + ((Math.Clamp(phase, -1.0, 1.0) + 1.0) * 0.5) * width;
}

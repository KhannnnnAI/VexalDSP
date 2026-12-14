using System;
using System.Globalization;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Media;
using VexalDSP.Studio.Models;

namespace VexalDSP.Studio.Controls;

/// <summary>
/// MiniMeters-style Broadcast ITU-R BS.1770-4 Loudness &amp; Stereo Peak/RMS Meter.
/// - 2-decimal LUFS readout ("-5.45LU") matching MiniMeters precision
/// - Supports Momentary (400 ms, MiniMeters default), Short-Term (3.0 s), and Dual-Gated Integrated LUFS
/// - Smooth MiniMeters cool ice-blue/white stereo peak bars with subtle dB ticks, RMS core, and 4x True Peak (dBTP)
/// </summary>
public sealed class CompactLufsBarControl : Control
{
    public static readonly StyledProperty<AudioAnalysisFrame?> AnalysisFrameProperty =
        AvaloniaProperty.Register<CompactLufsBarControl, AudioAnalysisFrame?>(nameof(AnalysisFrame));

    public static readonly StyledProperty<bool> IsFrozenProperty =
        AvaloniaProperty.Register<CompactLufsBarControl, bool>(nameof(IsFrozen), false);

    public static readonly StyledProperty<int> LoudnessModeProperty =
        AvaloniaProperty.Register<CompactLufsBarControl, int>(nameof(LoudnessMode), 1); // 0=Short-Term, 1=Momentary (MiniMeters default), 2=Integrated

    public static readonly StyledProperty<bool> IsDockModeProperty =
        AvaloniaProperty.Register<CompactLufsBarControl, bool>(nameof(IsDockMode), false);

    private AudioAnalysisFrame _last = AudioAnalysisFrame.Empty;

    private static readonly Typeface MonoBold = new("Cascadia Mono, Consolas, monospace", FontStyle.Normal, FontWeight.Bold);
    private static readonly Typeface MonoSmall = new("Cascadia Mono, Consolas, monospace", FontStyle.Normal, FontWeight.SemiBold);

    private static readonly IBrush TrackBrush = new SolidColorBrush(Color.Parse("#0E131E"));
    private static readonly Pen TickPen = new(new SolidColorBrush(Color.Parse("#26FFFFFF")), 0.8);
    private static readonly Pen ZeroDbPen = new(new SolidColorBrush(Color.Parse("#55F43F5E")), 1.0);
    private static readonly IBrush RmsCoreBrush = new SolidColorBrush(Color.Parse("#48E0F2FE"));
    private static readonly IBrush HotBarBrush = new SolidColorBrush(Color.Parse("#FB3768"));
    private static readonly IBrush HoldLineBrush = new SolidColorBrush(Color.Parse("#F8FAFC"));
    private static readonly IBrush BadgeBg = new SolidColorBrush(Color.Parse("#DCE6F5"));
    private static readonly IBrush BadgeFg = new SolidColorBrush(Color.Parse("#05070C"));
    private static readonly IBrush SubBadgeBg = new SolidColorBrush(Color.Parse("#141B29"));
    private static readonly IBrush SubBadgeFg = new SolidColorBrush(Color.Parse("#94A3B8"));
    private static readonly IBrush DimTickFg = new SolidColorBrush(Color.Parse("#5A6882"));
    private static readonly IBrush WarnFg = new SolidColorBrush(Color.Parse("#FB7185"));

    private static readonly LinearGradientBrush MiniMetersBarBrush = new()
    {
        StartPoint = new RelativePoint(0, 1, RelativeUnit.Relative),
        EndPoint = new RelativePoint(0, 0, RelativeUnit.Relative),
        GradientStops =
        {
            new GradientStop(Color.Parse("#5D7FA8"), 0.00),
            new GradientStop(Color.Parse("#8BB3E0"), 0.52),
            new GradientStop(Color.Parse("#C4DCF7"), 0.86),
            new GradientStop(Color.Parse("#EEF6FF"), 1.00),
        },
    };

    static CompactLufsBarControl()
    {
        AnalysisFrameProperty.Changed.AddClassHandler<CompactLufsBarControl>((c, e) => c.OnFrame(e.NewValue as AudioAnalysisFrame));
        AffectsRender<CompactLufsBarControl>(LoudnessModeProperty, IsDockModeProperty);
    }

    public AudioAnalysisFrame? AnalysisFrame { get => GetValue(AnalysisFrameProperty); set => SetValue(AnalysisFrameProperty, value); }
    public bool IsFrozen { get => GetValue(IsFrozenProperty); set => SetValue(IsFrozenProperty, value); }
    public int LoudnessMode { get => GetValue(LoudnessModeProperty); set => SetValue(LoudnessModeProperty, value); }
    public bool IsDockMode { get => GetValue(IsDockModeProperty); set => SetValue(IsDockModeProperty, value); }

    private void OnFrame(AudioAnalysisFrame? f)
    {
        if (IsFrozen || f is null) return;
        _last = f;
        if (!IsEffectivelyVisible) return;
        InvalidateVisual();
    }

    public override void Render(DrawingContext ctx)
    {
        double w = Bounds.Width;
        double h = Bounds.Height;
        if (w < 44 || h < 24) return;

        ctx.DrawRectangle(Brushes.Black, null, new Rect(0, 0, w, h));

        double padY = IsDockMode ? 2 : 6;
        double barH = Math.Max(14, h - padY * 2);
        double barW = IsDockMode
            ? Math.Clamp(w * 0.11, 5.5, 10.0)
            : Math.Clamp((w - 78) * 0.34, 7, 15);
        double gap = IsDockMode ? 2.5 : 3.0;
        double xL = IsDockMode ? 4 : 7;
        double xR = xL + barW + gap;
        double barsRight = xR + barW;

        // Subtle MiniMeters dB reference lines across the meter area (0, -6, -12, -24, -48 dB)
        if (!IsDockMode)
            DrawReferenceGrid(ctx, xL, barsRight, padY, barH, w);

        DrawBar(ctx, new Rect(xL, padY, barW, barH), _last.PeakDbL, _last.RmsDbL, _last.PeakHoldDbL);
        DrawBar(ctx, new Rect(xR, padY, barW, barH), _last.PeakDbR, _last.RmsDbR, _last.PeakHoldDbR);

        float lufsVal = LoudnessMode switch
        {
            1 => _last.MomentaryLufs,
            2 => _last.IntegratedLufs,
            3 => _last.RmsFastDb,
            _ => _last.ShortTermLufs,
        };
        string unit = LoudnessMode == 3 ? "dB" : "LU";
        string lufsTxt = lufsVal <= -69f ? $"-inf{unit}" : $"{lufsVal:F2}{unit}";

        // Draw subtle horizontal loudness marker line across both L/R bars (crest-factor visual)
        if (!IsDockMode && lufsVal > -60f)
        {
            double ly = padY + (1.0 - DbToNorm(lufsVal)) * barH;
            ctx.DrawRectangle(BadgeBg, null, new Rect(xL - 1, ly - 0.8, (barsRight - xL) + 2, 1.6));
        }

        // Signature MiniMeters crisp white/ice pill badge pinned near top-right
        double badgeFontSize = IsDockMode ? Math.Clamp(h * 0.145, 9.2, 11.2) : 10.6;
        var ft = new FormattedText(lufsTxt, CultureInfo.InvariantCulture, FlowDirection.LeftToRight, MonoBold, badgeFontSize, BadgeFg);
        double bx = barsRight + (IsDockMode ? 4 : 6);
        double maxBadgeW = Math.Max(34, w - bx - 3);
        double badgeW = Math.Min(maxBadgeW, ft.Width + (IsDockMode ? 6 : 8));
        double badgeH = ft.Height + (IsDockMode ? 3 : 4);
        double by = IsDockMode ? Math.Max(3, padY + 4) : padY + 1;
        var badgeRect = new Rect(bx, by, badgeW, badgeH);
        ctx.DrawRectangle(BadgeBg, null, badgeRect, IsDockMode ? 1.5 : 2, IsDockMode ? 1.5 : 2);
        using (ctx.PushClip(badgeRect))
            ctx.DrawText(ft, new Point(badgeRect.X + (IsDockMode ? 3 : 4), badgeRect.Y + (IsDockMode ? 1.5 : 2)));

        // Secondary True Peak (dBTP) & Active Window Tag cleanly beneath (hidden in pure MiniMeters Dock mode unless very tall)
        if ((!IsDockMode && h >= 70 && w - bx >= 44) || (IsDockMode && h >= 135 && w - bx >= 48))
        {
            string tpTxt = _last.TruePeakDbtp <= -68f ? "TP --" : $"TP {_last.TruePeakDbtp:+0.0;-0.0}";
            IBrush tpCol = _last.TruePeakDbtp > -0.1f ? WarnFg : SubBadgeFg;
            var tpFt = new FormattedText(tpTxt, CultureInfo.InvariantCulture, FlowDirection.LeftToRight, MonoSmall, 8.8, tpCol);
            var tpRect = new Rect(bx, badgeRect.Bottom + 4, Math.Min(maxBadgeW, tpFt.Width + 7), tpFt.Height + 3);
            ctx.DrawRectangle(SubBadgeBg, null, tpRect, 2, 2);
            ctx.DrawText(tpFt, new Point(tpRect.X + 3.5, tpRect.Y + 1.5));

            string modeLbl = LoudnessMode switch { 1 => "MOM 400ms", 2 => "INT GATE", 3 => "RMS 300ms", _ => "ST 3.0s" };
            var mFt = new FormattedText(modeLbl, CultureInfo.InvariantCulture, FlowDirection.LeftToRight, MonoSmall, 7.8, SubBadgeFg);
            ctx.DrawText(mFt, new Point(bx, tpRect.Bottom + 3));

            // Compact secondary S/M comparison readout if vertical room allows
            if (h >= 120)
            {
                string altLbl = LoudnessMode == 1
                    ? (_last.ShortTermLufs <= -69f ? "S --.-" : $"S {_last.ShortTermLufs:F1}")
                    : (_last.MomentaryLufs <= -69f ? "M --.-" : $"M {_last.MomentaryLufs:F1}");
                var altFt = new FormattedText(altLbl, CultureInfo.InvariantCulture, FlowDirection.LeftToRight, MonoSmall, 7.8, DimTickFg);
                ctx.DrawText(altFt, new Point(bx, tpRect.Bottom + 15));
            }
        }
    }

    private static void DrawReferenceGrid(DrawingContext ctx, double xStart, double xEnd, double top, double barH, double totalW)
    {
        int[] marks = { 0, -6, -12, -24, -48 };
        foreach (int db in marks)
        {
            double y = top + (1.0 - DbToNorm(db)) * barH;
            ctx.DrawLine(db == 0 ? ZeroDbPen : TickPen, new Point(xStart - 2, y), new Point(xEnd + 2, y));
            if (totalW >= 125 && barH >= 110 && db != 0)
            {
                var lbl = new FormattedText($"{db}", CultureInfo.InvariantCulture, FlowDirection.LeftToRight, MonoSmall, 7.2, DimTickFg);
                ctx.DrawText(lbl, new Point(totalW - lbl.Width - 4, y - lbl.Height * 0.5));
            }
        }
    }

    private static void DrawBar(DrawingContext ctx, Rect r, float peakDb, float rmsDb, float holdDb)
    {
        ctx.DrawRectangle(TrackBrush, null, r, 1, 1);
        double normP = DbToNorm(peakDb);
        double normR = DbToNorm(rmsDb);

        double fh = normP * r.Height;
        if (fh > 0.5)
        {
            IBrush b = peakDb >= -0.2f ? HotBarBrush : MiniMetersBarBrush;
            ctx.DrawRectangle(b, null, new Rect(r.X, r.Bottom - fh, r.Width, fh), 1, 1);
        }

        double rh = normR * r.Height;
        if (rh > 0.5)
            ctx.DrawRectangle(RmsCoreBrush, null, new Rect(r.X + r.Width * 0.28, r.Bottom - rh, r.Width * 0.44, rh));

        if (holdDb > -60f)
        {
            double hy = r.Bottom - DbToNorm(holdDb) * r.Height;
            ctx.DrawRectangle(HoldLineBrush, null, new Rect(r.X, hy - 0.8, r.Width, 1.6));
        }
    }

    // MiniMeters meter scale: -60 .. +0 dBFS with slight headroom mapping
    private static double DbToNorm(float db) => Math.Clamp((db + 60.0) / 60.0, 0.0, 1.0);
}

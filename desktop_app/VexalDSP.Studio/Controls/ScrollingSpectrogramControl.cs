using System;
using System.Globalization;
using System.Runtime.InteropServices;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Media;
using Avalonia.Media.Imaging;
using Avalonia.Platform;
using VexalDSP.Studio.Models;
using VexalDSP.Studio.Services;

namespace VexalDSP.Studio.Controls;

/// <summary>
/// Pro MiniMeters / Adobe Audition 60 FPS High-Res Scrolling Spectrogram (Full 0 / 20 Hz .. 24 kHz):
/// - Selectable Frequency Scale: LINEAR (0-24 kHz for 16k/20k/22k/24k cutoff inspection) OR LOG (20 Hz-24 kHz)
/// - Fixed 24 kHz ceiling so 44.1 kHz (22.05 kHz Nyquist) vs 48 kHz (24 kHz VexalDSP) A/B/C comparisons stay locked!
/// - High-res 360x256 pixel texture driven by 256-band Linear &amp; 256-band Log spectra
/// - 2 Colormaps: 0=Inferno, 1=Viridis
/// - Live Mouse Hover Crosshair reading exact "Hz | Note + Cents" up to 24,000 Hz!
/// </summary>
public sealed class ScrollingSpectrogramControl : Control
{
    public static readonly StyledProperty<AudioAnalysisFrame?> AnalysisFrameProperty =
        AvaloniaProperty.Register<ScrollingSpectrogramControl, AudioAnalysisFrame?>(nameof(AnalysisFrame));

    public static readonly StyledProperty<bool> IsFrozenProperty =
        AvaloniaProperty.Register<ScrollingSpectrogramControl, bool>(nameof(IsFrozen), false);

    public static readonly StyledProperty<bool> ShowFrequencyGridProperty =
        AvaloniaProperty.Register<ScrollingSpectrogramControl, bool>(nameof(ShowFrequencyGrid), true);

    public static readonly StyledProperty<bool> UseLogScaleProperty =
        AvaloniaProperty.Register<ScrollingSpectrogramControl, bool>(nameof(UseLogScale), false);

    public static readonly StyledProperty<int> PaletteIndexProperty =
        AvaloniaProperty.Register<ScrollingSpectrogramControl, int>(nameof(PaletteIndex), 0); // 0=Inferno, 1=Viridis

    private const int TexW = 360;
    private const int TexH = 256;
    private const double MinLogHz = AudioDspAnalyzerCore.SpectrumMinHz; // 20 Hz
    private const double MaxFreqHz = AudioDspAnalyzerCore.SpectrumMaxHz; // 24000 Hz

    private readonly WriteableBitmap _bitmap;
    private readonly byte[] _intensity = new byte[TexW * TexH];
    private readonly int[] _pixels = new int[TexW * TexH];
    private int _writeCol; // Circular column write cursor (eliminates 512 Array.Copy + 368 KB Marshal.Copy/frame!)
    private Point? _hover;
    private double? _pinnedNormY;

    // Cached static grid arrays & FormattedText objects (eliminates per-frame text shaping/allocations at 60 FPS!)
    private static readonly double[] FreqsLogTall = { 50, 100, 250, 500, 1000, 2000, 4000, 10000, 16000, 20000, 24000 };
    private static readonly double[] FreqsLogShort = { 100, 500, 1000, 4000, 10000, 16000, 24000 };
    private static readonly double[] FreqsLinTall = { 4000, 8000, 12000, 16000, 20000, 22000, 24000 };
    private static readonly double[] FreqsLinShort = { 4000, 10000, 16000, 20000, 24000 };
    private static readonly System.Collections.Generic.Dictionary<double, FormattedText> CachedGridLabels = new();

    private static readonly int[][] Palettes =
    {
        BuildLut(new (float, byte, byte, byte)[] { (0.00f,0,0,0), (0.20f,40,11,84), (0.42f,132,32,107), (0.64f,212,72,66), (0.84f,249,155,14), (1.00f,252,255,164) }), // 0: Inferno
        BuildLut(new (float, byte, byte, byte)[] { (0.00f,0,0,0), (0.18f,58,15,105), (0.42f,33,102,141), (0.68f,33,165,133), (0.86f,144,215,67), (1.00f,253,231,37) }), // 1: Viridis
    };

    private static readonly Pen GridPen = new(new SolidColorBrush(Color.Parse("#44FFFFFF")), 0.8, DashStyle.Dash);
    private static readonly Pen CeilingPen = new(new SolidColorBrush(Color.Parse("#6638BDF8")), 0.9, DashStyle.Dash);
    private static readonly IBrush RulerBarBrush = new SolidColorBrush(Color.Parse("#C4D9F2"));
    private static readonly IBrush RulerPinnedBrush = new SolidColorBrush(Color.Parse("#E2EEFF"));
    private static readonly IBrush RulerShadowBrush = new SolidColorBrush(Color.Parse("#77000000"));
    private static readonly IBrush VerticalStripeBrush = new SolidColorBrush(Color.Parse("#2AA3B9D6"));
    private static readonly Typeface MonoTiny = new("Cascadia Mono, Consolas, monospace", FontStyle.Normal, FontWeight.SemiBold);
    private static readonly Typeface MonoReadout = new("Cascadia Mono, Consolas, monospace", FontStyle.Normal, FontWeight.Bold);
    private static readonly IBrush LabelBrush = new SolidColorBrush(Color.Parse("#DCE6F5"));
    private static readonly IBrush TopLabelBrush = new SolidColorBrush(Color.Parse("#7DD3FC"));
    private static readonly IBrush TipBg = new SolidColorBrush(Color.Parse("#CC121620"));
    private static readonly Pen TipBorder = new(new SolidColorBrush(Color.Parse("#28C4D9F2")), 0.8);
    private static readonly IBrush TipFg = new SolidColorBrush(Color.Parse("#F8FAFC"));

    static ScrollingSpectrogramControl()
    {
        AnalysisFrameProperty.Changed.AddClassHandler<ScrollingSpectrogramControl>((c, e) => c.OnFrame(e.NewValue as AudioAnalysisFrame));
        PaletteIndexProperty.Changed.AddClassHandler<ScrollingSpectrogramControl>((c, _) => c.RepaintPalette());
        AffectsRender<ScrollingSpectrogramControl>(ShowFrequencyGridProperty, UseLogScaleProperty, PaletteIndexProperty);
    }

    public ScrollingSpectrogramControl()
    {
        Cursor = new Cursor(StandardCursorType.Cross);
        _bitmap = new WriteableBitmap(
            new PixelSize(TexW, TexH),
            new Vector(96, 96),
            PixelFormat.Bgra8888,
            AlphaFormat.Opaque);
        RepaintPalette();
    }

    public AudioAnalysisFrame? AnalysisFrame { get => GetValue(AnalysisFrameProperty); set => SetValue(AnalysisFrameProperty, value); }
    public bool IsFrozen { get => GetValue(IsFrozenProperty); set => SetValue(IsFrozenProperty, value); }
    public bool ShowFrequencyGrid { get => GetValue(ShowFrequencyGridProperty); set => SetValue(ShowFrequencyGridProperty, value); }
    public bool UseLogScale { get => GetValue(UseLogScaleProperty); set => SetValue(UseLogScaleProperty, value); }
    public int PaletteIndex { get => GetValue(PaletteIndexProperty); set => SetValue(PaletteIndexProperty, value); }

    protected override void OnPointerPressed(PointerPressedEventArgs e)
    {
        base.OnPointerPressed(e);
        if (e.GetCurrentPoint(this).Properties.IsLeftButtonPressed && !e.KeyModifiers.HasFlag(KeyModifiers.Alt))
        {
            double h = Math.Max(1.0, Bounds.Height);
            if (_pinnedNormY.HasValue)
            {
                _pinnedNormY = null;
            }
            else
            {
                double y = Math.Clamp(e.GetPosition(this).Y, 0.0, h);
                _pinnedNormY = Math.Clamp(y / h, 0.0, 1.0);
            }
            InvalidateVisual();
            e.Handled = true;
        }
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

    private unsafe void OnFrame(AudioAnalysisFrame? f)
    {
        if (IsFrozen || f is null || !f.IsActive || !IsEffectivelyVisible) return;

        float[] src = UseLogScale
            ? f.LogSpectrum256
            : (f.SpectrogramLinear256.Length > 0 ? f.SpectrogramLinear256 : f.LinearSpectrum256);
        if (src.Length == 0) return;

        int[] lut = Palettes[Math.Clamp(PaletteIndex, 0, Palettes.Length - 1)];
        int col = _writeCol;

        using (var fb = _bitmap.Lock())
        {
            byte* basePtr = (byte*)fb.Address;
            int stride = fb.RowBytes;
            int colByteOff = col * sizeof(int);

            for (int y = 0; y < TexH; y++)
            {
                double normFreq = 1.0 - (y / (double)(TexH - 1));
                double fIdx = normFreq * (src.Length - 1);
                int i0 = Math.Clamp((int)fIdx, 0, src.Length - 1);
                int i1 = Math.Min(src.Length - 1, i0 + 1);
                float frac = (float)(fIdx - i0);
                float mag = src[i0] * (1f - frac) + src[i1] * frac;

                // True-black noise floor contrast (no artificial 0.80 gamma lift that turned silence purple!)
                float contrast = MathF.Pow(Math.Clamp(mag, 0f, 1f), 1.08f);
                byte lvl = (byte)Math.Clamp((int)(contrast * 255f), 0, 255);
                int px = lut[lvl];
                int idx = y * TexW + col;
                _intensity[idx] = lvl;
                _pixels[idx] = px;
                *(int*)(basePtr + y * stride + colByteOff) = px;
            }
        }

        _writeCol = (col + 1) % TexW;
        InvalidateVisual();
    }

    private void RepaintPalette()
    {
        int[] lut = Palettes[Math.Clamp(PaletteIndex, 0, Palettes.Length - 1)];
        for (int i = 0; i < _intensity.Length; i++)
            _pixels[i] = lut[_intensity[i]];
        FlushBitmap();
        InvalidateVisual();
    }

    private void FlushBitmap()
    {
        using var fb = _bitmap.Lock();
        if (fb.RowBytes == TexW * 4)
        {
            Marshal.Copy(_pixels, 0, fb.Address, _pixels.Length);
        }
        else
        {
            for (int y = 0; y < TexH; y++)
                Marshal.Copy(_pixels, y * TexW, fb.Address + y * fb.RowBytes, TexW);
        }
    }

    private static FormattedText GetCachedGridLabel(double hz, bool isTop)
    {
        if (!CachedGridLabels.TryGetValue(hz, out var ft))
        {
            string lbl = hz >= 1000 ? $"{hz / 1000.0:0.#}k" : $"{hz:0}";
            ft = new FormattedText(lbl, CultureInfo.InvariantCulture, FlowDirection.LeftToRight, MonoTiny, 8.3, isTop ? TopLabelBrush : LabelBrush);
            CachedGridLabels[hz] = ft;
        }
        return ft;
    }

    public override void Render(DrawingContext ctx)
    {
        double w = Bounds.Width;
        double h = Bounds.Height;
        if (w < 10 || h < 10) return;

        // Draw ring-buffered circular spectrogram in 2 seamless slices (0 CPU pixel shifting!)
        int split = _writeCol;
        if (split <= 0 || split >= TexW)
        {
            ctx.DrawImage(_bitmap, new Rect(0, 0, TexW, TexH), new Rect(0, 0, w, h));
        }
        else
        {
            int rightCols = TexW - split; // Oldest columns [split .. TexW) -> draw on LEFT of control
            double leftDestW = w * (rightCols / (double)TexW);
            ctx.DrawImage(_bitmap, new Rect(split, 0, rightCols, TexH), new Rect(0, 0, leftDestW, h));
            ctx.DrawImage(_bitmap, new Rect(0, 0, split, TexH), new Rect(leftDestW, 0, w - leftDestW, h));
        }

        if (ShowFrequencyGrid)
        {
            bool tall = h >= 210;
            double[] freqs = UseLogScale
                ? (tall ? FreqsLogTall : FreqsLogShort)
                : (tall ? FreqsLinTall : FreqsLinShort);

            double lastLabelY = double.PositiveInfinity;
            foreach (double hz in freqs)
            {
                bool isTop = hz >= MaxFreqHz - 1.0;
                double y = isTop ? 1.0 : FreqToY(hz, h);
                ctx.DrawLine(isTop ? CeilingPen : GridPen, new Point(0, y), new Point(w, y));

                var ft = GetCachedGridLabel(hz, isTop);
                double drawY = isTop ? 2.0 : Math.Max(1.0, y - ft.Height);
                if (Math.Abs(drawY - lastLabelY) >= 10.0)
                {
                    ctx.DrawText(ft, new Point(4, drawY));
                    lastLabelY = drawY;
                }
            }
        }

        // MiniMeters-style crisp horizontal frequency ruler bar + translucent vertical cursor stripe + "16709.77hz | C10 - 3 Cents" pill
        bool hasHover = _hover.HasValue;
        bool hasPinned = _pinnedNormY.HasValue;
        if (hasHover || hasPinned)
        {
            double y = hasHover
                ? Math.Clamp(_hover!.Value.Y, 0.0, h)
                : Math.Clamp(_pinnedNormY!.Value * h, 0.0, h);
            double hz = YToFreq(y, h);

            // Subtle vertical translucent stripe tracking cursor X (matches MiniMeters spectrogram hover band)
            if (hasHover)
            {
                double stripeW = h < 130 ? 6.0 : 8.0;
                double sx = Math.Clamp(_hover!.Value.X - stripeW * 0.5, 0.0, Math.Max(0.0, w - stripeW));
                ctx.DrawRectangle(VerticalStripeBrush, null, new Rect(sx, 0, stripeW, h));
            }

            // Crisp solid ice-blue horizontal ruler bar across the spectrogram
            double barY = Math.Clamp(Math.Round(y) - 1.0, 0.0, Math.Max(0.0, h - 2.0));
            ctx.DrawRectangle(RulerShadowBrush, null, new Rect(0, Math.Min(h - 1.0, barY + 2.0), w, 1.0));
            ctx.DrawRectangle(hasPinned && !hasHover ? RulerPinnedBrush : RulerBarBrush, null, new Rect(0, barY, w, 2.0));

            // MiniMeters readout pill: "16709.77hz | C10 - 3 Cents"
            string txt = $"{hz:F2}hz | {AudioAnalysisFrame.FormatNoteAndCents(hz)}";
            double fontSize = h < 130 ? 10.6 : 11.8;
            var ft = new FormattedText(txt, CultureInfo.InvariantCulture, FlowDirection.LeftToRight, MonoReadout, fontSize, TipFg);
            double padX = 7.0;
            double padY = 3.0;
            double pillW = ft.Width + padX * 2.0;
            double pillH = ft.Height + padY * 2.0;

            // Place pill right beneath the horizontal ruler bar (or flip above if near bottom)
            double by = barY + 6.0;
            if (by + pillH > h - 2.0)
                by = Math.Max(2.0, barY - pillH - 4.0);

            // In wide Studio view, keep pill cleanly inside spectrogram near cursor; in narrow MiniBar, right-align so full text stays readable
            double bx;
            if (w >= pillW + 12.0)
            {
                double anchorX = hasHover ? _hover!.Value.X - pillW - 10.0 : 8.0;
                if (anchorX < 6.0 && hasHover)
                    anchorX = _hover!.Value.X + 10.0;
                bx = Math.Clamp(anchorX, 6.0, w - pillW - 6.0);
            }
            else
            {
                double minBx = Math.Min(2.0, -Bounds.X + 4.0);
                bx = Math.Max(minBx, w - pillW - 4.0);
            }

            var pillRect = new Rect(bx, by, pillW, pillH);
            ctx.DrawRectangle(TipBg, TipBorder, pillRect, 2.0, 2.0);
            ctx.DrawText(ft, new Point(bx + padX, by + padY));
        }
    }

    private double FreqToY(double hz, double h)
    {
        if (UseLogScale)
        {
            double t = Math.Log(Math.Max(MinLogHz, hz) / MinLogHz) / Math.Log(MaxFreqHz / MinLogHz);
            return (1.0 - Math.Clamp(t, 0.0, 1.0)) * h;
        }
        return (1.0 - Math.Clamp(hz / MaxFreqHz, 0.0, 1.0)) * h;
    }

    private double YToFreq(double y, double h)
    {
        double norm = 1.0 - Math.Clamp(y / Math.Max(1.0, h), 0.0, 1.0);
        if (UseLogScale)
            return MinLogHz * Math.Pow(MaxFreqHz / MinLogHz, norm);
        return norm * MaxFreqHz;
    }

    private static int[] BuildLut((float pos, byte r, byte g, byte b)[] stops)
    {
        var lut = new int[256];
        for (int i = 0; i < 256; i++)
        {
            float t = i / 255f;
            int s = 0;
            while (s < stops.Length - 2 && t > stops[s + 1].pos) s++;
            var a = stops[s];
            var b = stops[s + 1];
            float k = Math.Clamp((t - a.pos) / Math.Max(1e-5f, b.pos - a.pos), 0f, 1f);
            byte r = (byte)(a.r + (b.r - a.r) * k);
            byte g = (byte)(a.g + (b.g - a.g) * k);
            byte bl = (byte)(a.b + (b.b - a.b) * k);
            lut[i] = unchecked((int)(0xFF000000u | ((uint)r << 16) | ((uint)g << 8) | bl));
        }
        return lut;
    }
}

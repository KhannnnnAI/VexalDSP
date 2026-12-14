using System;
using System.Collections.Generic;
using System.Globalization;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Media;
using Avalonia.Media.Imaging;
using VexalDSP.Studio.Models;

namespace VexalDSP.Studio.Controls;

/// <summary>
/// DJ-Style Top Overview Waveform Deck (Synced across FILE &amp; LIVE SYSTEM AUDIO):
/// - FILE Mode: Full-track 7-band vivid stereo seekable overview with beat ticks, hover scrub, and glowing DJ cue playhead
/// - LIVE Mode: Long-horizon rolling stereo overview (~40s history @ ~30ms/col) synced to Wave ColorMode, L/R Split &amp; Freeze
/// </summary>
public sealed class WaveformSeekControl : Control
{
    public static readonly StyledProperty<IReadOnlyList<float>?> PeaksProperty =
        AvaloniaProperty.Register<WaveformSeekControl, IReadOnlyList<float>?>(nameof(Peaks));

    public static readonly StyledProperty<StereoWaveformData?> StereoWaveformProperty =
        AvaloniaProperty.Register<WaveformSeekControl, StereoWaveformData?>(nameof(StereoWaveform));

    public static readonly StyledProperty<double> ProgressProperty =
        AvaloniaProperty.Register<WaveformSeekControl, double>(nameof(Progress), 0.0);

    public static readonly StyledProperty<bool> IsLiveModeProperty =
        AvaloniaProperty.Register<WaveformSeekControl, bool>(nameof(IsLiveMode), false);

    public static readonly StyledProperty<AudioAnalysisFrame?> AnalysisFrameProperty =
        AvaloniaProperty.Register<WaveformSeekControl, AudioAnalysisFrame?>(nameof(AnalysisFrame));

    public static readonly StyledProperty<bool> IsFrozenProperty =
        AvaloniaProperty.Register<WaveformSeekControl, bool>(nameof(IsFrozen), false);

    public static readonly StyledProperty<int> ColorModeProperty =
        AvaloniaProperty.Register<WaveformSeekControl, int>(nameof(ColorMode), 0);

    public static readonly StyledProperty<bool> IsStereoSplitProperty =
        AvaloniaProperty.Register<WaveformSeekControl, bool>(nameof(IsStereoSplit), true);

    public event Action<double>? SeekRequested;

    private bool _isDragging;
    private double? _hoverX;
    private readonly TimelineWaveBitmapCache _cache = new();

    // Live rolling macro-slice overview (~20 ms per pixel column -> ~28s history across full width)
    private const int LiveRingCap = 3072;
    private const int MicrosPerMacro = 4;
    private readonly WaveMicroSlice[] _liveRing = new WaveMicroSlice[LiveRingCap];
    private int _liveHead;
    private int _liveCount;
    private float _accMinL = 1f, _accMaxL = -1f, _accMinR = 1f, _accMaxR = -1f;
    private float _accRmsL, _accRmsR, _accToneL, _accToneR;
    private int _accColor7L, _accColor7R;
    private int _accCount;

    private WriteableBitmap? _liveBmp;
    private int[] _livePx = Array.Empty<int>();
    private int _liveBw, _liveBh;
    private bool _liveNeedsFullRedraw = true;

    private static readonly Typeface MonoSmall = new("Cascadia Mono, Consolas, monospace", FontStyle.Normal, FontWeight.SemiBold);
    private static readonly IBrush PlayedBrush = new SolidColorBrush(Color.Parse("#10B981"));
    private static readonly IBrush UnplayedBrush = new SolidColorBrush(Color.Parse("#334155"));
    private static readonly Pen DividerPen = new(new SolidColorBrush(Color.Parse("#26354F")), 0.9);
    private static readonly Pen MinorGridPen = new(new SolidColorBrush(Color.Parse("#14FFFFFF")), 0.7);
    private static readonly Pen MajorGridPen = new(new SolidColorBrush(Color.Parse("#26FFFFFF")), 0.85);
    private static readonly Pen HoverPen = new(new SolidColorBrush(Color.Parse("#6638BDF8")), 1.0, DashStyle.Dash);
    private static readonly Pen PlayheadGlowPen = new(new SolidColorBrush(Color.Parse("#58EF4444")), 5.0);
    private static readonly Pen PlayheadCorePen = new(new SolidColorBrush(Color.Parse("#FFF1F2")), 1.7);
    private static readonly IBrush CueArrowBrush = new SolidColorBrush(Color.Parse("#F43F5E"));
    private static readonly IBrush BadgeBg = new SolidColorBrush(Color.Parse("#CC080C15"));
    private static readonly IBrush DimHintBrush = new SolidColorBrush(Color.Parse("#475569"));
    private static readonly IBrush HoverPillFg = new SolidColorBrush(Color.Parse("#7DD3FC"));

    static WaveformSeekControl()
    {
        AnalysisFrameProperty.Changed.AddClassHandler<WaveformSeekControl>((c, e) => c.OnLiveFrame(e.NewValue as AudioAnalysisFrame));
        IsLiveModeProperty.Changed.AddClassHandler<WaveformSeekControl>((c, _) => c.OnModeChanged());
        ColorModeProperty.Changed.AddClassHandler<WaveformSeekControl>((c, _) => c.RequestLiveRedraw());
        IsStereoSplitProperty.Changed.AddClassHandler<WaveformSeekControl>((c, _) => c.RequestLiveRedraw());
        AffectsRender<WaveformSeekControl>(PeaksProperty, StereoWaveformProperty, ProgressProperty, IsLiveModeProperty);
    }

    public WaveformSeekControl()
    {
        Cursor = new Cursor(StandardCursorType.Hand);
        ClipToBounds = true;
    }

    public IReadOnlyList<float>? Peaks { get => GetValue(PeaksProperty); set => SetValue(PeaksProperty, value); }
    public StereoWaveformData? StereoWaveform { get => GetValue(StereoWaveformProperty); set => SetValue(StereoWaveformProperty, value); }
    public double Progress { get => GetValue(ProgressProperty); set => SetValue(ProgressProperty, value); }
    public bool IsLiveMode { get => GetValue(IsLiveModeProperty); set => SetValue(IsLiveModeProperty, value); }
    public AudioAnalysisFrame? AnalysisFrame { get => GetValue(AnalysisFrameProperty); set => SetValue(AnalysisFrameProperty, value); }
    public bool IsFrozen { get => GetValue(IsFrozenProperty); set => SetValue(IsFrozenProperty, value); }
    public int ColorMode { get => GetValue(ColorModeProperty); set => SetValue(ColorModeProperty, value); }
    public bool IsStereoSplit { get => GetValue(IsStereoSplitProperty); set => SetValue(IsStereoSplitProperty, value); }

    private void OnModeChanged()
    {
        _hoverX = null;
        _isDragging = false;
        Cursor = new Cursor(IsLiveMode ? StandardCursorType.Arrow : StandardCursorType.Hand);
        if (IsLiveMode)
        {
            _liveNeedsFullRedraw = true;
        }
        InvalidateVisual();
    }

    private void RequestLiveRedraw()
    {
        _liveNeedsFullRedraw = true;
        if (IsLiveMode)
            InvalidateVisual();
    }

    private void OnLiveFrame(AudioAnalysisFrame? f)
    {
        if (!IsLiveMode || IsFrozen || f is null || !f.IsActive || f.WaveSlices.Length == 0)
            return;

        int addedCols = 0;
        var slices = f.WaveSlices;
        for (int i = 0; i < slices.Length; i++)
        {
            ref readonly var s = ref slices[i];
            if (s.MinL < _accMinL) _accMinL = s.MinL;
            if (s.MaxL > _accMaxL) _accMaxL = s.MaxL;
            if (s.MinR < _accMinR) _accMinR = s.MinR;
            if (s.MaxR > _accMaxR) _accMaxR = s.MaxR;
            _accRmsL += s.RmsL;
            _accRmsR += s.RmsR;
            _accToneL += s.ToneL;
            _accToneR += s.ToneR;
            if (s.Color7L != 0) _accColor7L = s.Color7L;
            if (s.Color7R != 0) _accColor7R = s.Color7R;
            _accCount++;

            if (_accCount >= MicrosPerMacro)
            {
                float inv = 1f / _accCount;
                _liveRing[_liveHead] = new WaveMicroSlice
                {
                    MinL = _accMinL,
                    MaxL = _accMaxL,
                    MinR = _accMinR,
                    MaxR = _accMaxR,
                    RmsL = _accRmsL * inv,
                    RmsR = _accRmsR * inv,
                    ToneL = _accToneL * inv,
                    ToneR = _accToneR * inv,
                    Color7L = _accColor7L,
                    Color7R = _accColor7R,
                };
                _liveHead = (_liveHead + 1) % LiveRingCap;
                if (_liveCount < LiveRingCap) _liveCount++;
                addedCols++;

                _accMinL = 1f; _accMaxL = -1f;
                _accMinR = 1f; _accMaxR = -1f;
                _accRmsL = 0f; _accRmsR = 0f;
                _accToneL = 0f; _accToneR = 0f;
                _accCount = 0;
            }
        }

        if (addedCols == 0) return;

        if (!IsEffectivelyVisible)
        {
            _liveNeedsFullRedraw = true;
            return;
        }

        if (_liveBmp is null || _liveNeedsFullRedraw)
        {
            InvalidateVisual();
            return;
        }

        int k = Math.Min(addedCols, _liveBw);
        if (k >= _liveBw)
        {
            LiveFullRedraw();
        }
        else
        {
            for (int y = 0; y < _liveBh; y++)
            {
                int row = y * _liveBw;
                Array.Copy(_livePx, row + k, _livePx, row, _liveBw - k);
            }
            for (int c = 0; c < k; c++)
            {
                int x = _liveBw - k + c;
                int offsetBack = k - 1 - c;
                DrawLiveColumn(x, offsetBack);
            }
        }

        MiniMetersWaveRenderer.Flush(_liveBmp, _livePx, _liveBw, _liveBh);
        InvalidateVisual();
    }

    private bool EnsureLiveBitmap()
    {
        double scale = TopLevel.GetTopLevel(this)?.RenderScaling ?? 1.0;
        int w = Math.Max(16, (int)Math.Round(Bounds.Width * scale));
        int h = Math.Max(16, (int)Math.Round(Bounds.Height * scale));
        if (_liveBmp is not null && w == _liveBw && h == _liveBh)
            return false;

        _liveBw = w;
        _liveBh = h;
        _livePx = new int[w * h];
        _liveBmp = MiniMetersWaveRenderer.CreateBitmap(w, h);
        return true;
    }

    private void LiveFullRedraw()
    {
        for (int x = 0; x < _liveBw; x++)
            DrawLiveColumn(x, _liveBw - 1 - x);
        _liveNeedsFullRedraw = false;
    }

    private void DrawLiveColumn(int x, int offsetBack)
    {
        if (offsetBack >= _liveCount)
        {
            for (int y = 0; y < _liveBh; y++)
                _livePx[y * _liveBw + x] = MiniMetersPalette.Black;
            return;
        }

        int idx = ((_liveHead - 1 - offsetBack) % LiveRingCap + LiveRingCap) % LiveRingCap;
        ref readonly var s = ref _liveRing[idx];
        int mode = ColorMode;

        if (IsStereoSplit)
        {
            int laneH = _liveBh / 2;
            MiniMetersWaveRenderer.DrawLane(_livePx, _liveBw, x, 0, laneH, s.MinL, s.MaxL, s.RmsL, ResolveColor(mode, s.ToneL, s.Color7L), 1f);
            MiniMetersWaveRenderer.DrawLane(_livePx, _liveBw, x, laneH, _liveBh - laneH, s.MinR, s.MaxR, s.RmsR, ResolveColor(mode, s.ToneR, s.Color7R), 1f);
        }
        else
        {
            float min = 0.5f * (s.MinL + s.MinR);
            float max = 0.5f * (s.MaxL + s.MaxR);
            float rms = 0.5f * (s.RmsL + s.RmsR);
            float tone = 0.5f * (s.ToneL + s.ToneR);
            MiniMetersWaveRenderer.DrawLane(_livePx, _liveBw, x, 0, _liveBh, min, max, rms, ResolveColor(mode, tone, s.Color7L), 1f);
        }
    }

    private static int ResolveColor(int mode, float tone, int color7) => mode switch
    {
        1 => color7 != 0 ? color7 : MiniMetersPalette.LutColor(MiniMetersPalette.SignatureLut, tone),
        2 => MiniMetersPalette.IceColor,
        _ => MiniMetersPalette.LutColor(MiniMetersPalette.SignatureLut, tone),
    };

    protected override void OnPointerPressed(PointerPressedEventArgs e)
    {
        base.OnPointerPressed(e);
        if (IsLiveMode || Bounds.Width <= 1) return;
        _isDragging = true;
        e.Pointer.Capture(this);
        EmitSeek(e.GetPosition(this).X);
    }

    protected override void OnPointerMoved(PointerEventArgs e)
    {
        base.OnPointerMoved(e);
        if (IsLiveMode) return;
        double x = e.GetPosition(this).X;
        _hoverX = Math.Clamp(x, 0.0, Bounds.Width);
        if (_isDragging && Bounds.Width > 1)
            EmitSeek(x);
        else
            InvalidateVisual();
    }

    protected override void OnPointerExited(PointerEventArgs e)
    {
        base.OnPointerExited(e);
        _hoverX = null;
        InvalidateVisual();
    }

    protected override void OnPointerReleased(PointerReleasedEventArgs e)
    {
        base.OnPointerReleased(e);
        if (_isDragging)
        {
            _isDragging = false;
            e.Pointer.Capture(null);
        }
    }

    private void EmitSeek(double pointerX)
    {
        double ratio = Math.Clamp(pointerX / Bounds.Width, 0.0, 1.0);
        Progress = ratio;
        SeekRequested?.Invoke(ratio);
    }

    public override void Render(DrawingContext ctx)
    {
        double w = Bounds.Width;
        double h = Bounds.Height;
        if (w <= 4 || h <= 8) return;

        var rect = new Rect(0, 0, w, h);
        ctx.DrawRectangle(Brushes.Black, null, rect, 4, 4);

        double laneH = h * 0.5;

        if (IsLiveMode)
        {
            RenderLiveOverview(ctx, rect, w, h, laneH);
            return;
        }

        // ==================== FILE MODE: SEEKABLE DJ OVERVIEW DECK ====================
        double prog = Math.Clamp(Progress, 0.0, 1.0);
        double playX = prog * w;

        DrawSectionGrid(ctx, w, h);

        bool hasWave = false;
        var sw = StereoWaveform;
        if (sw is not null && sw.Count > 0)
        {
            hasWave = true;
            double scale = TopLevel.GetTopLevel(this)?.RenderScaling ?? 1.0;
            int pw = Math.Max(8, (int)Math.Round(w * scale));
            int ph = Math.Max(8, (int)Math.Round(h * scale));
            _cache.Ensure(sw, pw, ph);

            var src = new Rect(0, 0, _cache.PixelWidth, _cache.PixelHeight);
            ctx.DrawImage(_cache.Dim!, src, rect);
            if (playX > 0.5)
            {
                using (ctx.PushClip(new Rect(0, 0, playX, h)))
                    ctx.DrawImage(_cache.Bright!, src, rect);
            }
        }
        else if (Peaks is { Count: > 0 } peaks)
        {
            hasWave = true;
            double midL = laneH * 0.5;
            double midR = laneH + laneH * 0.5;
            int n = peaks.Count;
            double step = w / n;
            double barW = Math.Max(1.2, step - 0.8);
            double maxHalf = Math.Max(3.0, (laneH - 5.0) * 0.46);
            for (int i = 0; i < n; i++)
            {
                float p = Math.Clamp(peaks[i], 0.04f, 1.0f);
                double x = i * step;
                double hh = Math.Max(1.1, p * maxHalf);
                IBrush b = (x + barW * 0.5) <= playX ? PlayedBrush : UnplayedBrush;
                ctx.DrawRectangle(b, null, new Rect(x, midL - hh, barW, hh * 2.0), 0.7, 0.7);
                ctx.DrawRectangle(b, null, new Rect(x, midR - hh, barW, hh * 2.0), 0.7, 0.7);
            }
        }

        ctx.DrawLine(DividerPen, new Point(0, laneH), new Point(w, laneH));

        if (hasWave)
        {
            DrawChannelTag(ctx, "L", 5, 3);
            DrawChannelTag(ctx, "R", 5, laneH + 3);
        }
        else
        {
            var hint = new FormattedText("DJ OVERVIEW DECK — KÉO THẢ HOẶC BẤM LOAD FILE ĐỂ XEM SÓNG TOÀN BÀI & TUA NHANH",
                CultureInfo.InvariantCulture, FlowDirection.LeftToRight, MonoSmall, 9.2, DimHintBrush);
            ctx.DrawText(hint, new Point((w - hint.Width) * 0.5, (h - hint.Height) * 0.5));
        }

        if (_hoverX.HasValue)
        {
            double hx = _hoverX.Value;
            ctx.DrawLine(HoverPen, new Point(hx, 0), new Point(hx, h));
            double pct = Math.Clamp(hx / w, 0.0, 1.0) * 100.0;
            var pFt = new FormattedText($"{pct:F0}%", CultureInfo.InvariantCulture, FlowDirection.LeftToRight, MonoSmall, 8.2, HoverPillFg);
            double px = Math.Clamp(hx + 6, 24, Math.Max(24, w - pFt.Width - 10));
            ctx.DrawRectangle(BadgeBg, DividerPen, new Rect(px - 3, 2, pFt.Width + 6, pFt.Height + 2), 2, 2);
            ctx.DrawText(pFt, new Point(px, 3));
        }

        if (hasWave || prog > 0.0)
        {
            ctx.DrawLine(PlayheadGlowPen, new Point(playX, 0), new Point(playX, h));
            ctx.DrawLine(PlayheadCorePen, new Point(playX, 0), new Point(playX, h));
            DrawCueTriangle(ctx, playX, 0, pointingDown: true, CueArrowBrush);
            DrawCueTriangle(ctx, playX, h, pointingDown: false, CueArrowBrush);
        }
    }

    private void RenderLiveOverview(DrawingContext ctx, Rect rect, double w, double h, double laneH)
    {
        if (EnsureLiveBitmap() || _liveNeedsFullRedraw)
        {
            LiveFullRedraw();
            MiniMetersWaveRenderer.Flush(_liveBmp!, _livePx, _liveBw, _liveBh);
        }

        ctx.DrawImage(_liveBmp!, new Rect(0, 0, _liveBw, _liveBh), rect);

        DrawSectionGrid(ctx, w, h);

        if (IsStereoSplit)
        {
            ctx.DrawLine(DividerPen, new Point(0, laneH), new Point(w, laneH));
            DrawChannelTag(ctx, "L", 5, 3);
            DrawChannelTag(ctx, "R", 5, laneH + 3);
        }
        else
        {
            DrawChannelTag(ctx, "M", 5, 3);
        }

        if (_liveCount == 0)
        {
            var hint = new FormattedText("LIVE OVERVIEW DECK — ĐANG CHỜ TÍN HIỆU WASAPI LOOPBACK (AUDITION / FL / ABLETON / SPOTIFY)",
                CultureInfo.InvariantCulture, FlowDirection.LeftToRight, MonoSmall, 9.0, DimHintBrush);
            ctx.DrawText(hint, new Point((w - hint.Width) * 0.5, (h - hint.Height) * 0.5));
        }

        // Glowing red-white DJ Cue Playhead at the active right edge (100% matching FILE DJ Deck style!)
        double liveX = w - 2.0;
        ctx.DrawLine(PlayheadGlowPen, new Point(liveX, 0), new Point(liveX, h));
        ctx.DrawLine(PlayheadCorePen, new Point(liveX, 0), new Point(liveX, h));
        DrawCueTriangle(ctx, liveX, 0, pointingDown: true, CueArrowBrush);
        DrawCueTriangle(ctx, liveX, h, pointingDown: false, CueArrowBrush);
    }

    private static void DrawSectionGrid(DrawingContext ctx, double w, double h)
    {
        const int slices = 16;
        for (int i = 1; i < slices; i++)
        {
            double gx = (i / (double)slices) * w;
            bool major = (i % 4) == 0;
            ctx.DrawLine(major ? MajorGridPen : MinorGridPen, new Point(gx, 0), new Point(gx, h));
        }
    }

    private static void DrawCueTriangle(DrawingContext ctx, double cx, double edgeY, bool pointingDown, IBrush brush)
    {
        const double halfW = 4.2;
        const double triH = 5.0;
        var geo = new StreamGeometry();
        using (var g = geo.Open())
        {
            double tipY = pointingDown ? edgeY + triH : edgeY - triH;
            g.BeginFigure(new Point(cx - halfW, edgeY), true);
            g.LineTo(new Point(cx + halfW, edgeY));
            g.LineTo(new Point(cx, tipY));
            g.EndFigure(true);
        }
        ctx.DrawGeometry(brush, null, geo);
    }

    private static void DrawChannelTag(DrawingContext ctx, string lbl, double x, double y)
    {
        ctx.DrawRectangle(BadgeBg, DividerPen, new Rect(x, y, 13, 12), 2, 2);
        var ft = new FormattedText(lbl, CultureInfo.InvariantCulture, FlowDirection.LeftToRight, MonoSmall, 8.0, Brushes.White);
        ctx.DrawText(ft, new Point(x + (13 - ft.Width) * 0.5, y + 0.5));
    }
}

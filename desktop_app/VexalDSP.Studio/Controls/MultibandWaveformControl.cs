using System;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Media;
using Avalonia.Media.Imaging;
using VexalDSP.Studio.Models;

namespace VexalDSP.Studio.Controls;

/// <summary>
/// Pixel-accurate MiniMeters Scrolling Waveform:
/// - 1 physical pixel column = 1 micro-slice (~2.6 ms) rendered into a WriteableBitmap
/// - True asymmetric min/max amplitude (needle-sharp black transient notches)
/// - Temporally smoothed tone gradient (Attack 18 ms / Release 75 ms) for silky aurora colors
/// - Modes: 0 = MiniMeters Signature (default), 1 = 7 Color, 2 = Mono (Ice)
/// - Stereo L (top) / R (bottom) lanes or combined Mono
/// </summary>
public sealed class MultibandWaveformControl : Control
{
    public static readonly StyledProperty<AudioAnalysisFrame?> AnalysisFrameProperty =
        AvaloniaProperty.Register<MultibandWaveformControl, AudioAnalysisFrame?>(nameof(AnalysisFrame));

    public static readonly StyledProperty<bool> IsFrozenProperty =
        AvaloniaProperty.Register<MultibandWaveformControl, bool>(nameof(IsFrozen), false);

    public static readonly StyledProperty<int> ColorModeProperty =
        AvaloniaProperty.Register<MultibandWaveformControl, int>(nameof(ColorMode), 0);

    public static readonly StyledProperty<bool> IsStereoSplitProperty =
        AvaloniaProperty.Register<MultibandWaveformControl, bool>(nameof(IsStereoSplit), true);

    private const int RingCap = 4096;
    private readonly WaveMicroSlice[] _ring = new WaveMicroSlice[RingCap];
    private int _ringHead;
    private int _ringCount;

    private WriteableBitmap? _bmp;
    private int[] _px = Array.Empty<int>();
    private int _bw, _bh;
    private bool _needsFullRedraw = true;

    static MultibandWaveformControl()
    {
        AnalysisFrameProperty.Changed.AddClassHandler<MultibandWaveformControl>((c, e) => c.OnFrame(e.NewValue as AudioAnalysisFrame));
        ColorModeProperty.Changed.AddClassHandler<MultibandWaveformControl>((c, _) => c.RequestFullRedraw());
        IsStereoSplitProperty.Changed.AddClassHandler<MultibandWaveformControl>((c, _) => c.RequestFullRedraw());
    }

    public AudioAnalysisFrame? AnalysisFrame { get => GetValue(AnalysisFrameProperty); set => SetValue(AnalysisFrameProperty, value); }
    public bool IsFrozen { get => GetValue(IsFrozenProperty); set => SetValue(IsFrozenProperty, value); }
    public int ColorMode { get => GetValue(ColorModeProperty); set => SetValue(ColorModeProperty, value); }
    public bool IsStereoSplit { get => GetValue(IsStereoSplitProperty); set => SetValue(IsStereoSplitProperty, value); }

    private void RequestFullRedraw()
    {
        _needsFullRedraw = true;
        InvalidateVisual();
    }

    private void OnFrame(AudioAnalysisFrame? f)
    {
        if (IsFrozen || f is null || !f.IsActive || f.WaveSlices.Length == 0)
            return;

        var slices = f.WaveSlices;
        for (int i = 0; i < slices.Length; i++)
        {
            _ring[_ringHead] = slices[i];
            _ringHead = (_ringHead + 1) % RingCap;
            if (_ringCount < RingCap) _ringCount++;
        }

        if (!IsEffectivelyVisible)
        {
            _needsFullRedraw = true;
            return;
        }

        if (_bmp is null || _needsFullRedraw)
        {
            InvalidateVisual();
            return;
        }

        // Fast path: scroll left by k pixels and paint only the k newest columns
        int k = Math.Min(slices.Length, _bw);
        if (k >= _bw)
        {
            FullRedraw();
        }
        else
        {
            for (int y = 0; y < _bh; y++)
            {
                int row = y * _bw;
                Array.Copy(_px, row + k, _px, row, _bw - k);
            }
            for (int c = 0; c < k; c++)
            {
                int x = _bw - k + c;
                int offsetBack = k - 1 - c;
                DrawColumn(x, offsetBack);
            }
        }

        MiniMetersWaveRenderer.Flush(_bmp, _px, _bw, _bh);
        InvalidateVisual();
    }

    private bool EnsureBitmap()
    {
        double scale = TopLevel.GetTopLevel(this)?.RenderScaling ?? 1.0;
        int w = Math.Max(16, (int)Math.Round(Bounds.Width * scale));
        int h = Math.Max(16, (int)Math.Round(Bounds.Height * scale));
        if (_bmp is not null && w == _bw && h == _bh)
            return false;

        _bw = w;
        _bh = h;
        _px = new int[w * h];
        _bmp = MiniMetersWaveRenderer.CreateBitmap(w, h);
        return true;
    }

    private void FullRedraw()
    {
        for (int x = 0; x < _bw; x++)
            DrawColumn(x, _bw - 1 - x);
        _needsFullRedraw = false;
    }

    private void DrawColumn(int x, int offsetBack)
    {
        int laneH = _bh / 2;
        if (offsetBack >= _ringCount)
        {
            for (int y = 0; y < _bh; y++)
                _px[y * _bw + x] = MiniMetersPalette.Black;
            return;
        }

        int idx = ((_ringHead - 1 - offsetBack) % RingCap + RingCap) % RingCap;
        ref readonly var s = ref _ring[idx];
        int mode = ColorMode;

        if (IsStereoSplit)
        {
            MiniMetersWaveRenderer.DrawLane(_px, _bw, x, 0, laneH, s.MinL, s.MaxL, s.RmsL, ResolveColor(mode, s.ToneL, s.Color7L), 1f);
            MiniMetersWaveRenderer.DrawLane(_px, _bw, x, laneH, _bh - laneH, s.MinR, s.MaxR, s.RmsR, ResolveColor(mode, s.ToneR, s.Color7R), 1f);
        }
        else
        {
            float min = 0.5f * (s.MinL + s.MinR);
            float max = 0.5f * (s.MaxL + s.MaxR);
            float rms = 0.5f * (s.RmsL + s.RmsR);
            float tone = 0.5f * (s.ToneL + s.ToneR);
            MiniMetersWaveRenderer.DrawLane(_px, _bw, x, 0, _bh, min, max, rms, ResolveColor(mode, tone, s.Color7L), 1f);
        }
    }

    private static int ResolveColor(int mode, float tone, int color7) => mode switch
    {
        1 => color7 != 0 ? color7 : MiniMetersPalette.LutColor(MiniMetersPalette.SignatureLut, tone),
        2 => MiniMetersPalette.IceColor,
        _ => MiniMetersPalette.LutColor(MiniMetersPalette.SignatureLut, tone),
    };

    public override void Render(DrawingContext ctx)
    {
        double w = Bounds.Width;
        double h = Bounds.Height;
        if (w < 12 || h < 16) return;

        if (EnsureBitmap() || _needsFullRedraw)
        {
            FullRedraw();
            MiniMetersWaveRenderer.Flush(_bmp!, _px, _bw, _bh);
        }

        ctx.DrawImage(_bmp!, new Rect(0, 0, _bw, _bh), new Rect(0, 0, w, h));
    }
}

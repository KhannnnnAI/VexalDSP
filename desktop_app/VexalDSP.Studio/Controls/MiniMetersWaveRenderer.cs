using System;
using System.Runtime.InteropServices;
using Avalonia;
using Avalonia.Media;
using Avalonia.Media.Imaging;
using Avalonia.Platform;
using VexalDSP.Studio.Models;

namespace VexalDSP.Studio.Controls;

/// <summary>
/// MiniMeters Signature color science + pixel-accurate 1-px column waveform renderer.
/// Tone t in [0..1]: 0 = Sub/Kick dominant, 0.5 = Mid/Synth dominant, 1 = High/Air dominant.
/// </summary>
public static class MiniMetersPalette
{
    public const int Black = unchecked((int)0xFF000000);

    /// <summary>MiniMeters Signature: Deep Red -> Orange -> Cream -> Hot Pink -> Light Pink -> Lavender -> Periwinkle -> Ice White.</summary>
    public static readonly int[] SignatureLut = BuildLut(new (float, byte, byte, byte)[]
    {
        (0.00f, 216,  30,  42),
        (0.14f, 255,  90,  31),
        (0.28f, 255, 228, 200),
        (0.42f, 242,  48, 126),
        (0.56f, 255, 133, 190),
        (0.70f, 180, 140, 255),
        (0.84f, 134, 168, 255),
        (1.00f, 230, 241, 255),
    });

    /// <summary>Classic warm multiband: Red-Orange -> Pink -> Gold -> Mint.</summary>
    public static readonly int[] WarmLut = BuildLut(new (float, byte, byte, byte)[]
    {
        (0.00f, 249,  83,  30),
        (0.35f, 244,  63, 140),
        (0.68f, 250, 204,  21),
        (1.00f,  74, 222, 128),
    });

    public static readonly int IceColor = Pack(203, 216, 238);

    public static int Pack(byte r, byte g, byte b)
        => unchecked((int)(0xFF000000u | ((uint)r << 16) | ((uint)g << 8) | b));

    public static int Pack(Color c) => Pack(c.R, c.G, c.B);

    /// <summary>Converts normalized smoothed 3-band energies into a high-contrast MiniMeters tone position [0..1].</summary>
    public static float ToneFromBands(float low, float mid, float high)
    {
        float pLow = MathF.Pow(MathF.Max(0f, low), 2.5f);
        float pMid = MathF.Pow(MathF.Max(0f, mid), 2.5f);
        float pHigh = MathF.Pow(MathF.Max(0f, high), 2.5f);
        float sum = pLow + pMid + pHigh;
        if (sum < 1e-9f)
            return 0.45f;
        float t = (0.5f * pMid + pHigh) / sum;
        return Math.Clamp(0.5f + (t - 0.5f) * 1.45f, 0f, 1f);
    }

    public static int LutColor(int[] lut, float t)
        => lut[Math.Clamp((int)(t * 255f), 0, 255)];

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
            lut[i] = Pack(
                (byte)(a.r + (b.r - a.r) * k),
                (byte)(a.g + (b.g - a.g) * k),
                (byte)(a.b + (b.b - a.b) * k));
        }
        return lut;
    }
}

public static class MiniMetersWaveRenderer
{
    /// <summary>
    /// Paints one 1-pixel column of a single channel lane with true asymmetric min/max amplitude,
    /// pastel luminous RMS core, saturated peak excursions, and pure-black background.
    /// </summary>
    public static void DrawLane(int[] px, int stride, int x, int laneTop, int laneH,
                                float min, float max, float rms, int color, float dim)
    {
        if (laneH <= 1) return;

        double half = laneH * 0.5 * 0.97;
        double mid = laneTop + laneH * 0.5;

        float hi = Math.Clamp(max, -1f, 1f);
        float lo = Math.Clamp(min, -1f, 1f);
        if (hi < lo) (hi, lo) = (lo, hi);

        int laneEnd = laneTop + laneH - 1;
        // True silence gate (~ -50 dBFS floor): never paint a fake dotted/colored center stripe during idle noise!
        if ((hi - lo) < 0.0035f && MathF.Abs(hi) < 0.0035f && rms < 0.0022f)
        {
            for (int y = laneTop; y <= laneEnd; y++)
                px[y * stride + x] = MiniMetersPalette.Black;
            return;
        }

        int yTop = (int)Math.Floor(mid - hi * half);
        int yBot = (int)Math.Ceiling(mid - lo * half);
        yTop = Math.Clamp(yTop, laneTop, laneEnd);
        yBot = Math.Clamp(yBot, laneTop, laneEnd);

        double rmsHalf = Math.Max(0.5, Math.Clamp(rms, 0f, 1f) * half);

        int cr = (color >> 16) & 0xFF;
        int cg = (color >> 8) & 0xFF;
        int cb = color & 0xFF;

        for (int y = laneTop; y <= laneEnd; y++)
        {
            int idx = y * stride + x;
            if (y < yTop || y > yBot)
            {
                px[idx] = MiniMetersPalette.Black;
                continue;
            }

            double d = Math.Abs(y + 0.5 - mid);
            float r, g, b;
            if (d <= rmsHalf)
            {
                // Luminous pastel core (brighter toward the center axis)
                float f = (float)(1.0 - d / rmsHalf);
                float w = 0.16f + 0.18f * f;
                r = cr + (255 - cr) * w;
                g = cg + (255 - cg) * w;
                b = cb + (255 - cb) * w;
            }
            else
            {
                // Saturated outer transient spikes
                r = cr * 0.9f;
                g = cg * 0.9f;
                b = cb * 0.9f;
            }

            px[idx] = MiniMetersPalette.Pack((byte)(r * dim), (byte)(g * dim), (byte)(b * dim));
        }
    }

    public static void Flush(WriteableBitmap bmp, int[] px, int w, int h)
    {
        using var fb = bmp.Lock();
        if (fb.RowBytes == w * 4)
        {
            Marshal.Copy(px, 0, fb.Address, Math.Min(px.Length, w * h));
        }
        else
        {
            for (int y = 0; y < h; y++)
                Marshal.Copy(px, y * w, fb.Address + y * fb.RowBytes, w);
        }
    }

    public static WriteableBitmap CreateBitmap(int w, int h)
        => new(new PixelSize(Math.Max(1, w), Math.Max(1, h)), new Vector(96, 96), PixelFormat.Bgra8888, AlphaFormat.Opaque);

    /// <summary>Renders a full-track Stereo L/R MiniMeters overview into a pixel buffer (L top lane, R bottom lane).</summary>
    public static void RenderTimeline(StereoWaveformData d, int[] px, int w, int h, float dim)
    {
        int n = d.Count;
        int laneH = h / 2;
        int laneH2 = h - laneH;

        if (n == 0)
        {
            Array.Fill(px, MiniMetersPalette.Black);
            return;
        }

        for (int x = 0; x < w; x++)
        {
            int b0 = (int)((long)x * n / w);
            int b1 = Math.Max(b0 + 1, (int)((long)(x + 1) * n / w));
            b1 = Math.Min(b1, n);

            float minL = 1f, maxL = -1f, minR = 1f, maxR = -1f;
            float rmsL = 0f, rmsR = 0f, toneL = 0f, toneR = 0f;
            int cnt = 0;
            for (int b = b0; b < b1; b++)
            {
                if (d.MinL[b] < minL) minL = d.MinL[b];
                if (d.MaxL[b] > maxL) maxL = d.MaxL[b];
                if (d.MinR[b] < minR) minR = d.MinR[b];
                if (d.MaxR[b] > maxR) maxR = d.MaxR[b];
                rmsL += d.RmsL[b];
                rmsR += d.RmsR[b];
                toneL += d.ToneL[b];
                toneR += d.ToneR[b];
                cnt++;
            }
            if (cnt == 0) continue;
            rmsL /= cnt; rmsR /= cnt; toneL /= cnt; toneR /= cnt;

            DrawLane(px, w, x, 0, laneH, minL, maxL, rmsL, MiniMetersPalette.LutColor(MiniMetersPalette.SignatureLut, toneL), dim);
            DrawLane(px, w, x, laneH, laneH2, minR, maxR, rmsR, MiniMetersPalette.LutColor(MiniMetersPalette.SignatureLut, toneR), dim);
        }
    }
}

/// <summary>Caches bright (played) + dimmed (unplayed) MiniMeters timeline bitmaps per data/size.</summary>
public sealed class TimelineWaveBitmapCache
{
    private StereoWaveformData? _data;
    private int _w, _h;

    public WriteableBitmap? Bright { get; private set; }
    public WriteableBitmap? Dim { get; private set; }
    public int PixelWidth => _w;
    public int PixelHeight => _h;

    public void Ensure(StereoWaveformData data, int w, int h)
    {
        w = Math.Max(8, w);
        h = Math.Max(8, h);
        if (ReferenceEquals(data, _data) && w == _w && h == _h && Bright is not null)
            return;

        _data = data;
        _w = w;
        _h = h;

        var px = new int[w * h];

        MiniMetersWaveRenderer.RenderTimeline(data, px, w, h, 1.0f);
        Bright = MiniMetersWaveRenderer.CreateBitmap(w, h);
        MiniMetersWaveRenderer.Flush(Bright, px, w, h);

        MiniMetersWaveRenderer.RenderTimeline(data, px, w, h, 0.5f);
        Dim = MiniMetersWaveRenderer.CreateBitmap(w, h);
        MiniMetersWaveRenderer.Flush(Dim, px, w, h);
    }
}

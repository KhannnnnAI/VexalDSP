using System;
using Avalonia.Media;

namespace VexalDSP.Studio.Models;

/// <summary>
/// Full-track Stereo L/R MiniMeters-style overview: true asymmetric min/max amplitude per bin,
/// RMS core, and temporally smoothed 3-band tone position (0 = Sub/Kick, 0.5 = Mid, 1 = Air).
/// </summary>
public sealed class StereoWaveformData
{
    public float[] MinL { get; init; } = Array.Empty<float>();
    public float[] MaxL { get; init; } = Array.Empty<float>();
    public float[] MinR { get; init; } = Array.Empty<float>();
    public float[] MaxR { get; init; } = Array.Empty<float>();
    public float[] RmsL { get; init; } = Array.Empty<float>();
    public float[] RmsR { get; init; } = Array.Empty<float>();
    public float[] ToneL { get; init; } = Array.Empty<float>();
    public float[] ToneR { get; init; } = Array.Empty<float>();

    public int Count => MinL.Length;

    private static readonly (float r, float g, float b)[] Palette7 =
    {
        (255f,  30f,  66f),
        (255f, 115f,  21f),
        (255f, 214f,  10f),
        ( 34f, 229f, 104f),
        (  0f, 229f, 255f),
        ( 59f, 130f, 246f),
        (224f,  64f, 251f),
    };

    /// <summary>Winner-emphasized 7-band rainbow blender (used by the optional 7-Band live waveform mode).</summary>
    public static Color BlendSevenBandVivid(ReadOnlySpan<float> weightedBands)
    {
        float sum = 1e-6f;
        Span<float> sharpened = stackalloc float[7];
        for (int b = 0; b < 7; b++)
        {
            float s = MathF.Pow(MathF.Max(0f, weightedBands[b]), 2.3f);
            sharpened[b] = s;
            sum += s;
        }

        float r = 0f, g = 0f, bl = 0f;
        for (int b = 0; b < 7; b++)
        {
            float w = sharpened[b] / sum;
            r += w * Palette7[b].r;
            g += w * Palette7[b].g;
            bl += w * Palette7[b].b;
        }

        float maxC = MathF.Max(r, MathF.Max(g, bl));
        if (maxC > 1f)
        {
            float boost = 250f / maxC;
            r = Math.Clamp(r * boost, 0f, 255f);
            g = Math.Clamp(g * boost, 0f, 255f);
            bl = Math.Clamp(bl * boost, 0f, 255f);
        }

        return Color.FromRgb((byte)r, (byte)g, (byte)bl);
    }
}

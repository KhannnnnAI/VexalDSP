using System;
using System.IO;
using System.Threading;
using System.Threading.Tasks;
using VexalDSP.Studio.Controls;
using VexalDSP.Studio.Interop;
using VexalDSP.Studio.Models;
using NAudio.Wave;

namespace VexalDSP.Studio.Services;

/// <summary>
/// Full-track MiniMeters-style Stereo analyzer (default 2048 bins):
/// true asymmetric min/max per channel, RMS core, and 3-band (Low &lt; 220 Hz, Mid, High &gt; 3.5 kHz)
/// perceptual energies smoothed across neighbouring bins into a silky tone gradient.
/// </summary>
public static class StereoWaveformAnalyzer
{
    private const float GainLow = 1.0f;
    private const float GainMid = 1.9f;
    private const float GainHigh = 4.2f;

    public static Task<StereoWaveformData?> ComputeAsync(string filePath, int bins = 2048, CancellationToken ct = default)
        => Task.Run(() => ComputeInternal(filePath, bins, ct), ct);

    private static unsafe StereoWaveformData? ComputeInternal(string filePath, int bins, CancellationToken ct)
    {
        if (string.IsNullOrWhiteSpace(filePath) || !File.Exists(filePath))
            return null;

        // Ultra-fast native Rust (Symphonia + SIMD) full-track multiband waveform (< 80 ms on 5-min tracks!)
        if (NativeDspInterop.IsAvailable)
        {
            int reqBins = Math.Clamp(bins, 128, 8192);
            var nMinL = new float[reqBins];
            var nMaxL = new float[reqBins];
            var nRmsL = new float[reqBins];
            var nToneL = new float[reqBins];
            var nMinR = new float[reqBins];
            var nMaxR = new float[reqBins];
            var nRmsR = new float[reqBins];
            var nToneR = new float[reqBins];
            FfiWaveformMeta meta = default;

            int ok;
            fixed (float* pMinL = nMinL, pMaxL = nMaxL, pRmsL = nRmsL, pToneL = nToneL,
                          pMinR = nMinR, pMaxR = nMaxR, pRmsR = nRmsR, pToneR = nToneR)
            {
                ok = NativeDspInterop.waveform_compute_file(
                    filePath, reqBins,
                    pMinL, pMaxL, pRmsL, pToneL,
                    pMinR, pMaxR, pRmsR, pToneR,
                    &meta);
            }

            if (ok != 0 && meta.Bins >= 128)
            {
                int actual = meta.Bins;
                if (actual < reqBins)
                {
                    Array.Resize(ref nMinL, actual);
                    Array.Resize(ref nMaxL, actual);
                    Array.Resize(ref nRmsL, actual);
                    Array.Resize(ref nToneL, actual);
                    Array.Resize(ref nMinR, actual);
                    Array.Resize(ref nMaxR, actual);
                    Array.Resize(ref nRmsR, actual);
                    Array.Resize(ref nToneR, actual);
                }
                return new StereoWaveformData
                {
                    MinL = nMinL,
                    MaxL = nMaxL,
                    RmsL = nRmsL,
                    ToneL = nToneL,
                    MinR = nMinR,
                    MaxR = nMaxR,
                    RmsR = nRmsR,
                    ToneR = nToneR,
                };
            }
        }

        try
        {
            using var reader = new AudioFileReader(filePath);
            int sr = reader.WaveFormat.SampleRate;
            int channels = Math.Max(1, reader.WaveFormat.Channels);
            long totalFrames = reader.Length / (sizeof(float) * channels);
            if (totalFrames < 64)
                return null;

            int n = (int)Math.Clamp(bins, 128, Math.Min(bins, totalFrames));
            double framesPerBin = totalFrames / (double)n;

            var minL = new float[n]; var maxL = new float[n];
            var minR = new float[n]; var maxR = new float[n];
            Array.Fill(minL, 1f); Array.Fill(maxL, -1f);
            Array.Fill(minR, 1f); Array.Fill(maxR, -1f);

            var sqL = new double[n]; var sqR = new double[n];
            var loL = new double[n]; var miL = new double[n]; var hiL = new double[n];
            var loR = new double[n]; var miR = new double[n]; var hiR = new double[n];
            var cnt = new int[n];

            float aLow = (float)(1.0 - Math.Exp(-2.0 * Math.PI * 220.0 / sr));
            float aHigh = (float)(1.0 - Math.Exp(-2.0 * Math.PI * Math.Min(3500.0, sr * 0.45) / sr));
            float lpLoL = 0, lpHiL = 0, lpLoR = 0, lpHiR = 0;

            var buf = new float[16384 * channels];
            long frame = 0;
            int read;
            while ((read = reader.Read(buf, 0, buf.Length)) > 0)
            {
                ct.ThrowIfCancellationRequested();
                for (int i = 0; i + channels - 1 < read; i += channels)
                {
                    float l = buf[i];
                    float r = channels >= 2 ? buf[i + 1] : l;
                    int b = Math.Min(n - 1, (int)(frame / framesPerBin));

                    if (l < minL[b]) minL[b] = l;
                    if (l > maxL[b]) maxL[b] = l;
                    if (r < minR[b]) minR[b] = r;
                    if (r > maxR[b]) maxR[b] = r;
                    sqL[b] += l * l;
                    sqR[b] += r * r;

                    lpLoL += aLow * (l - lpLoL);
                    lpHiL += aHigh * (l - lpHiL);
                    lpLoR += aLow * (r - lpLoR);
                    lpHiR += aHigh * (r - lpHiR);

                    float bl = lpLoL, bm = lpHiL - lpLoL, bh = l - lpHiL;
                    float rl = lpLoR, rm = lpHiR - lpLoR, rh = r - lpHiR;
                    loL[b] += bl * bl; miL[b] += bm * bm; hiL[b] += bh * bh;
                    loR[b] += rl * rl; miR[b] += rm * rm; hiR[b] += rh * rh;
                    cnt[b]++;
                    frame++;
                }
            }

            float peak = 1e-5f;
            for (int b = 0; b < n; b++)
            {
                peak = MathF.Max(peak, MathF.Max(MathF.Abs(minL[b]), MathF.Abs(maxL[b])));
                peak = MathF.Max(peak, MathF.Max(MathF.Abs(minR[b]), MathF.Abs(maxR[b])));
            }
            float norm = 1f / peak;

            var rmsL = new float[n]; var rmsR = new float[n];
            var eLoL = new float[n]; var eMiL = new float[n]; var eHiL = new float[n];
            var eLoR = new float[n]; var eMiR = new float[n]; var eHiR = new float[n];

            for (int b = 0; b < n; b++)
            {
                int c = Math.Max(1, cnt[b]);
                if (cnt[b] == 0)
                {
                    minL[b] = maxL[b] = minR[b] = maxR[b] = 0f;
                }
                minL[b] *= norm; maxL[b] *= norm; minR[b] *= norm; maxR[b] *= norm;
                rmsL[b] = (float)Math.Sqrt(sqL[b] / c) * norm;
                rmsR[b] = (float)Math.Sqrt(sqR[b] / c) * norm;

                eLoL[b] = (float)Math.Sqrt(loL[b] / c) * GainLow;
                eMiL[b] = (float)Math.Sqrt(miL[b] / c) * GainMid;
                eHiL[b] = (float)Math.Sqrt(hiL[b] / c) * GainHigh;
                eLoR[b] = (float)Math.Sqrt(loR[b] / c) * GainLow;
                eMiR[b] = (float)Math.Sqrt(miR[b] / c) * GainMid;
                eHiR[b] = (float)Math.Sqrt(hiR[b] / c) * GainHigh;
            }

            // Adaptive per-band mean normalization so every genre spans the full Red -> Orange -> Cream -> Pink -> Lavender -> Ice-Blue range!
            NormalizeMean(eLoL); NormalizeMean(eMiL); NormalizeMean(eHiL);
            NormalizeMean(eLoR); NormalizeMean(eMiR); NormalizeMean(eHiR);

            // Silky color envelope: light 5-tap Gaussian smoothing across neighbouring bins
            Smooth(eLoL); Smooth(eMiL); Smooth(eHiL);
            Smooth(eLoR); Smooth(eMiR); Smooth(eHiR);

            var toneL = new float[n];
            var toneR = new float[n];
            for (int b = 0; b < n; b++)
            {
                toneL[b] = MiniMetersPalette.ToneFromBands(eLoL[b], eMiL[b], eHiL[b]);
                toneR[b] = MiniMetersPalette.ToneFromBands(eLoR[b], eMiR[b], eHiR[b]);
            }

            return new StereoWaveformData
            {
                MinL = minL, MaxL = maxL, MinR = minR, MaxR = maxR,
                RmsL = rmsL, RmsR = rmsR,
                ToneL = toneL, ToneR = toneR,
            };
        }
        catch
        {
            return null;
        }
    }

    private static void NormalizeMean(float[] v)
    {
        double sum = 0;
        for (int i = 0; i < v.Length; i++) sum += v[i];
        float mean = (float)Math.Max(1e-6, sum / Math.Max(1, v.Length));
        for (int i = 0; i < v.Length; i++) v[i] /= mean;
    }

    private static void Smooth(float[] v)
    {
        int n = v.Length;
        if (n < 5) return;
        var tmp = new float[n];
        for (int i = 0; i < n; i++)
        {
            float a = v[Math.Max(0, i - 2)];
            float b = v[Math.Max(0, i - 1)];
            float c = v[i];
            float d = v[Math.Min(n - 1, i + 1)];
            float e = v[Math.Min(n - 1, i + 2)];
            tmp[i] = a * 0.0625f + b * 0.25f + c * 0.375f + d * 0.25f + e * 0.0625f;
        }
        Array.Copy(tmp, v, n);
    }
}

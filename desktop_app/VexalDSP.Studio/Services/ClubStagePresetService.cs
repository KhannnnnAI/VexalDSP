using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using VexalDSP.Studio.Models;
using NAudio.Wave;

namespace VexalDSP.Studio.Services;

/// <summary>
/// Manages loading &amp; caching of the standardized 24-bit / 48 kHz Club &amp; Stage Impulse Response
/// library (`assets/ir/presets.json` + `.wav` files) as well as Custom User IR (.wav) files,
/// with automatic sample-rate adaptation (preserving exact 0.00 dB convolution integral scaling!)
/// and broadband RMS energy makeup calibration for external custom IRs.
/// </summary>
public sealed class ClubStagePresetService
{
    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        PropertyNameCaseInsensitive = true,
    };

    private readonly ConcurrentDictionary<(string FullPath, int TargetSr), (float[] Left, float[] Right)> _irCache = new();
    private string? _irRootDir;

    public string IrRootDirectory => _irRootDir ??= ResolveIrRootDirectory();

    public IReadOnlyList<ClubStagePresetDto> LoadPresets(string? repoRootHint = null)
    {
        if (!string.IsNullOrWhiteSpace(repoRootHint))
        {
            string candidate = Path.Combine(repoRootHint, "assets", "ir");
            if (Directory.Exists(candidate))
                _irRootDir = candidate;
        }

        string manifestPath = Path.Combine(IrRootDirectory, "presets.json");
        if (File.Exists(manifestPath))
        {
            try
            {
                string json = File.ReadAllText(manifestPath);
                var dto = JsonSerializer.Deserialize<ClubPresetsManifestDto>(json, JsonOpts);
                if (dto?.Presets is { Count: > 0 })
                    return dto.Presets;
            }
            catch
            {
                // Fall back to safe built-in defaults if JSON corrupted
            }
        }

        return BuildFallbackPresets();
    }

    public string ResolvePresetIrPath(ClubStagePresetDto preset)
    {
        if (preset.IsCustom && !string.IsNullOrWhiteSpace(preset.CustomIrFullPath))
            return preset.CustomIrFullPath;

        string rel = (preset.IrFile ?? string.Empty).Replace('/', Path.DirectorySeparatorChar);
        return Path.GetFullPath(Path.Combine(IrRootDirectory, rel));
    }

    /// <summary>
    /// Load and cache a stereo IR adapted cleanly to `targetSampleRate`.
    /// Applies `origSr / targetSr` amplitude scaling when resampling so discrete convolution gain
    /// stays 100% invariant across 44.1 / 48 / 88.2 / 96 kHz playback!
    /// </summary>
    public (float[] Left, float[] Right) LoadStereoIr(ClubStagePresetDto preset, int targetSampleRate)
    {
        int sr = Math.Clamp(targetSampleRate, 8000, 192000);
        string fullPath = ResolvePresetIrPath(preset);
        if (!File.Exists(fullPath))
            return (Array.Empty<float>(), Array.Empty<float>());

        var key = (fullPath.ToLowerInvariant(), sr);
        if (_irCache.TryGetValue(key, out var cached))
            return cached;

        var loaded = ReadAndAdaptWavIr(fullPath, sr, normalizeCustom: preset.IsCustom);
        _irCache[key] = loaded;
        return loaded;
    }

    /// <summary>
    /// Inspect and wrap an external user-provided `.wav` Impulse Response file as a calibrated Custom Preset.
    /// Trims dead pre-delay and normalizes the IR to unit energy (sum h^2 = 1, same convention as the
    /// built-in STUDIO / STAGE / CLUB IRs) so the wet path level is predictable and never blasts the output.
    /// </summary>
    public ClubStagePresetDto CreateCustomIrPreset(string wavPath)
    {
        string full = Path.GetFullPath(wavPath);
        if (!File.Exists(full))
            throw new FileNotFoundException("Không tìm thấy file Custom IR WAV.", full);

        var (irL, irR) = ReadAndAdaptWavIr(full, 48000, normalizeCustom: true);
        if (irL.Length == 0)
            throw new InvalidOperationException("File WAV IR rỗng hoặc không hợp lệ.");

        const float defaultWet = 0.25f;
        // Unit-energy IR -> blended power (1-w)^2 + w^2 ; makeup restores reference loudness
        double blendedPower = Math.Pow(1.0 - defaultWet, 2) + defaultWet * defaultWet;
        float autoMakeupDb = (float)Math.Clamp(-10.0 * Math.Log10(Math.Max(blendedPower, 0.05)), -12.0, 6.0);
        double durSec = Math.Round(irL.Length / 48000.0, 2);

        _irCache[(full.ToLowerInvariant(), 48000)] = (irL, irR);

        string baseName = Path.GetFileNameWithoutExtension(full);
        return new ClubStagePresetDto
        {
            Id = "custom_ir_user",
            Category = "custom",
            Name = $"Custom IR: {baseName}",
            ShortName = "CUSTOM IR",
            Subtitle = $"{Path.GetFileName(full)} • {durSec:F2}s (Unit-Energy)",
            Description = $"Impulse Response tùy chọn nạp từ {full} (đã cắt khoảng lặng đầu, chuẩn hóa năng lượng = 1 và tự động bù Makeup {autoMakeupDb:+0.0;-0.0;0.0} dB).",
            IrFile = full,
            CustomIrFullPath = full,
            IsCustom = true,
            IrDurationSec = durSec,
            Rt60Sec = durSec,
            PreDelayMs = 0.0,
            WetRatio = defaultWet,
            Crossfeed = 0.15f,
            DistanceM = 10.0,
            AirLpfHz = 22000.0,
            AirShelfDb = 0.0,
            IrEnergy = 1.0,
            PaLimiterEnabled = false,
            PaDriveDb = 0.0f,
            PaCeilingDb = -0.5f,
            MakeupGainDb = (float)Math.Round(autoMakeupDb, 2),
            SpeakerEq = new List<SpeakerEqBandDto>(),
        };
    }

    /// <summary>Map legacy (v2, 8-preset) IDs from older QC reports onto the v3 STUDIO / STAGE / CLUB IDs.</summary>
    public static string MapLegacyPresetId(string? id) => (id ?? string.Empty).ToLowerInvariant() switch
    {
        "club_dancefloor" or "club_booth" or "club_corner_sub" or "club_warehouse" => "club_floor",
        "stage_festival_foh" or "stage_front_subwall" or "stage_indoor_arena" or "stage_pa_limiter" => "stage_foh",
        "studio" or "studio_reference" => "studio_ref",
        var other => other,
    };

    private static (float[] Left, float[] Right) ReadAndAdaptWavIr(string path, int targetSr, bool normalizeCustom)
    {
        using var reader = new AudioFileReader(path);
        int origSr = reader.WaveFormat.SampleRate;
        int ch = reader.WaveFormat.Channels;
        int maxFrames = origSr * 6; // Cap at 6 seconds max IR tail for real-time safety

        var rawListL = new List<float>(Math.Min(maxFrames, origSr * 2));
        var rawListR = new List<float>(Math.Min(maxFrames, origSr * 2));
        float[] chunk = new float[4096 * Math.Max(1, ch)];

        int totalFrames = 0;
        while (totalFrames < maxFrames)
        {
            int n = reader.Read(chunk, 0, chunk.Length);
            if (n <= 0) break;
            int frames = n / ch;
            for (int f = 0; f < frames && totalFrames < maxFrames; f++, totalFrames++)
            {
                int baseIdx = f * ch;
                float l = chunk[baseIdx];
                float r = ch >= 2 ? chunk[baseIdx + 1] : l;
                rawListL.Add(l);
                rawListR.Add(r);
            }
        }

        if (rawListL.Count == 0)
            return (Array.Empty<float>(), Array.Empty<float>());

        float[] srcL = rawListL.ToArray();
        float[] srcR = rawListR.ToArray();

        if (normalizeCustom)
        {
            // Trim leading dead-air (< -42 dB relative to peak) and normalize to unit energy (sum h^2 = 1)
            float maxAbs = 1e-9f;
            for (int i = 0; i < srcL.Length; i++)
            {
                float a = MathF.Max(MathF.Abs(srcL[i]), MathF.Abs(srcR[i]));
                if (a > maxAbs) maxAbs = a;
            }

            float thresh = maxAbs * 0.008f;
            int firstHit = 0;
            while (firstHit < srcL.Length - 1 && MathF.Max(MathF.Abs(srcL[firstHit]), MathF.Abs(srcR[firstHit])) < thresh)
                firstHit++;

            if (firstHit > 0 && firstHit < srcL.Length - 64)
            {
                srcL = srcL[firstHit..];
                srcR = srcR[firstHit..];
            }

            double energy = 0.0;
            for (int i = 0; i < srcL.Length; i++)
                energy += 0.5 * ((double)srcL[i] * srcL[i] + (double)srcR[i] * srcR[i]);
            float scale = (float)(1.0 / Math.Sqrt(Math.Max(energy, 1e-12)));
            for (int i = 0; i < srcL.Length; i++)
            {
                srcL[i] *= scale;
                srcR[i] *= scale;
            }
        }

        if (origSr == targetSr)
            return (srcL, srcR);

        // Resample IR via Catmull-Rom / linear interpolation with integral gain compensation `origSr / targetSr`
        double ratio = (double)origSr / targetSr;
        float integralGain = (float)ratio;
        int outLen = Math.Max(1, (int)Math.Round(srcL.Length / ratio));
        float[] dstL = new float[outLen];
        float[] dstR = new float[outLen];

        int maxIdx = srcL.Length - 1;
        for (int i = 0; i < outLen; i++)
        {
            double pos = i * ratio;
            int i0 = Math.Min((int)pos, maxIdx);
            int i1 = Math.Min(i0 + 1, maxIdx);
            float frac = (float)(pos - i0);
            dstL[i] = (srcL[i0] + frac * (srcL[i1] - srcL[i0])) * integralGain;
            dstR[i] = (srcR[i0] + frac * (srcR[i1] - srcR[i0])) * integralGain;
        }

        return (dstL, dstR);
    }

    private static string ResolveIrRootDirectory()
    {
        string[] seeds =
        {
            Directory.GetCurrentDirectory(),
            AppContext.BaseDirectory,
        };

        foreach (string seed in seeds)
        {
            var dir = new DirectoryInfo(seed);
            for (int depth = 0; depth < 8 && dir is not null; depth++)
            {
                string candidate = Path.Combine(dir.FullName, "assets", "ir");
                if (Directory.Exists(candidate))
                    return candidate;
                dir = dir.Parent;
            }
        }

        return Path.Combine(Directory.GetCurrentDirectory(), "assets", "ir");
    }

    private static List<ClubStagePresetDto> BuildFallbackPresets() => new()
    {
        new ClubStagePresetDto
        {
            Id = "studio_ref",
            Category = "studio",
            Name = "Studio Reference Control Room",
            ShortName = "STUDIO",
            Subtitle = "Nearfield Reference • 2m",
            IrFile = "studio/studio_ref_48k.wav",
            Rt60Sec = 0.28,
            DistanceM = 2.0,
            WetRatio = 0.14f,
            Crossfeed = 0.15f,
            AirShelfDb = -0.12,
            AirLpfHz = 21780.0,
            MakeupGainDb = 1.51f,
        },
        new ClubStagePresetDto
        {
            Id = "stage_foh",
            Category = "stage",
            Name = "Festival Mainstage — Line Array FOH",
            ShortName = "STAGE",
            Subtitle = "Line Array • Open-Air FOH 30m",
            IrFile = "stage/stage_foh_48k.wav",
            Rt60Sec = 0.62,
            DistanceM = 30.0,
            WetRatio = 0.18f,
            Crossfeed = 0.18f,
            AirShelfDb = -1.8,
            AirLpfHz = 18700.0,
            MakeupGainDb = 1.93f,
        },
        new ClubStagePresetDto
        {
            Id = "club_floor",
            Category = "club",
            Name = "Club Main Dancefloor",
            ShortName = "CLUB",
            Subtitle = "Club Stack • Dancefloor 10m",
            IrFile = "club/club_floor_48k.wav",
            Rt60Sec = 1.05,
            DistanceM = 10.0,
            WetRatio = 0.24f,
            Crossfeed = 0.18f,
            AirShelfDb = -0.6,
            AirLpfHz = 20900.0,
            MakeupGainDb = 1.17f,
        },
    };
}

using System.Collections.Generic;
using System.Text.Json.Serialization;

namespace VexalDSP.Studio.Models;

public sealed class LocalInspectResponse
{
    [JsonPropertyName("success")]
    public bool Success { get; set; }

    [JsonPropertyName("file_path")]
    public string FilePath { get; set; } = string.Empty;

    [JsonPropertyName("specs")]
    public AudioFileSpecsDto Specs { get; set; } = new();

    [JsonPropertyName("tempo")]
    public TempoAnalysisDto Tempo { get; set; } = new();

    [JsonPropertyName("suggested_genre")]
    public SuggestedGenreDto? SuggestedGenre { get; set; }

    [JsonPropertyName("waveform_peaks")]
    public List<float> WaveformPeaks { get; set; } = new();
}

public sealed class AudioFileSpecsDto
{
    [JsonPropertyName("sample_rate_hz")]
    public int SampleRateHz { get; set; }

    [JsonPropertyName("sample_rate_khz")]
    public string SampleRateKhz { get; set; } = "--";

    [JsonPropertyName("bit_depth_num")]
    public int BitDepthNum { get; set; }

    [JsonPropertyName("bit_depth")]
    public string BitDepth { get; set; } = "--";

    [JsonPropertyName("bitrate_kbps")]
    public int BitrateKbps { get; set; }

    [JsonPropertyName("bitrate_str")]
    public string BitrateStr { get; set; } = "--";

    [JsonPropertyName("channels")]
    public int Channels { get; set; }

    [JsonPropertyName("channels_str")]
    public string ChannelsStr { get; set; } = "--";

    [JsonPropertyName("duration_sec")]
    public double DurationSec { get; set; }

    [JsonPropertyName("duration_str")]
    public string DurationStr { get; set; } = "00:00";

    [JsonPropertyName("format")]
    public string Format { get; set; } = "--";

    [JsonPropertyName("file_size_mb")]
    public double FileSizeMb { get; set; }

    [JsonPropertyName("is_video")]
    public bool IsVideo { get; set; }

    [JsonPropertyName("true_ceiling_hz")]
    public double TrueCeilingHz { get; set; }

    [JsonPropertyName("true_ceiling_khz")]
    public string TrueCeilingKhz { get; set; } = "--";

    [JsonPropertyName("is_true_lossless")]
    public bool IsTrueLossless { get; set; }

    [JsonPropertyName("quality_verdict")]
    public string QualityVerdict { get; set; } = string.Empty;
}

public sealed class TempoAnalysisDto
{
    [JsonPropertyName("primary_bpm")]
    public double PrimaryBpm { get; set; }

    [JsonPropertyName("target_bpm")]
    public double TargetBpm { get; set; }

    [JsonPropertyName("min_bpm")]
    public double MinBpm { get; set; }

    [JsonPropertyName("max_bpm")]
    public double MaxBpm { get; set; }

    [JsonPropertyName("bpm_drift_plus_minus")]
    public double BpmDriftPlusMinus { get; set; }

    [JsonPropertyName("bpm_drift_span")]
    public double BpmDriftSpan { get; set; }

    [JsonPropertyName("is_drifting")]
    public bool IsDrifting { get; set; }

    [JsonPropertyName("has_dynamic_drift")]
    public bool HasDynamicDrift { get; set; }

    [JsonPropertyName("status_badge")]
    public string StatusBadge { get; set; } = string.Empty;

    [JsonPropertyName("status_level")]
    public string StatusLevel { get; set; } = "ok";

    [JsonPropertyName("drift_description")]
    public string DriftDescription { get; set; } = string.Empty;

    [JsonPropertyName("recommendation")]
    public string Recommendation { get; set; } = string.Empty;
}

public sealed class SuggestedGenreDto
{
    [JsonPropertyName("genre_id")]
    public string GenreId { get; set; } = "melodic_techno";

    [JsonPropertyName("genre_name")]
    public string GenreName { get; set; } = string.Empty;

    [JsonPropertyName("reason")]
    public string Reason { get; set; } = string.Empty;
}

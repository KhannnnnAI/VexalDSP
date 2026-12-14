using System.Collections.Generic;
using System.Text.Json.Serialization;
using VexalDSP.Studio.Interop;

namespace VexalDSP.Studio.Models;

public enum DiagnosticSoloMode
{
    Full = 0,
    SoloSub150 = 1,
    KickSub30To120 = 2,
    HarshnessFocus = 3,
    MonoSum = 4,
    MidOnly = 5,
    SideOnly = 6,
}

public sealed class SpeakerEqBandDto
{
    [JsonPropertyName("type")]
    public string Type { get; set; } = "peaking";

    [JsonPropertyName("freq_hz")]
    public double FreqHz { get; set; } = 1000.0;

    [JsonPropertyName("q")]
    public double Q { get; set; } = 0.7071;

    [JsonPropertyName("gain_db")]
    public double GainDb { get; set; }

    public FfiSpeakerEqBand ToFfi()
    {
        int code = Type?.ToLowerInvariant() switch
        {
            "peaking" => 1,
            "low_shelf" => 2,
            "high_shelf" => 3,
            _ => 0,
        };
        return new FfiSpeakerEqBand
        {
            BandType = code,
            Pad = 0,
            FreqHz = FreqHz,
            Q = Q,
            GainDb = GainDb,
        };
    }
}

public sealed class ClubStagePresetDto
{
    [JsonPropertyName("id")]
    public string Id { get; set; } = string.Empty;

    [JsonPropertyName("category")]
    public string Category { get; set; } = "club"; // "studio", "stage", "club" or "custom"

    [JsonPropertyName("name")]
    public string Name { get; set; } = string.Empty;

    [JsonPropertyName("short_name")]
    public string ShortName { get; set; } = string.Empty;

    [JsonPropertyName("subtitle")]
    public string Subtitle { get; set; } = string.Empty;

    [JsonPropertyName("description")]
    public string Description { get; set; } = string.Empty;

    [JsonPropertyName("ir_file")]
    public string IrFile { get; set; } = string.Empty;

    [JsonPropertyName("rt60_sec")]
    public double Rt60Sec { get; set; } = 1.0;

    [JsonPropertyName("pre_delay_ms")]
    public double PreDelayMs { get; set; } = 12.0;

    [JsonPropertyName("wet_ratio")]
    public float WetRatio { get; set; } = 0.25f;

    [JsonPropertyName("crossfeed")]
    public float Crossfeed { get; set; } = 0.12f;

    [JsonPropertyName("distance_m")]
    public double DistanceM { get; set; } = 12.0;

    [JsonPropertyName("air_lpf_hz")]
    public double AirLpfHz { get; set; } = 22000.0;

    [JsonPropertyName("air_shelf_db")]
    public double AirShelfDb { get; set; }

    [JsonPropertyName("tone_trim_db")]
    public double ToneTrimDb { get; set; }

    [JsonPropertyName("ir_energy")]
    public double IrEnergy { get; set; } = 1.0;

    [JsonPropertyName("pa_limiter_enabled")]
    public bool PaLimiterEnabled { get; set; }

    [JsonPropertyName("pa_drive_db")]
    public float PaDriveDb { get; set; }

    [JsonPropertyName("pa_ceiling_db")]
    public float PaCeilingDb { get; set; } = -0.5f;

    [JsonPropertyName("makeup_gain_db")]
    public float MakeupGainDb { get; set; }

    [JsonPropertyName("ir_duration_sec")]
    public double IrDurationSec { get; set; }

    [JsonPropertyName("speaker_eq")]
    public List<SpeakerEqBandDto> SpeakerEq { get; set; } = new();

    [JsonIgnore]
    public bool IsCustom { get; set; }

    [JsonIgnore]
    public string? CustomIrFullPath { get; set; }

    [JsonIgnore]
    public bool IsStudioCategory => string.Equals(Category, "studio", System.StringComparison.OrdinalIgnoreCase);

    [JsonIgnore]
    public bool IsClubCategory => string.Equals(Category, "club", System.StringComparison.OrdinalIgnoreCase);

    [JsonIgnore]
    public bool IsStageCategory => string.Equals(Category, "stage", System.StringComparison.OrdinalIgnoreCase);

    [JsonIgnore]
    public string Rt60Badge => IsCustom ? "CUSTOM WAV" : $"RT60 {Rt60Sec:F2}s • {DistanceM:F0}m";

    /// <summary>Wet/dry blended power of the convolution stage for a given wet ratio (decorrelated approximation).</summary>
    public double BlendedPower(double wet)
    {
        double w = System.Math.Clamp(wet, 0.0, 1.0);
        double e = IrEnergy > 1e-6 ? IrEnergy : 1.0;
        return (1.0 - w) * (1.0 - w) + w * w * e;
    }
}

public sealed class ClubPresetsManifestDto
{
    [JsonPropertyName("schema_version")]
    public string SchemaVersion { get; set; } = "3.0";

    [JsonPropertyName("sample_rate")]
    public int SampleRate { get; set; } = 48000;

    [JsonPropertyName("presets")]
    public List<ClubStagePresetDto> Presets { get; set; } = new();
}

public sealed class LocalClubQcRequest
{
    [JsonPropertyName("original_path")]
    public string? OriginalPath { get; set; }

    [JsonPropertyName("upscaled_path")]
    public string? UpscaledPath { get; set; }

    [JsonPropertyName("mastered_path")]
    public string? MasteredPath { get; set; }

    [JsonPropertyName("benchmark_profile")]
    public string BenchmarkProfile { get; set; } = "club";

    [JsonPropertyName("save_json_path")]
    public string? SaveJsonPath { get; set; }
}

public sealed class LocalAutoFixQcRequest
{
    [JsonPropertyName("input_path")]
    public string InputPath { get; set; } = string.Empty;

    [JsonPropertyName("original_path")]
    public string? OriginalPath { get; set; }

    [JsonPropertyName("upscaled_path")]
    public string? UpscaledPath { get; set; }

    [JsonPropertyName("target_standard")]
    public string TargetStandard { get; set; } = "club";

    [JsonPropertyName("export_sr")]
    public int? ExportSr { get; set; } = 48000;

    [JsonPropertyName("export_subtype")]
    public string? ExportSubtype { get; set; } = "PCM_24";

    [JsonPropertyName("high_lpf_cutoff")]
    public double? HighLpfCutoff { get; set; }

    [JsonPropertyName("trim_silence")]
    public bool TrimSilence { get; set; } = true;
}

public sealed class LocalAutoFixQcResponse
{
    [JsonPropertyName("success")]
    public bool Success { get; set; }

    [JsonPropertyName("fixed_file_path")]
    public string? FixedFilePath { get; set; }

    [JsonPropertyName("fixed_filename")]
    public string? FixedFilename { get; set; }

    [JsonPropertyName("target_standard")]
    public string TargetStandard { get; set; } = "club";

    [JsonPropertyName("export_sr")]
    public int ExportSr { get; set; } = 48000;

    [JsonPropertyName("export_subtype")]
    public string ExportSubtype { get; set; } = "PCM_24";

    [JsonPropertyName("output_peaks")]
    public List<float> OutputPeaks { get; set; } = new();

    [JsonPropertyName("qc_report")]
    public ClubQcReportDto? QcReport { get; set; }
}

public sealed class DropLoopDto
{
    [JsonPropertyName("start_sec")]
    public double StartSec { get; set; }

    [JsonPropertyName("end_sec")]
    public double EndSec { get; set; } = 16.0;
}

public sealed class ClubTrackInfoDto
{
    [JsonPropertyName("sample_rate")]
    public int SampleRate { get; set; } = 48000;

    [JsonPropertyName("bit_depth")]
    public int BitDepth { get; set; } = 24;

    [JsonPropertyName("duration_sec")]
    public double DurationSec { get; set; }

    [JsonPropertyName("primary_slot")]
    public string PrimarySlot { get; set; } = "C";

    [JsonPropertyName("primary_file")]
    public string PrimaryFile { get; set; } = string.Empty;

    [JsonPropertyName("drop_loop")]
    public DropLoopDto? DropLoop { get; set; }
}

public sealed class LoudnessMatchingDto
{
    [JsonPropertyName("reference_lufs")]
    public double ReferenceLufs { get; set; } = -14.0;

    [JsonPropertyName("original_lufs")]
    public double? OriginalLufs { get; set; }

    [JsonPropertyName("upscaled_lufs")]
    public double? UpscaledLufs { get; set; }

    [JsonPropertyName("mastered_lufs")]
    public double? MasteredLufs { get; set; }

    [JsonPropertyName("gain_a_to_ref_db")]
    public double GainAToRefDb { get; set; }

    [JsonPropertyName("gain_b_to_ref_db")]
    public double GainBToRefDb { get; set; }

    [JsonPropertyName("gain_c_to_ref_db")]
    public double GainCToRefDb { get; set; }

    [JsonPropertyName("ab_compensation_gain_db")]
    public double AbCompensationGainDb { get; set; }

    [JsonPropertyName("true_peak_dbtp")]
    public double TruePeakDbtp { get; set; }

    [JsonPropertyName("phase_correlation_sub")]
    public double PhaseCorrelationSub { get; set; }
}

public sealed class ClubQcRowDto
{
    [JsonPropertyName("id")]
    public string Id { get; set; } = string.Empty;

    [JsonPropertyName("metric")]
    public string Metric { get; set; } = string.Empty;

    [JsonPropertyName("measured")]
    public string Measured { get; set; } = string.Empty;

    [JsonPropertyName("target")]
    public string Target { get; set; } = string.Empty;

    [JsonPropertyName("status")]
    public string Status { get; set; } = "PASS";

    [JsonIgnore]
    public bool IsPass => Status == "PASS";

    [JsonIgnore]
    public bool IsWarn => Status == "WARN";

    [JsonIgnore]
    public bool IsFail => Status == "FAIL";
}

public sealed class ClubQcWarningDto
{
    [JsonPropertyName("code")]
    public string Code { get; set; } = string.Empty;

    [JsonPropertyName("severity")]
    public string Severity { get; set; } = "warning";

    [JsonPropertyName("message")]
    public string Message { get; set; } = string.Empty;

    [JsonPropertyName("recommended_preset_id")]
    public string RecommendedPresetId { get; set; } = "club_floor";

    [JsonPropertyName("recommended_solo")]
    public string RecommendedSolo { get; set; } = "full";

    [JsonIgnore]
    public bool IsCritical => string.Equals(Severity, "critical", System.StringComparison.OrdinalIgnoreCase);
}

public sealed class ClubBenchmarkEvaluationDto
{
    [JsonPropertyName("verdict")]
    public string Verdict { get; set; } = "CLUB READY";

    [JsonPropertyName("score")]
    public int Score { get; set; } = 100;

    [JsonPropertyName("rows")]
    public List<ClubQcRowDto> Rows { get; set; } = new();

    [JsonPropertyName("warnings")]
    public List<ClubQcWarningDto> Warnings { get; set; } = new();
}

public sealed class ClubQcMetricsDetailDto
{
    [JsonPropertyName("evaluated_slot")]
    public string EvaluatedSlot { get; set; } = "C";

    [JsonPropertyName("integrated_lufs")]
    public double IntegratedLufs { get; set; }

    [JsonPropertyName("drop_short_term_lufs")]
    public double DropShortTermLufs { get; set; }

    [JsonPropertyName("true_peak_dbtp")]
    public double TruePeakDbtp { get; set; }

    [JsonPropertyName("crest_tp_vs_lufs_db")]
    public double CrestTpVsLufsDb { get; set; }

    [JsonPropertyName("drop_crest_factor_db")]
    public double DropCrestFactorDb { get; set; }

    [JsonPropertyName("phase_correlation_full")]
    public double PhaseCorrelationFull { get; set; }

    [JsonPropertyName("phase_correlation_sub")]
    public double PhaseCorrelationSub { get; set; }

    [JsonPropertyName("mono_sub_loss_db")]
    public double MonoSubLossDb { get; set; }

    [JsonPropertyName("ai_hf_ratio_db")]
    public double AiHfRatioDb { get; set; }

    [JsonPropertyName("ai_hf_delta_vs_orig_db")]
    public double? AiHfDeltaVsOrigDb { get; set; }

    [JsonPropertyName("ultrasonic_22k_dbfs")]
    public double Ultrasonic22kDbfs { get; set; }
}

public sealed class DualFileComparisonRowDto
{
    [JsonPropertyName("id")]
    public string Id { get; set; } = string.Empty;

    [JsonPropertyName("metric")]
    public string Metric { get; set; } = string.Empty;

    [JsonPropertyName("file1")]
    public string File1 { get; set; } = "—";

    [JsonPropertyName("file2")]
    public string File2 { get; set; } = "—";

    [JsonPropertyName("delta")]
    public string Delta { get; set; } = "—";
}

public sealed class ClubQcReportDto
{
    [JsonPropertyName("success")]
    public bool Success { get; set; } = true;

    [JsonPropertyName("schema_version")]
    public string SchemaVersion { get; set; } = "2.1";

    [JsonPropertyName("benchmark_profile")]
    public string BenchmarkProfile { get; set; } = "club";

    [JsonPropertyName("track_info")]
    public ClubTrackInfoDto TrackInfo { get; set; } = new();

    [JsonPropertyName("loudness_matching")]
    public LoudnessMatchingDto LoudnessMatching { get; set; } = new();

    [JsonPropertyName("file_1_slot")]
    public string File1Slot { get; set; } = "A";

    [JsonPropertyName("file_2_slot")]
    public string File2Slot { get; set; } = "C";

    [JsonPropertyName("file_1_label")]
    public string File1Label { get; set; } = "—";

    [JsonPropertyName("file_2_label")]
    public string File2Label { get; set; } = "—";

    [JsonPropertyName("file_1_header")]
    public string File1Header { get; set; } = "FILE A";

    [JsonPropertyName("file_2_header")]
    public string File2Header { get; set; } = "FILE C";

    [JsonPropertyName("comparison_rows")]
    public List<DualFileComparisonRowDto> ComparisonRows { get; set; } = new();

    [JsonPropertyName("qc_metrics")]
    public ClubQcMetricsDetailDto QcMetrics { get; set; } = new();

    [JsonPropertyName("evaluations")]
    public Dictionary<string, ClubBenchmarkEvaluationDto> Evaluations { get; set; } = new();

    [JsonPropertyName("verdict")]
    public string Verdict { get; set; } = "CLUB READY";

    [JsonPropertyName("score")]
    public int Score { get; set; } = 100;

    [JsonPropertyName("qc_rows")]
    public List<ClubQcRowDto> QcRows { get; set; } = new();

    [JsonPropertyName("qc_warnings")]
    public List<ClubQcWarningDto> QcWarnings { get; set; } = new();

    [JsonPropertyName("saved_json_path")]
    public string? SavedJsonPath { get; set; }
}

public sealed record BlindTestRoundResult(
    int RoundNumber,
    string SpeakerPresetName,
    string ChosenBlindLabel,
    string DisplayWinnerName,
    string TrueWinnerName,
    bool PreferredProcessed);

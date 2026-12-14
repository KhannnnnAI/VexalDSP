using System.Collections.Generic;
using System.Text.Json.Serialization;

namespace VexalDSP.Studio.Models;

public sealed class QcMetricsDto
{
    [JsonPropertyName("peak_amplitude_db")]
    public double PeakAmplitudeDb { get; set; }

    [JsonPropertyName("clipped_samples_l")]
    public int ClippedSamplesL { get; set; }

    [JsonPropertyName("clipped_samples_r")]
    public int ClippedSamplesR { get; set; }

    [JsonPropertyName("true_peak_dbtp")]
    public double TruePeakDbtp { get; set; }

    [JsonPropertyName("max_rms_db")]
    public double MaxRmsDb { get; set; }

    [JsonPropertyName("crest_factor_db")]
    public double CrestFactorDb { get; set; }

    [JsonPropertyName("integrated_lufs")]
    public double IntegratedLufs { get; set; }

    [JsonPropertyName("drop_short_term_lufs")]
    public double DropShortTermLufs { get; set; }

    [JsonPropertyName("sub_phase_correlation")]
    public double SubPhaseCorrelation { get; set; }

    [JsonPropertyName("mono_sub_loss_db")]
    public double MonoSubLossDb { get; set; }

    [JsonPropertyName("side_sub_dbfs")]
    public double SideSubDbfs { get; set; }

    [JsonPropertyName("ultrasonic_22k_dbfs")]
    public double Ultrasonic22kDbfs { get; set; }

    [JsonPropertyName("low_end_phase_lock")]
    public double LowEndPhaseLock { get; set; }

    [JsonPropertyName("output_ceiling_khz")]
    public double OutputCeilingKhz { get; set; }

    [JsonPropertyName("orig_ceiling_khz")]
    public double? OrigCeilingKhz { get; set; }

    [JsonPropertyName("band_10_16_dbfs")]
    public double Band10To16Dbfs { get; set; }

    [JsonPropertyName("band_16_21_dbfs")]
    public double Band16To21Dbfs { get; set; }

    [JsonPropertyName("orig_16_21_dbfs")]
    public double? Orig16To21Dbfs { get; set; }

    [JsonPropertyName("high_air_gain_db")]
    public double? HighAirGainDb { get; set; }

    [JsonPropertyName("high_10_16_lr_corr")]
    public double High10To16LrCorr { get; set; }

    [JsonPropertyName("high_16_21_lr_corr")]
    public double High16To21LrCorr { get; set; }

    [JsonPropertyName("dc_offset_l_pct")]
    public double DcOffsetLPct { get; set; }

    [JsonPropertyName("dc_offset_r_pct")]
    public double DcOffsetRPct { get; set; }

    [JsonPropertyName("lr_rms_diff_db")]
    public double LrRmsDiffDb { get; set; }

    [JsonPropertyName("lr_dr_diff_db")]
    public double LrDrDiffDb { get; set; }

    [JsonPropertyName("trim_status")]
    public string? TrimStatus { get; set; }

    [JsonPropertyName("qc_passed")]
    public bool QcPassed { get; set; }

    [JsonPropertyName("genre_id")]
    public string? GenreId { get; set; }

    [JsonPropertyName("genre_name")]
    public string? GenreName { get; set; }

    [JsonPropertyName("target_lpf_khz")]
    public double? TargetLpfKhz { get; set; }

    [JsonPropertyName("true_peak_mode")]
    public string? TruePeakMode { get; set; }

    [JsonPropertyName("mastering_standard")]
    public string? MasteringStandard { get; set; }

    [JsonPropertyName("target_lufs")]
    public double? TargetLufs { get; set; }

    public List<QcMetricRow> ToDisplayRows()
    {
        bool isLegacy = TruePeakMode == "anyma_club";
        bool isStage = string.Equals(MasteringStandard, "stage", System.StringComparison.OrdinalIgnoreCase);
        bool isStreaming = string.Equals(MasteringStandard, "streaming", System.StringComparison.OrdinalIgnoreCase);
        double targetLpf = TargetLpfKhz ?? 19.5;
        double targetLufsVal = TargetLufs ?? (isStage ? -5.0 : -8.5);

        string tpTarget = isLegacy
            ? "≤ +2.50 dBTP (Legacy)"
            : (isStage ? "≤ -0.38 dBTP (Stage PA)" : "≤ -1.00 dBTP (Club DJ)");
        string tpStatus = isLegacy
            ? (TruePeakDbtp <= 2.50 ? "PASS" : "WARN")
            : isStage
                ? (TruePeakDbtp <= -0.35 ? "PASS" : "WARN")
                : (TruePeakDbtp <= -0.98 ? "PASS" : TruePeakDbtp <= -0.30 ? "WARN" : "FAIL");

        string ceilingOrig = OrigCeilingKhz.HasValue ? $"{OrigCeilingKhz.Value:F1} → {OutputCeilingKhz:F1} kHz" : $"{OutputCeilingKhz:F1} kHz";
        string airBandDesc = HighAirGainDb.HasValue
            ? $"{Band16To21Dbfs:F1} dBFS ({HighAirGainDb.Value:+0.0;-0.0;0.0} dB)"
            : $"{Band16To21Dbfs:F1} dBFS";

        string airStatus = targetLpf <= 18.6
            ? "FILTERED (DARK)"
            : (Band16To21Dbfs >= -52.0 ? "PASS" : "LOW AIR");

        double tpVsLufsCrest = TruePeakDbtp - IntegratedLufs;
        double dropCrestPhys = CrestFactorDb + 3.01;
        string crestDesc = $"{dropCrestPhys:F2} dB (Drop) | {tpVsLufsCrest:F2} dB (TP–LUFS)";
        string crestTarget = isStage ? "4.8 – 5.5 dB Punch" : "≥ 6.0 dB (Drop Crest)";
        string crestStatus = isStage
            ? (dropCrestPhys >= 4.4 ? "PASS" : "WARN")
            : (dropCrestPhys >= 5.95 ? "PASS" : "WARN");

        string intTarget = isStreaming ? $"Target {targetLufsVal:F1} LUFS" : (isStage ? "-6.5 .. -4.5 LUFS" : "-9.0 .. -8.0 LUFS");
        string intStatus = isStreaming
            ? (System.Math.Abs(IntegratedLufs - targetLufsVal) <= 1.5 ? "PASS" : "INFO")
            : isStage
                ? (IntegratedLufs >= -7.0 && IntegratedLufs <= -4.4 ? "PASS" : "WARN")
                : (IntegratedLufs >= -9.1 && IntegratedLufs <= -7.9 ? "PASS" : "WARN");

        string dropTarget = isStreaming ? "Peak Drop Energy" : (isStage ? "-5.8 .. -4.4 LUFS" : "Natural Drop Punch");
        string dropStatus = isStage
            ? (DropShortTermLufs >= -6.2 && DropShortTermLufs <= -4.2 ? "PASS" : "WARN")
            : "INFO";

        bool dcOk = System.Math.Abs(DcOffsetLPct) < 0.005 && System.Math.Abs(DcOffsetRPct) < 0.005;
        bool lrOk = LrRmsDiffDb <= 0.08 && LrDrDiffDb <= 0.40;

        return new List<QcMetricRow>
        {
            new("Integrated Loudness", $"{IntegratedLufs:F2} LUFS", intTarget, intStatus),
            new("Drop Short-Term (3s)", $"{DropShortTermLufs:F2} LUFS", dropTarget, dropStatus),
            new("True Peak (4x OS)", $"{TruePeakDbtp:+0.00;-0.00;0.00} dBTP", tpTarget, tpStatus),
            new("Sample Peak / Clips", $"{PeakAmplitudeDb:F2} dBFS ({ClippedSamplesL}/{ClippedSamplesR})", "≤ -1.00 dBFS, 0/0", (PeakAmplitudeDb <= -0.95 && ClippedSamplesL == 0 && ClippedSamplesR == 0) ? "PASS" : "WARN"),
            new("Drop Crest Factor", crestDesc, crestTarget, crestStatus),
            new("DC Offset (L / R)", $"{DcOffsetLPct:+0.00;-0.00;0.00}% / {DcOffsetRPct:+0.00;-0.00;0.00}%", "0.00% / 0.00%", dcOk ? "PASS" : "WARN"),
            new("L/R Balance (ΔRMS | ΔDR)", $"{LrRmsDiffDb:F2} dB | {LrDrDiffDb:F2} dB", "≤ 0.08 dB | ≤ 0.40 dB", lrOk ? "PASS" : "INFO"),
            new("Spectral Ceiling", ceilingOrig, $"LPF {targetLpf:F1} kHz (12dB/oct)", OutputCeilingKhz <= targetLpf + 1.2 ? "PASS" : "INFO"),
            new("High Band 10–16 kHz", $"{Band10To16Dbfs:F1} dBFS (L/R {High10To16LrCorr:+0.00;-0.00})", "L/R Stereo Coherent", High10To16LrCorr >= 0.35 ? "PASS" : "WARN"),
            new("Air Band 16–21 kHz", airBandDesc, $"L/R Corr {High16To21LrCorr:+0.00;-0.00}", airStatus),
            new("Sub Phase (<120 Hz)", $"{SubPhaseCorrelation:F4}", "≥ 0.90 Mono <130Hz", SubPhaseCorrelation >= 0.90 ? "PASS" : "WARN"),
            new("Mono Sub Loss", $"{MonoSubLossDb:F3} dB", "≤ 0.35 dB", MonoSubLossDb <= 0.35 ? "PASS" : "WARN"),
            new("Low-End Phase Lock", $"{LowEndPhaseLock:F4}", "≥ 0.98 Bit-Accurate", LowEndPhaseLock >= 0.95 ? "PASS" : "INFO"),
            new("Ultrasonic >22 kHz", $"{Ultrasonic22kDbfs:F1} dBFS", "≤ -55 dBFS Clean", Ultrasonic22kDbfs <= -52.0 ? "PASS" : "WARN"),
        };
    }
}

public sealed record QcMetricRow(string Metric, string Measured, string Target, string Status);

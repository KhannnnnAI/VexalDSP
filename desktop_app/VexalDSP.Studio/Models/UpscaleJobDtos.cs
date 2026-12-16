using System.Collections.Generic;
using System.Text.Json.Serialization;

namespace VexalDSP.Studio.Models;

public sealed class HealthStatusDto
{
    [JsonPropertyName("status")]
    public string Status { get; set; } = "offline";

    [JsonPropertyName("cuda_available")]
    public bool CudaAvailable { get; set; }

    [JsonPropertyName("device_name")]
    public string DeviceName { get; set; } = "CPU";

    [JsonPropertyName("igpu_available")]
    public bool IgpuAvailable { get; set; }

    [JsonPropertyName("igpu_name")]
    public string? IgpuName { get; set; }

    [JsonPropertyName("igpu_status")]
    public string IgpuStatus { get; set; } = "unknown";

    [JsonPropertyName("igpu_mode")]
    public string IgpuMode { get; set; } = "unknown";

    [JsonPropertyName("igpu_reason")]
    public string IgpuReason { get; set; } = string.Empty;

    [JsonPropertyName("display_summary")]
    public string DisplaySummary { get; set; } = string.Empty;

    [JsonPropertyName("circuit_open")]
    public bool CircuitOpen { get; set; }

    [JsonPropertyName("hybrid_default")]
    public bool HybridDefault { get; set; }

    [JsonPropertyName("vram_allocated_mb")]
    public double VramAllocatedMb { get; set; }

    [JsonPropertyName("vram_reserved_mb")]
    public double VramReservedMb { get; set; }

    [JsonPropertyName("vram_total_mb")]
    public double VramTotalMb { get; set; }

    [JsonPropertyName("rust_dsp_available")]
    public bool RustDspAvailable { get; set; } = true;

    [JsonPropertyName("rust_engine_info")]
    public string RustEngineInfo { get; set; } = string.Empty;
}

public sealed class ClearVramResponse
{
    [JsonPropertyName("success")]
    public bool Success { get; set; }

    [JsonPropertyName("vram_allocated_mb")]
    public double VramAllocatedMb { get; set; }

    [JsonPropertyName("vram_reserved_mb")]
    public double VramReservedMb { get; set; }
}

public sealed class LocalInspectRequest
{
    [JsonPropertyName("file_path")]
    public string FilePath { get; set; } = string.Empty;
}

public sealed class LocalUpscaleRequest
{
    [JsonPropertyName("file_path")]
    public string FilePath { get; set; } = string.Empty;

    [JsonPropertyName("model_name")]
    public string ModelName { get; set; } = "basic";

    [JsonPropertyName("guidance_scale")]
    public double GuidanceScale { get; set; } = 2.1;

    [JsonPropertyName("ddim_steps")]
    public int DdimSteps { get; set; } = 30;

    [JsonPropertyName("enable_edm")]
    public bool EnableEdm { get; set; } = true;

    [JsonPropertyName("target_lufs")]
    public double TargetLufs { get; set; } = -8.5;

    [JsonPropertyName("crossover_freq")]
    public double CrossoverFreq { get; set; } = 10000.0;

    [JsonPropertyName("auto_crossover")]
    public bool AutoCrossover { get; set; } = true;

    [JsonPropertyName("enable_tempo_sync")]
    public bool EnableTempoSync { get; set; } = true;

    [JsonPropertyName("target_bpm")]
    public string TargetBpm { get; set; } = string.Empty;

    [JsonPropertyName("hybrid_dual_gpu")]
    public bool HybridDualGpu { get; set; } = true;

    [JsonPropertyName("chunk_batch_size")]
    public int ChunkBatchSize { get; set; } = 6;

    [JsonPropertyName("sampler_type")]
    public string SamplerType { get; set; } = "ddim";

    [JsonPropertyName("vocoder_precision")]
    public string VocoderPrecision { get; set; } = "fp16_hybrid";

    [JsonPropertyName("genre_profile")]
    public string GenreProfile { get; set; } = "melodic_techno";

    [JsonPropertyName("high_lpf_cutoff")]
    public double? HighLpfCutoff { get; set; }

    [JsonPropertyName("mastering_standard")]
    public string? MasteringStandard { get; set; }

    [JsonPropertyName("export_sr")]
    public int ExportSr { get; set; } = 48000;

    [JsonPropertyName("export_subtype")]
    public string ExportSubtype { get; set; } = "PCM_24";

    [JsonPropertyName("trim_silence")]
    public bool TrimSilence { get; set; } = true;

    [JsonPropertyName("job_id")]
    public string JobId { get; set; } = string.Empty;
}

public sealed class LocalUpscaleResponse
{
    [JsonPropertyName("success")]
    public bool Success { get; set; }

    [JsonPropertyName("job_id")]
    public string JobId { get; set; } = string.Empty;

    [JsonPropertyName("sr_file_path")]
    public string? SrFilePath { get; set; }

    [JsonPropertyName("sr_filename")]
    public string? SrFilename { get; set; }

    [JsonPropertyName("master_file_path")]
    public string? MasterFilePath { get; set; }

    [JsonPropertyName("master_filename")]
    public string? MasterFilename { get; set; }

    [JsonPropertyName("has_master")]
    public bool HasMaster { get; set; }

    [JsonPropertyName("qc_metrics")]
    public QcMetricsDto? QcMetrics { get; set; }

    [JsonPropertyName("qc_markdown")]
    public string QcMarkdown { get; set; } = string.Empty;

    [JsonPropertyName("output_peaks")]
    public List<float> OutputPeaks { get; set; } = new();

    [JsonPropertyName("orig_integrated_lufs")]
    public double? OrigIntegratedLufs { get; set; }

    [JsonPropertyName("sr_integrated_lufs")]
    public double? SrIntegratedLufs { get; set; }

    [JsonPropertyName("master_integrated_lufs")]
    public double? MasterIntegratedLufs { get; set; }
}

public sealed class LocalMasterRequest
{
    [JsonPropertyName("orig_path")]
    public string OrigPath { get; set; } = string.Empty;

    [JsonPropertyName("sr_path")]
    public string SrPath { get; set; } = string.Empty;

    [JsonPropertyName("crossover_freq")]
    public double CrossoverFreq { get; set; } = 14300.0;

    [JsonPropertyName("target_lufs")]
    public double TargetLufs { get; set; } = -8.5;

    [JsonPropertyName("enable_limiting")]
    public bool EnableLimiting { get; set; } = true;

    [JsonPropertyName("genre_profile")]
    public string GenreProfile { get; set; } = "melodic_techno";

    [JsonPropertyName("high_lpf_cutoff")]
    public double? HighLpfCutoff { get; set; }

    [JsonPropertyName("mastering_standard")]
    public string? MasteringStandard { get; set; }

    [JsonPropertyName("export_sr")]
    public int ExportSr { get; set; } = 48000;

    [JsonPropertyName("export_subtype")]
    public string ExportSubtype { get; set; } = "PCM_24";

    [JsonPropertyName("trim_silence")]
    public bool TrimSilence { get; set; } = true;
}

public sealed class LocalMasterResponse
{
    [JsonPropertyName("success")]
    public bool Success { get; set; }

    [JsonPropertyName("master_file_path")]
    public string? MasterFilePath { get; set; }

    [JsonPropertyName("master_filename")]
    public string? MasterFilename { get; set; }

    [JsonPropertyName("qc_metrics")]
    public QcMetricsDto? QcMetrics { get; set; }

    [JsonPropertyName("qc_markdown")]
    public string QcMarkdown { get; set; } = string.Empty;

    [JsonPropertyName("output_peaks")]
    public List<float> OutputPeaks { get; set; } = new();

    [JsonPropertyName("orig_integrated_lufs")]
    public double? OrigIntegratedLufs { get; set; }

    [JsonPropertyName("sr_integrated_lufs")]
    public double? SrIntegratedLufs { get; set; }

    [JsonPropertyName("master_integrated_lufs")]
    public double? MasterIntegratedLufs { get; set; }
}

public sealed class LocalHybridInspectRequest
{
    [JsonPropertyName("hq_path")]
    public string HqPath { get; set; } = string.Empty;

    [JsonPropertyName("visual_path")]
    public string VisualPath { get; set; } = string.Empty;

    [JsonPropertyName("target_bpm")]
    public string TargetBpm { get; set; } = string.Empty;
}

public sealed class LocalHybridRequest
{
    [JsonPropertyName("hq_path")]
    public string HqPath { get; set; } = string.Empty;

    [JsonPropertyName("visual_path")]
    public string VisualPath { get; set; } = string.Empty;

    [JsonPropertyName("model_name")]
    public string ModelName { get; set; } = "basic";

    [JsonPropertyName("guidance_scale")]
    public double GuidanceScale { get; set; } = 2.1;

    [JsonPropertyName("ddim_steps")]
    public int DdimSteps { get; set; } = 30;

    [JsonPropertyName("sfx_sensitivity")]
    public double SfxSensitivity { get; set; } = 0.65;

    [JsonPropertyName("sfx_gain_db")]
    public double SfxGainDb { get; set; } = 0.0;

    [JsonPropertyName("unmask_depth")]
    public double UnmaskDepth { get; set; } = 0.18;

    [JsonPropertyName("sub_policy")]
    public string SubPolicy { get; set; } = "smart_breakdown";

    [JsonPropertyName("upscale_hq_if_lossy")]
    public bool UpscaleHqIfLossy { get; set; } = true;

    [JsonPropertyName("enable_tempo_sync")]
    public bool EnableTempoSync { get; set; } = true;

    [JsonPropertyName("target_bpm")]
    public string TargetBpm { get; set; } = string.Empty;

    [JsonPropertyName("enable_edm")]
    public bool EnableEdm { get; set; } = true;

    [JsonPropertyName("target_lufs")]
    public double TargetLufs { get; set; } = -8.5;

    [JsonPropertyName("genre_profile")]
    public string GenreProfile { get; set; } = "melodic_techno";

    [JsonPropertyName("high_lpf_cutoff")]
    public double? HighLpfCutoff { get; set; }

    [JsonPropertyName("mastering_standard")]
    public string? MasteringStandard { get; set; }

    [JsonPropertyName("export_sr")]
    public int ExportSr { get; set; } = 48000;

    [JsonPropertyName("export_subtype")]
    public string ExportSubtype { get; set; } = "PCM_24";

    [JsonPropertyName("trim_silence")]
    public bool TrimSilence { get; set; } = true;

    [JsonPropertyName("job_id")]
    public string JobId { get; set; } = string.Empty;
}

public sealed class LocalHybridResponse
{
    [JsonPropertyName("success")]
    public bool Success { get; set; }

    [JsonPropertyName("job_id")]
    public string JobId { get; set; } = string.Empty;

    [JsonPropertyName("stem_sfx_path")]
    public string? StemSfxPath { get; set; }

    [JsonPropertyName("hybrid_sr_path")]
    public string? HybridSrPath { get; set; }

    [JsonPropertyName("master_file_path")]
    public string? MasterFilePath { get; set; }

    [JsonPropertyName("video_master_path")]
    public string? VideoMasterPath { get; set; }

    [JsonPropertyName("qc_metrics")]
    public QcMetricsDto? QcMetrics { get; set; }

    [JsonPropertyName("qc_markdown")]
    public string QcMarkdown { get; set; } = string.Empty;

    [JsonPropertyName("fusion_diagnostics")]
    public Dictionary<string, object>? FusionDiagnostics { get; set; }
}

public sealed class ProgressTelemetryDto
{
    [JsonPropertyName("found")]
    public bool Found { get; set; }

    [JsonPropertyName("job_id")]
    public string JobId { get; set; } = string.Empty;

    [JsonPropertyName("status")]
    public string Status { get; set; } = "pending";

    [JsonPropertyName("stage")]
    public string Stage { get; set; } = string.Empty;

    [JsonPropertyName("overall_pct")]
    public double OverallPct { get; set; }

    [JsonPropertyName("ddim_step")]
    public int DdimStep { get; set; }

    [JsonPropertyName("ddim_total")]
    public int DdimTotal { get; set; }

    [JsonPropertyName("ddim_pct")]
    public double DdimPct { get; set; }

    [JsonPropertyName("chunk_idx")]
    public int ChunkIdx { get; set; }

    [JsonPropertyName("chunk_total")]
    public int ChunkTotal { get; set; }

    [JsonPropertyName("steps_per_sec")]
    public double StepsPerSec { get; set; }

    [JsonPropertyName("eta_sec")]
    public double? EtaSec { get; set; }

    [JsonPropertyName("elapsed_sec")]
    public double ElapsedSec { get; set; }

    [JsonPropertyName("error")]
    public string? Error { get; set; }

    [JsonPropertyName("hybrid_active")]
    public bool HybridActive { get; set; }

    [JsonPropertyName("igpu_name")]
    public string? IgpuName { get; set; }

    [JsonPropertyName("dgpu_chunks")]
    public int DgpuChunks { get; set; }

    [JsonPropertyName("igpu_chunks")]
    public int IgpuChunks { get; set; }

    [JsonPropertyName("active_batch_size")]
    public int ActiveBatchSize { get; set; }

    [JsonPropertyName("vram_allocated_mb")]
    public double VramAllocatedMb { get; set; }

    [JsonPropertyName("vram_reserved_mb")]
    public double VramReservedMb { get; set; }
}

using System;
using System.Collections.Generic;
using System.Text.Json.Serialization;

namespace VexalDSP.Studio.Models;

/// <summary>
/// Real-time stem channel identifiers matching canonical display order (Vocals, Drums, Bass, Other, Guitar, Piano).
/// </summary>
public enum StemKind
{
    Vocals = 0,
    Drums = 1,
    Bass = 2,
    Other = 3,
    Guitar = 4,
    Piano = 5,
}

public sealed class UvrModelInventoryItem
{
    [JsonPropertyName("id")] public string Id { get; set; } = string.Empty;
    [JsonPropertyName("name")] public string Name { get; set; } = string.Empty;
    [JsonPropertyName("arch")] public string Arch { get; set; } = string.Empty;
    [JsonPropertyName("path")] public string Path { get; set; } = string.Empty;
    [JsonPropertyName("size_mb")] public double SizeMb { get; set; }
    [JsonPropertyName("stems")] public List<string> Stems { get; set; } = new();
    [JsonPropertyName("available")] public bool Available { get; set; }
}

public sealed class StemModelsResponse
{
    [JsonPropertyName("uvr_root")] public string UvrRoot { get; set; } = string.Empty;
    [JsonPropertyName("cuda_available")] public bool CudaAvailable { get; set; }
    [JsonPropertyName("onnx_cuda")] public bool OnnxCuda { get; set; }
    [JsonPropertyName("device_name")] public string DeviceName { get; set; } = string.Empty;
    [JsonPropertyName("models")] public List<UvrModelInventoryItem> Models { get; set; } = new();
    [JsonPropertyName("presets")] public List<StemPresetInfo> Presets { get; set; } = new();
}

public sealed class StemPresetInfo
{
    [JsonPropertyName("id")] public string Id { get; set; } = string.Empty;
    [JsonPropertyName("name")] public string Name { get; set; } = string.Empty;
    [JsonPropertyName("description")] public string Description { get; set; } = string.Empty;
    [JsonPropertyName("stems")] public List<string> Stems { get; set; } = new();
    [JsonPropertyName("available")] public bool Available { get; set; }
}

public sealed class LocalStemSeparateRequest
{
    [JsonPropertyName("file_path")] public string FilePath { get; set; } = string.Empty;
    [JsonPropertyName("preset")] public string Preset { get; set; } = "fast_4stem";
    [JsonPropertyName("job_id")] public string JobId { get; set; } = string.Empty;
    [JsonPropertyName("progressive")] public bool Progressive { get; set; } = true;
    [JsonPropertyName("chunk_sec")] public double ChunkSec { get; set; } = 10.0;
    [JsonPropertyName("use_residual")] public bool UseResidual { get; set; } = true;
    [JsonPropertyName("post_denoise")] public bool PostDenoise { get; set; }
    [JsonPropertyName("shifts")] public int Shifts { get; set; } = 1;
}

public sealed class StemFileInfo
{
    [JsonPropertyName("id")] public string Id { get; set; } = string.Empty;
    [JsonPropertyName("name")] public string Name { get; set; } = string.Empty;
    [JsonPropertyName("path")] public string Path { get; set; } = string.Empty;
    [JsonPropertyName("peak_db")] public double PeakDb { get; set; }
    [JsonPropertyName("rms_db")] public double RmsDb { get; set; }
    [JsonPropertyName("peaks")] public List<float>? Peaks { get; set; }
}

public sealed class StemSeparationResponse
{
    [JsonPropertyName("job_id")] public string JobId { get; set; } = string.Empty;
    [JsonPropertyName("session_dir")] public string SessionDir { get; set; } = string.Empty;
    [JsonPropertyName("source_path")] public string SourcePath { get; set; } = string.Empty;
    [JsonPropertyName("preset")] public string Preset { get; set; } = string.Empty;
    [JsonPropertyName("sample_rate")] public int SampleRate { get; set; } = 48000;
    [JsonPropertyName("duration_sec")] public double DurationSec { get; set; }
    [JsonPropertyName("bpm")] public double Bpm { get; set; }
    [JsonPropertyName("elapsed_sec")] public double ElapsedSec { get; set; }
    [JsonPropertyName("stems")] public List<StemFileInfo> Stems { get; set; } = new();
    [JsonPropertyName("residual_path")] public string? ResidualPath { get; set; }
}

public sealed class StemChunkProgressEvent
{
    [JsonPropertyName("type")] public string Type { get; set; } = string.Empty;
    [JsonPropertyName("job_id")] public string JobId { get; set; } = string.Empty;
    [JsonPropertyName("progress")] public double Progress { get; set; }
    [JsonPropertyName("stage")] public string Stage { get; set; } = string.Empty;
    [JsonPropertyName("message")] public string Message { get; set; } = string.Empty;
    [JsonPropertyName("chunk_index")] public int ChunkIndex { get; set; }
    [JsonPropertyName("total_chunks")] public int TotalChunks { get; set; }
    [JsonPropertyName("ready_duration_sec")] public double ReadyDurationSec { get; set; }
    [JsonPropertyName("total_duration_sec")] public double TotalDurationSec { get; set; }
    [JsonPropertyName("sample_rate")] public int SampleRate { get; set; }
    [JsonPropertyName("chunk_stems")] public Dictionary<string, string>? ChunkStems { get; set; }
    [JsonPropertyName("chunk_residual")] public string? ChunkResidual { get; set; }
    [JsonPropertyName("result")] public StemSeparationResponse? Result { get; set; }
    [JsonPropertyName("error")] public string? Error { get; set; }
}

public sealed class DetectSlicesRequest
{
    [JsonPropertyName("stem_path")] public string StemPath { get; set; } = string.Empty;
    [JsonPropertyName("mode")] public string Mode { get; set; } = "transients"; // "transients" | "bars"
    [JsonPropertyName("sensitivity")] public double Sensitivity { get; set; } = 0.55;
    [JsonPropertyName("min_slice_ms")] public double MinSliceMs { get; set; } = 120.0;
    [JsonPropertyName("max_slices")] public int MaxSlices { get; set; } = 32;
    [JsonPropertyName("bpm")] public double Bpm { get; set; }
    [JsonPropertyName("bars_per_slice")] public int BarsPerSlice { get; set; } = 4;
    [JsonPropertyName("start_sec")] public double StartSec { get; set; }
    [JsonPropertyName("end_sec")] public double EndSec { get; set; }
}

public sealed class DetectedSampleSlice
{
    [JsonPropertyName("index")] public int Index { get; set; }
    [JsonPropertyName("label")] public string Label { get; set; } = string.Empty;
    [JsonPropertyName("start_sec")] public double StartSec { get; set; }
    [JsonPropertyName("end_sec")] public double EndSec { get; set; }
    [JsonPropertyName("duration_ms")] public double DurationMs { get; set; }
    [JsonPropertyName("peak_db")] public double PeakDb { get; set; }
    [JsonPropertyName("rms_db")] public double RmsDb { get; set; }
}

public sealed class DetectSlicesResponse
{
    [JsonPropertyName("stem_path")] public string StemPath { get; set; } = string.Empty;
    [JsonPropertyName("duration_sec")] public double DurationSec { get; set; }
    [JsonPropertyName("bpm")] public double Bpm { get; set; }
    [JsonPropertyName("slices")] public List<DetectedSampleSlice> Slices { get; set; } = new();
}

public sealed class ExportSamplesRequest
{
    [JsonPropertyName("source_name")] public string SourceName { get; set; } = "Track";
    [JsonPropertyName("stem_label")] public string StemLabel { get; set; } = "Drums";
    [JsonPropertyName("stem_paths")] public List<string> StemPaths { get; set; } = new();
    [JsonPropertyName("stem_gains_db")] public List<double>? StemGainsDb { get; set; }
    [JsonPropertyName("residual_path")] public string? ResidualPath { get; set; }
    [JsonPropertyName("residual_gain")] public double ResidualGain { get; set; }
    [JsonPropertyName("slices")] public List<DetectedSampleSlice> Slices { get; set; } = new();
    [JsonPropertyName("output_dir")] public string? OutputDir { get; set; }
    [JsonPropertyName("format")] public string Format { get; set; } = "wav24"; // wav24 | wav32f | flac
    [JsonPropertyName("fade_ms")] public double FadeMs { get; set; } = 3.0;
    [JsonPropertyName("normalize_peak_db")] public double? NormalizePeakDb { get; set; }
    [JsonPropertyName("bpm")] public double Bpm { get; set; }
}

public sealed class ExportSamplesResponse
{
    [JsonPropertyName("output_dir")] public string OutputDir { get; set; } = string.Empty;
    [JsonPropertyName("exported_files")] public List<string> ExportedFiles { get; set; } = new();
    [JsonPropertyName("count")] public int Count { get; set; }
}

public sealed class LiveStemStatusSnapshot
{
    public bool IsConnected { get; init; }
    public bool IsActive { get; init; }
    public string Mode { get; init; } = "2stem_mdx";
    public double LatencyMs { get; init; }
    public double InferenceMs { get; init; }
    public float[] StemPeaks { get; init; } = new float[4];
    public string? Error { get; init; }
}

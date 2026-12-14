using System.Collections.Generic;
using System.Text.Json.Serialization;
using CommunityToolkit.Mvvm.ComponentModel;

namespace VexalDSP.Studio.Models;

public sealed class GenreProfilesResponse
{
    [JsonPropertyName("success")]
    public bool Success { get; set; }

    [JsonPropertyName("default_genre")]
    public string DefaultGenre { get; set; } = "melodic_techno";

    [JsonPropertyName("profiles")]
    public List<GenreProfileDto> Profiles { get; set; } = new();
}

public sealed class GenreProfileDto
{
    [JsonPropertyName("id")]
    public string Id { get; set; } = "melodic_techno";

    [JsonPropertyName("name")]
    public string Name { get; set; } = string.Empty;

    [JsonPropertyName("short_name")]
    public string ShortName { get; set; } = string.Empty;

    [JsonPropertyName("badge")]
    public string Badge { get; set; } = string.Empty;

    [JsonPropertyName("tagline")]
    public string Tagline { get; set; } = string.Empty;

    [JsonPropertyName("description")]
    public string Description { get; set; } = string.Empty;

    [JsonPropertyName("high_lpf_cutoff")]
    public double HighLpfCutoff { get; set; } = 19800.0;

    [JsonPropertyName("air_slope_db")]
    public double AirSlopeDb { get; set; } = -5.0;

    [JsonPropertyName("deharsh_db")]
    public double DeharshDb { get; set; } = -1.6;

    [JsonPropertyName("transient_boost")]
    public double TransientBoost { get; set; } = 0.18;

    [JsonPropertyName("mid_hpf")]
    public double MidHpf { get; set; } = 30.0;

    [JsonPropertyName("side_hpf")]
    public double SideHpf { get; set; } = 120.0;

    [JsonPropertyName("target_lufs")]
    public double TargetLufs { get; set; } = -6.2;

    [JsonPropertyName("true_peak_mode")]
    public string TruePeakMode { get; set; } = "strict_true_peak";

    [JsonPropertyName("mastering_standard")]
    public string MasteringStandard { get; set; } = "club";

    [JsonPropertyName("guidance_scale")]
    public double GuidanceScale { get; set; } = 2.1;

    [JsonPropertyName("ddim_steps")]
    public int DdimSteps { get; set; } = 30;

    [JsonPropertyName("model_name")]
    public string ModelName { get; set; } = "basic";

    [JsonPropertyName("max_input_cutoff_hz")]
    public double MaxInputCutoffHz { get; set; } = 15200.0;

    [JsonPropertyName("accent")]
    public string Accent { get; set; } = "cyan";

    [JsonIgnore]
    public double HighLpfKhz => System.Math.Round(HighLpfCutoff / 1000.0, 1);

    [JsonIgnore]
    public string TpModeLabel => TruePeakMode == "anyma_club"
        ? "Legacy ≤ +2.5 dBTP"
        : (MasteringStandard == "stage" ? "Stage ≤ -0.35 dBTP" : "Club/PA ≤ -0.50 dBTP");

    [JsonIgnore]
    public string DspTelemetrySummary =>
        $"LPF {HighLpfKhz:F1} kHz  •  Air {AirSlopeDb:F1} dB  •  De-Harsh {DeharshDb:F1} dB  •  Sub Mono {SideHpf:F0} Hz  •  {TpModeLabel}";
}

public sealed partial class GenreCardItem : ObservableObject
{
    public GenreProfileDto Profile { get; }

    [ObservableProperty]
    private bool _isSelected;

    public GenreCardItem(GenreProfileDto profile, bool isSelected = false)
    {
        Profile = profile;
        _isSelected = isSelected;
    }

    public string Id => Profile.Id;
    public string ShortName => Profile.ShortName;
    public string Badge => Profile.Badge;
    public string Tagline => Profile.Tagline;
    public string LufsLabel => $"{Profile.TargetLufs:F1} LUFS";
    public string LpfLabel => $"{Profile.HighLpfKhz:F1} kHz";
}

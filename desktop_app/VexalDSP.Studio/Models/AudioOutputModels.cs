namespace VexalDSP.Studio.Models;

public enum AudioDriverMode
{
    WasapiShared = 0,
    WasapiExclusive = 1,
    Asio = 2,
}

public sealed record AudioOutputDeviceInfo(
    string Id,
    string Name,
    string DriverKind,
    bool IsDefault,
    int Channels = 2)
{
    public string DisplayName => IsDefault ? $"★ {Name} (Mặc định)" : Name;
    public override string ToString() => DisplayName;
}

public sealed record AudioChannelPairOption(
    int ChannelOffset,
    string Label)
{
    public override string ToString() => Label;
}

public sealed class AudioOutputRoutingConfig
{
    public AudioDriverMode DriverMode { get; set; } = AudioDriverMode.WasapiShared;

    /// <summary>Empty string means Windows Default Multimedia Render Endpoint (for WASAPI).</summary>
    public string MasterDeviceId { get; set; } = string.Empty;
    public string MasterDeviceName { get; set; } = "Default Audio Device";

    /// <summary>ASIO driver name when DriverMode == Asio.</summary>
    public string AsioDriverName { get; set; } = string.Empty;

    /// <summary>0-based channel offset for multi-channel ASIO interfaces (0 = Out 1–2, 2 = Out 3–4, ...).</summary>
    public int AsioChannelOffset { get; set; }

    /// <summary>Output buffer latency in milliseconds (10, 15, 25, 40, 60, 100).</summary>
    public int LatencyMs { get; set; } = 25;

    /// <summary>Master output stereo-to-mono fold toggle (DJ Master Mono switch).</summary>
    public bool MasterMono { get; set; }

    // Secondary / Booth / Headphones Dual-Output (Rekordbox "PC Master Out / Booth" style)
    public bool SecondaryEnabled { get; set; }
    public string SecondaryDeviceId { get; set; } = string.Empty;
    public string SecondaryDeviceName { get; set; } = string.Empty;
    public float SecondaryVolume { get; set; } = 0.85f;
    public bool SecondaryMono { get; set; }

    /// <summary>When true, Secondary output (Headphones/Cue) taps clean signal BEFORE Club/Stage Speaker Sim!</summary>
    public bool SecondaryBypassClubSim { get; set; } = true;

    public AudioOutputRoutingConfig Clone() => new()
    {
        DriverMode = DriverMode,
        MasterDeviceId = MasterDeviceId,
        MasterDeviceName = MasterDeviceName,
        AsioDriverName = AsioDriverName,
        AsioChannelOffset = AsioChannelOffset,
        LatencyMs = LatencyMs,
        MasterMono = MasterMono,
        SecondaryEnabled = SecondaryEnabled,
        SecondaryDeviceId = SecondaryDeviceId,
        SecondaryDeviceName = SecondaryDeviceName,
        SecondaryVolume = SecondaryVolume,
        SecondaryMono = SecondaryMono,
        SecondaryBypassClubSim = SecondaryBypassClubSim,
    };
}

using System;
using System.Collections.Generic;
using VexalDSP.Studio.Models;
using NAudio.CoreAudioApi;
using NAudio.Wave;

namespace VexalDSP.Studio.Services;

/// <summary>
/// Enumerates active Windows WASAPI Render endpoints (speakers, headphones, USB DACs, DJ controllers)
/// and installed ASIO drivers for DJ-style Master + Booth/Headphone audio routing.
/// </summary>
public static class AudioDeviceEnumeratorService
{
    public static List<AudioOutputDeviceInfo> GetWasapiRenderDevices()
    {
        var result = new List<AudioOutputDeviceInfo>();
        try
        {
            using var enumerator = new MMDeviceEnumerator();
            string defaultId = string.Empty;
            string defaultFriendly = "Windows Default";
            try
            {
                using var def = enumerator.GetDefaultAudioEndpoint(DataFlow.Render, Role.Multimedia);
                defaultId = def.ID;
                defaultFriendly = def.FriendlyName;
            }
            catch
            {
                // No default device currently active
            }

            result.Add(new AudioOutputDeviceInfo(
                Id: string.Empty,
                Name: $"System Default ({ShortenDeviceName(defaultFriendly)})",
                DriverKind: "WASAPI",
                IsDefault: true,
                Channels: 2));

            var devices = enumerator.EnumerateAudioEndPoints(DataFlow.Render, DeviceState.Active);
            foreach (var dev in devices)
            {
                using (dev)
                {
                    int ch = 2;
                    try { ch = Math.Max(2, dev.AudioClient.MixFormat.Channels); } catch { }
                    bool isDef = string.Equals(dev.ID, defaultId, StringComparison.OrdinalIgnoreCase);
                    result.Add(new AudioOutputDeviceInfo(
                        Id: dev.ID,
                        Name: dev.FriendlyName,
                        DriverKind: "WASAPI",
                        IsDefault: false,
                        Channels: ch));
                }
            }
        }
        catch
        {
            if (result.Count == 0)
            {
                result.Add(new AudioOutputDeviceInfo(string.Empty, "Windows Default Audio", "WASAPI", true, 2));
            }
        }

        return result;
    }

    public static List<AudioOutputDeviceInfo> GetAsioDrivers()
    {
        var result = new List<AudioOutputDeviceInfo>();
        try
        {
            string[] names = AsioOut.GetDriverNames();
            foreach (string name in names)
            {
                if (!string.IsNullOrWhiteSpace(name))
                    result.Add(new AudioOutputDeviceInfo(name, name, "ASIO", false, 2));
            }
        }
        catch
        {
            // ASIO not installed or COM unavailable
        }
        return result;
    }

    public static MMDevice? ResolveWasapiDevice(string? deviceId)
    {
        try
        {
            using var enumerator = new MMDeviceEnumerator();
            if (!string.IsNullOrWhiteSpace(deviceId))
            {
                try
                {
                    var specific = enumerator.GetDevice(deviceId);
                    if (specific.State == DeviceState.Active)
                        return specific;
                    specific.Dispose();
                }
                catch
                {
                    // Fall back to default device if unplugged
                }
            }
            return enumerator.GetDefaultAudioEndpoint(DataFlow.Render, Role.Multimedia);
        }
        catch
        {
            return null;
        }
    }

    public static List<AudioChannelPairOption> BuildChannelPairs(int maxChannels = 8)
    {
        int capped = Math.Clamp(maxChannels, 2, 16);
        var list = new List<AudioChannelPairOption>();
        for (int ch = 0; ch < capped; ch += 2)
        {
            string suffix = ch == 0 ? " (Master L/R)" : ch == 2 ? " (Booth / Cue)" : string.Empty;
            list.Add(new AudioChannelPairOption(ch, $"Out {ch + 1} – {ch + 2}{suffix}"));
        }
        return list;
    }

    public static string ShortenDeviceName(string? name, int maxLen = 28)
    {
        if (string.IsNullOrWhiteSpace(name))
            return "Default Audio";

        string clean = name.Trim();
        if (clean.Length <= maxLen)
            return clean;
        return clean[..(maxLen - 1)].TrimEnd() + "…";
    }
}

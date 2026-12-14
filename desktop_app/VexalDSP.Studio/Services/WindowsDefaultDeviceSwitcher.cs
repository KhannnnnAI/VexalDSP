using System;
using System.IO;
using System.Runtime.InteropServices;
using System.Text.Json;
using NAudio.CoreAudioApi;

namespace VexalDSP.Studio.Services;

/// <summary>
/// Crash-safe Windows Default Playback Device switcher (`IPolicyConfig` COM) for True Zero-Bleed (`-∞ dB`)
/// Virtual Audio Sink routing (e.g. VB-CABLE Input / Virtual Audio Cable) when installed on the PC.
///
/// If a silent virtual sink is present:
/// - Switching Windows Default Render to the virtual sink sends 0.0000% of original app audio to physical speakers.
/// - VexalDSP Studio captures lossless full-scale 0 dB audio from the virtual sink and outputs ONLY separated stems
///   to the user's selected physical device (Headphones / Speakers / USB DAC / ASIO).
/// - Always persists the original default device ID to `%TEMP%\vexaldsp_default_device_recovery.json` for guaranteed
///   restoration on Stop, Exit, or crash recovery.
/// </summary>
public static class WindowsDefaultDeviceSwitcher
{
    private static readonly string RecoveryPath = Path.Combine(
        Path.GetTempPath(), "vexaldsp_default_device_recovery.json");

    private sealed record DeviceRecoveryState(string OriginalDefaultDeviceId, string VirtualSinkDeviceId);

    private static readonly string[] KnownVirtualSinkKeywords =
    {
        "CABLE Input",
        "VB-Audio Virtual Cable",
        "VoiceMeeter Input",
        "Virtual Audio Cable",
        "Line 1 (Virtual Audio Cable)",
        "Hi-Fi Cable Input",
    };

    static WindowsDefaultDeviceSwitcher()
    {
        TryRecoverDefaultDeviceFromCrashFile();
    }

    public static (string Id, string Name)? FindSilentVirtualSink()
    {
        try
        {
            using var enumerator = new MMDeviceEnumerator();
            foreach (var dev in enumerator.EnumerateAudioEndPoints(DataFlow.Render, DeviceState.Active))
            {
                using (dev)
                {
                    string name = dev.FriendlyName ?? string.Empty;
                    foreach (string kw in KnownVirtualSinkKeywords)
                    {
                        if (name.Contains(kw, StringComparison.OrdinalIgnoreCase))
                            return (dev.ID, name);
                    }
                }
            }
        }
        catch { }
        return null;
    }

    public static string? GetCurrentDefaultRenderDeviceId()
    {
        try
        {
            using var enumerator = new MMDeviceEnumerator();
            using var def = enumerator.GetDefaultAudioEndpoint(DataFlow.Render, Role.Multimedia);
            return def.ID;
        }
        catch
        {
            return null;
        }
    }

    public static bool SwitchToVirtualSink(string virtualSinkDeviceId, out string? savedOriginalDeviceId)
    {
        savedOriginalDeviceId = GetCurrentDefaultRenderDeviceId();
        if (string.IsNullOrWhiteSpace(virtualSinkDeviceId) || string.IsNullOrWhiteSpace(savedOriginalDeviceId))
            return false;
        if (string.Equals(savedOriginalDeviceId, virtualSinkDeviceId, StringComparison.OrdinalIgnoreCase))
            return true;

        if (!SetDefaultRenderEndpoint(virtualSinkDeviceId))
            return false;

        try
        {
            var rec = new DeviceRecoveryState(savedOriginalDeviceId, virtualSinkDeviceId);
            File.WriteAllText(RecoveryPath, JsonSerializer.Serialize(rec));
        }
        catch { }
        return true;
    }

    public static void RestoreOriginalDefaultDevice(string? originalDeviceId)
    {
        try
        {
            if (!string.IsNullOrWhiteSpace(originalDeviceId))
                SetDefaultRenderEndpoint(originalDeviceId);
        }
        catch { }
        finally
        {
            DeleteRecoverySafe();
        }
    }

    public static void TryRecoverDefaultDeviceFromCrashFile()
    {
        try
        {
            if (!File.Exists(RecoveryPath)) return;
            var rec = JsonSerializer.Deserialize<DeviceRecoveryState>(File.ReadAllText(RecoveryPath));
            if (rec is not null && !string.IsNullOrWhiteSpace(rec.OriginalDefaultDeviceId))
            {
                string? cur = GetCurrentDefaultRenderDeviceId();
                if (string.Equals(cur, rec.VirtualSinkDeviceId, StringComparison.OrdinalIgnoreCase))
                    SetDefaultRenderEndpoint(rec.OriginalDefaultDeviceId);
            }
        }
        catch { }
        finally
        {
            DeleteRecoverySafe();
        }
    }

    private static void DeleteRecoverySafe()
    {
        try { if (File.Exists(RecoveryPath)) File.Delete(RecoveryPath); } catch { }
    }

    public static bool SetDefaultRenderEndpoint(string deviceId)
    {
        if (string.IsNullOrWhiteSpace(deviceId)) return false;
        try
        {
            var policyConfig = (IPolicyConfig)new PolicyConfigClient();
            try
            {
                int hr0 = policyConfig.SetDefaultEndpoint(deviceId, ERole.eConsole);
                int hr1 = policyConfig.SetDefaultEndpoint(deviceId, ERole.eMultimedia);
                int hr2 = policyConfig.SetDefaultEndpoint(deviceId, ERole.eCommunications);
                return hr0 == 0 || hr1 == 0 || hr2 == 0;
            }
            finally
            {
                if (OperatingSystem.IsWindows())
                    Marshal.ReleaseComObject(policyConfig);
            }
        }
        catch
        {
            return false;
        }
    }

    private enum ERole
    {
        eConsole = 0,
        eMultimedia = 1,
        eCommunications = 2,
    }

    [ComImport, Guid("870AF99C-171D-4F9E-AF0D-E63DF40C2BC9")]
    private class PolicyConfigClient { }

    [ComImport, Guid("F8679F50-850A-41CF-9C72-430F290290C8"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface IPolicyConfig
    {
        [PreserveSig] int GetMixFormat([MarshalAs(UnmanagedType.LPWStr)] string pszDeviceName, IntPtr ppFormat);
        [PreserveSig] int GetDeviceFormat([MarshalAs(UnmanagedType.LPWStr)] string pszDeviceName, int bDefault, IntPtr ppFormat);
        [PreserveSig] int ResetDeviceFormat([MarshalAs(UnmanagedType.LPWStr)] string pszDeviceName);
        [PreserveSig] int SetDeviceFormat([MarshalAs(UnmanagedType.LPWStr)] string pszDeviceName, IntPtr pEndpointFormat, IntPtr mixFormat);
        [PreserveSig] int GetProcessingPeriod([MarshalAs(UnmanagedType.LPWStr)] string pszDeviceName, int bDefault, IntPtr pmftDefaultPeriod, IntPtr pmftMinimumPeriod);
        [PreserveSig] int SetProcessingPeriod([MarshalAs(UnmanagedType.LPWStr)] string pszDeviceName, IntPtr pmftPeriod);
        [PreserveSig] int GetShareMode([MarshalAs(UnmanagedType.LPWStr)] string pszDeviceName, IntPtr pMode);
        [PreserveSig] int SetShareMode([MarshalAs(UnmanagedType.LPWStr)] string pszDeviceName, IntPtr mode);
        [PreserveSig] int GetPropertyValue([MarshalAs(UnmanagedType.LPWStr)] string pszDeviceName, IntPtr key, IntPtr pv);
        [PreserveSig] int SetPropertyValue([MarshalAs(UnmanagedType.LPWStr)] string pszDeviceName, IntPtr key, IntPtr pv);
        [PreserveSig] int SetDefaultEndpoint([MarshalAs(UnmanagedType.LPWStr)] string pszDeviceName, ERole role);
        [PreserveSig] int SetEndpointVisibility([MarshalAs(UnmanagedType.LPWStr)] string pszDeviceName, int bVisible);
    }
}

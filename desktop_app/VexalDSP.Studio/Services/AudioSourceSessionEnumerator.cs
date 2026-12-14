using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Runtime.InteropServices;
using NAudio.CoreAudioApi;
using NAudio.CoreAudioApi.Interfaces;

namespace VexalDSP.Studio.Services;

public sealed record AudioSourceAppItem(
    uint TargetRootPid,
    string ProcessName,
    string DisplayLabel,
    bool IsSystemAll,
    float PeakLevel);

/// <summary>
/// Enumerates active Windows Audio Sessions (`IAudioSessionManager2`) and resolves browser/Electron
/// audio utility subprocesses back to their top-level application root PID so Per-Process Loopback
/// (`PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE`) captures Chrome, Edge, Spotify, etc. cleanly.
/// </summary>
public static class AudioSourceSessionEnumerator
{
    public static AudioSourceAppItem SystemAllItem { get; } = new(
        TargetRootPid: 0,
        ProcessName: "system_all",
        DisplayLabel: "System Audio (Exclude VexalDSP)",
        IsSystemAll: true,
        PeakLevel: 0f);

    public static List<AudioSourceAppItem> EnumerateActiveAudioApps()
    {
        var results = new List<AudioSourceAppItem> { SystemAllItem };
        var seenRoots = new Dictionary<uint, AudioSourceAppItem>();
        uint myPid = (uint)Environment.ProcessId;
        var parentMap = BuildParentPidMap();

        try
        {
            using var enumerator = new MMDeviceEnumerator();
            foreach (var dev in enumerator.EnumerateAudioEndPoints(DataFlow.Render, DeviceState.Active))
            {
                using (dev)
                {
                    try
                    {
                        var mgr = dev.AudioSessionManager;
                        mgr.RefreshSessions();
                        for (int i = 0; i < mgr.Sessions.Count; i++)
                        {
                            var s = mgr.Sessions[i];
                            if (s.State == AudioSessionState.AudioSessionStateExpired)
                                continue;
                            uint pid = s.GetProcessID;
                            if (pid == 0 || pid == myPid)
                                continue;

                            uint rootPid = ResolveSameNameRootPid(pid, parentMap, out string procName);
                            if (string.IsNullOrWhiteSpace(procName))
                                continue;

                            float peak = 0f;
                            try { peak = s.AudioMeterInformation.MasterPeakValue; } catch { }

                            string niceName = FormatFriendlyName(procName);
                            string label = peak > 0.005f
                                ? $"{niceName} (PID {rootPid}) • PLAYING"
                                : $"{niceName} (PID {rootPid})";

                            if (seenRoots.TryGetValue(rootPid, out var existing))
                            {
                                if (peak > existing.PeakLevel)
                                    seenRoots[rootPid] = existing with { PeakLevel = peak, DisplayLabel = label };
                            }
                            else
                            {
                                seenRoots[rootPid] = new AudioSourceAppItem(rootPid, procName, label, false, peak);
                            }
                        }
                    }
                    catch { }
                }
            }
        }
        catch { }

        var apps = new List<AudioSourceAppItem>(seenRoots.Values);
        apps.Sort((a, b) =>
        {
            int cmp = b.PeakLevel.CompareTo(a.PeakLevel);
            return cmp != 0 ? cmp : string.Compare(a.ProcessName, b.ProcessName, StringComparison.OrdinalIgnoreCase);
        });
        results.AddRange(apps);
        return results;
    }

    /// <summary>
    /// Collects `rootPid` and all descendant PIDs in its process tree so per-app ducking
    /// silences Chrome/Edge/Spotify audio utility subprocesses without touching unrelated apps.
    /// </summary>
    public static HashSet<uint> CollectProcessTreePids(uint rootPid)
    {
        var tree = new HashSet<uint> { rootPid };
        var parentMap = BuildParentPidMap();

        bool added;
        do
        {
            added = false;
            foreach (var kv in parentMap)
            {
                if (!tree.Contains(kv.Key) && tree.Contains(kv.Value))
                {
                    tree.Add(kv.Key);
                    added = true;
                }
            }
        } while (added);

        return tree;
    }

    private static uint ResolveSameNameRootPid(uint pid, Dictionary<uint, uint> parentMap, out string procName)
    {
        procName = GetProcessNameSafe(pid);
        if (string.IsNullOrEmpty(procName)) return pid;

        uint cur = pid;
        for (int depth = 0; depth < 12; depth++)
        {
            if (!parentMap.TryGetValue(cur, out uint parent) || parent == 0 || parent == cur)
                break;
            string parentName = GetProcessNameSafe(parent);
            if (!string.Equals(parentName, procName, StringComparison.OrdinalIgnoreCase))
                break;
            cur = parent;
        }
        return cur;
    }

    private static string GetProcessNameSafe(uint pid)
    {
        try
        {
            using var p = Process.GetProcessById((int)pid);
            return p.ProcessName;
        }
        catch
        {
            return string.Empty;
        }
    }

    private static string FormatFriendlyName(string procName)
    {
        return procName.ToLowerInvariant() switch
        {
            "chrome" => "Google Chrome",
            "msedge" => "Microsoft Edge",
            "firefox" => "Firefox",
            "brave" => "Brave Browser",
            "spotify" => "Spotify",
            "foobar2000" => "foobar2000",
            "vlc" => "VLC Media Player",
            "tidal" => "TIDAL",
            "musicbee" => "MusicBee",
            "discord" => "Discord",
            _ => procName,
        };
    }

    private static Dictionary<uint, uint> BuildParentPidMap()
    {
        var map = new Dictionary<uint, uint>(256);
        IntPtr snap = CreateToolhelp32Snapshot(0x00000002u /* TH32CS_SNAPPROCESS */, 0);
        if (snap == IntPtr.Zero || snap == new IntPtr(-1))
            return map;

        try
        {
            var entry = new PROCESSENTRY32 { dwSize = (uint)Marshal.SizeOf<PROCESSENTRY32>() };
            if (Process32First(snap, ref entry))
            {
                do
                {
                    map[entry.th32ProcessID] = entry.th32ParentProcessID;
                } while (Process32Next(snap, ref entry));
            }
        }
        finally
        {
            CloseHandle(snap);
        }
        return map;
    }

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    private struct PROCESSENTRY32
    {
        public uint dwSize;
        public uint cntUsage;
        public uint th32ProcessID;
        public IntPtr th32DefaultHeapID;
        public uint th32ModuleID;
        public uint cntThreads;
        public uint th32ParentProcessID;
        public int pcPriClassBase;
        public uint dwFlags;
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 260)]
        public string szExeFile;
    }

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern IntPtr CreateToolhelp32Snapshot(uint dwFlags, uint th32ProcessID);

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern bool Process32First(IntPtr hSnapshot, ref PROCESSENTRY32 lppe);

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern bool Process32Next(IntPtr hSnapshot, ref PROCESSENTRY32 lppe);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool CloseHandle(IntPtr hObject);
}

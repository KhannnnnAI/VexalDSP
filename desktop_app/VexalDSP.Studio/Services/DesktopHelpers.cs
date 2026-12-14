using System;
using System.Diagnostics;
using System.IO;

namespace VexalDSP.Studio.Services;

public static class DesktopHelpers
{
    public static void RevealInExplorer(string? path)
    {
        if (string.IsNullOrWhiteSpace(path))
            return;

        try
        {
            if (File.Exists(path))
            {
                Process.Start(new ProcessStartInfo
                {
                    FileName = "explorer.exe",
                    Arguments = $"/select,\"{Path.GetFullPath(path)}\"",
                    UseShellExecute = true,
                });
            }
            else if (Directory.Exists(path))
            {
                Process.Start(new ProcessStartInfo
                {
                    FileName = "explorer.exe",
                    Arguments = $"\"{Path.GetFullPath(path)}\"",
                    UseShellExecute = true,
                });
            }
        }
        catch
        {
            // Ignore shell launch error
        }
    }

    public static string FormatTime(TimeSpan ts)
        => ts.TotalHours >= 1
            ? ts.ToString(@"h\:mm\:ss")
            : ts.ToString(@"mm\:ss");
}

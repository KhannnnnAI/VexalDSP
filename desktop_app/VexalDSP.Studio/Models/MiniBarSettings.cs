using System;
using System.IO;
using System.Text.Json;

namespace VexalDSP.Studio.Models;

public enum MiniBarDockPreset
{
    BottomBar = 0,
    BottomRight = 1,
    BottomLeft = 2,
    TopBar = 3,
    TopRight = 4,
    TopLeft = 5,
    FreeFloat = 6,
}

public sealed class MiniBarSettings
{
    public const int CurrentSchemaVersion = 3;

    public int SchemaVersion { get; set; } = CurrentSchemaVersion;

    public MiniBarDockPreset DockPreset { get; set; } = MiniBarDockPreset.BottomBar;

    public double BarWidth { get; set; } = 1280.0;
    public double BarHeight { get; set; } = 96.0;
    public bool FullWidthEdgeBar { get; set; } = true;

    // -1 = Multi-Module Strip, 0=Waveform, 1=LUFS, 2=Spectrogram, 3=Phase Wheel, 4=Oscilloscope, 5=Spectrum
    public int FocusedModuleIndex { get; set; } = -1;
    public double SingleWidgetWidth { get; set; } = 340.0;
    public double SingleWidgetHeight { get; set; } = 250.0;

    public double[] ColumnWeights { get; set; } = { 4.50, 0.72, 0.95, 1.15, 1.08, 1.60 };

    public int FreePosX { get; set; } = -1;
    public int FreePosY { get; set; } = -1;

    public bool AlwaysOnTop { get; set; } = true;
    public double Opacity { get; set; } = 1.0;

    public bool HideMainWindowInMiniMode { get; set; } = true;
    public bool AutoEnableLoopbackIfIdle { get; set; } = true;

    // Per-module visibility
    public bool ShowWaveform { get; set; } = true;
    public bool ShowLufs { get; set; } = true;
    public bool ShowSpectrogram { get; set; } = true;
    public bool ShowVectorscope { get; set; } = true;
    public bool ShowOscilloscope { get; set; } = true;
    public bool ShowSpectrum { get; set; } = true;

    // Per-module visual customization
    public bool CompactLufsStyle { get; set; } = true;
    public bool ShowSpectrogramGrid { get; set; } = false;
    public bool UseLogSpectrogram { get; set; } = false;
    public bool UseMiniMetersVectorscope { get; set; } = false; // false = Audition Phase Wheel
    public bool ShowOscBadge { get; set; } = true;
    public int SpectrumThemeIndex { get; set; } = 2; // 0=Ice, 1=Magma, 2=Multiband, 3=Mono, 4=Heat
    public int SpectrumDrawStyle { get; set; } = 0;  // 0=Curve+Fill, 1=Bars, 2=Line
    public bool UseLogSpectrum { get; set; } = false; // false = Linear 0-24kHz
    public bool ShowSpectrumGrid { get; set; } = false;
    public bool ShowSpectrumPeakHold { get; set; } = false;
    public bool CompactSpectrumMode { get; set; } = true;

    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        WriteIndented = true,
    };

    public static string SettingsFilePath
    {
        get
        {
            string dir = Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                "VexalDSP");
            return Path.Combine(dir, "minibar_settings.json");
        }
    }

    public static MiniBarSettings Load()
    {
        try
        {
            string path = SettingsFilePath;
            if (File.Exists(path))
            {
                string json = File.ReadAllText(path);
                var loaded = JsonSerializer.Deserialize<MiniBarSettings>(json, JsonOpts);
                if (loaded is not null)
                {
                    loaded.BarWidth = Math.Clamp(loaded.BarWidth, 420.0, 3840.0);
                    loaded.BarHeight = Math.Clamp(loaded.BarHeight, 52.0, 560.0);
                    loaded.SingleWidgetWidth = Math.Clamp(loaded.SingleWidgetWidth, 180.0, 1400.0);
                    loaded.SingleWidgetHeight = Math.Clamp(loaded.SingleWidgetHeight, 120.0, 620.0);
                    loaded.Opacity = Math.Clamp(loaded.Opacity, 0.55, 1.0);
                    loaded.FocusedModuleIndex = Math.Clamp(loaded.FocusedModuleIndex, -1, 5);
                    loaded.SpectrumThemeIndex = Math.Clamp(loaded.SpectrumThemeIndex, 0, 4);
                    loaded.SpectrumDrawStyle = Math.Clamp(loaded.SpectrumDrawStyle, 0, 2);
                    if (loaded.ColumnWeights is null || loaded.ColumnWeights.Length != 6)
                        loaded.ColumnWeights = new[] { 4.50, 0.72, 0.95, 1.15, 1.08, 1.60 };
                    for (int i = 0; i < 6; i++)
                        loaded.ColumnWeights[i] = Math.Clamp(loaded.ColumnWeights[i], 0.35, 12.0);

                    if (loaded.SchemaVersion < CurrentSchemaVersion)
                    {
                        loaded.UseLogSpectrum = false;
                        loaded.UseMiniMetersVectorscope = false;
                        loaded.SpectrumThemeIndex = 2;
                        loaded.ShowOscBadge = true;
                        loaded.ColumnWeights = new[] { 4.50, 0.72, 0.95, 1.15, 1.08, 1.60 };
                        if (loaded.BarHeight < 90.0)
                            loaded.BarHeight = 96.0;
                        loaded.SchemaVersion = CurrentSchemaVersion;
                        loaded.Save();
                    }
                    return loaded;
                }
            }
        }
        catch
        {
            // Fallback to defaults
        }

        return new MiniBarSettings();
    }

    public void Save()
    {
        try
        {
            string path = SettingsFilePath;
            string? dir = Path.GetDirectoryName(path);
            if (!string.IsNullOrEmpty(dir))
                Directory.CreateDirectory(dir);
            string json = JsonSerializer.Serialize(this, JsonOpts);
            File.WriteAllText(path, json);
        }
        catch
        {
            // Best-effort persistence
        }
    }
}

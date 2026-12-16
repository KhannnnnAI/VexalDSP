using System;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;

namespace VexalDSP.Studio.Interop;

[StructLayout(LayoutKind.Sequential)]
public struct FfiLoudnessSnapshot
{
    public float MomentaryLufs;
    public float ShortTermLufs;
    public float IntegratedLufs;
    public float RmsFastDb;
    public float BlockTruePeakL;
    public float BlockTruePeakR;
    public float SessionMaxTruePeak;
}

[StructLayout(LayoutKind.Sequential)]
public struct FfiFftSummary
{
    public double PeakFreqHz;
    public float PeakDb;
    public float SpectralCentroidNorm;
}

[StructLayout(LayoutKind.Sequential)]
public struct FfiWaveformMeta
{
    public int SampleRate;
    public int Bins;
    public double DurationSec;
}

[StructLayout(LayoutKind.Sequential)]
public struct FfiLiveMasteringParams
{
    public int Enabled;
    public double HighLpfHz;
    public double DeharshDb;
    public double MidHpfHz;
    public double SideHpfHz;
    public double DriveDb;
    public double CeilingDb;
    public int SoftClip;
    public int Pad;
    public double AirShelfDb;
    public double ExciterMix;
    public double ClipSplitDb;
    public double ReleaseMs;
}

[StructLayout(LayoutKind.Sequential)]
public struct FfiSpeakerEqBand
{
    public int BandType; // 0=Off, 1=Peaking, 2=LowShelf, 3=HighShelf
    public int Pad;
    public double FreqHz;
    public double Q;
    public double GainDb;
}

[StructLayout(LayoutKind.Sequential)]
public struct FfiClubStageParams
{
    public int SimEnabled;
    public int DiagnosticMode; // 0=Full, 1=SoloSub150, 2=KickSub30_120, 3=Harshness, 4=MonoSum, 5=Mid, 6=Side
    public float WetRatio;
    public float MakeupGainDb;
    public float Crossfeed;
    public int PaLimiterEnabled;
    public float PaDriveDb;
    public float PaCeilingDb;
    public double AirLpfHz;
    public FfiSpeakerEqBand Eq0;
    public FfiSpeakerEqBand Eq1;
    public FfiSpeakerEqBand Eq2;
    public FfiSpeakerEqBand Eq3;
    // ---- v3 additions (must mirror Rust `FfiClubStageParams` field order exactly) ----
    public double AirShelfDb;          // Air absorption high-shelf @ 7.5 kHz (dB, <= 0)
    public double ToneTrimDb;          // Warmth / De-Harsh high-shelf @ 4.5 kHz (dB)
    public float HeadroomDb;           // Safe headroom pad on the whole monitor path (dB)
    public int SafetyLimiterEnabled;   // Always-on lookahead output safety limiter
    public float SafetyCeilingDb;      // Output ceiling (dBFS), default -0.5
    public int Pad2;
}

[StructLayout(LayoutKind.Sequential)]
public unsafe struct FfiStemMixerMeters
{
    public fixed float PeakL[8];
    public fixed float PeakR[8];
    public fixed float RmsDb[8];
    public float MasterPeakL;
    public float MasterPeakR;
    public uint ActiveMask;
    public uint NumStems;
}

[StructLayout(LayoutKind.Sequential)]
public struct FfiLiveEngineTelemetry
{
    public float InferMsLast;
    public float InferMsAvg;
    public float E2eLatencyMsEst;
    public float OutputBufferFillMs;
    public float DriftPpm;
    public int ThrottleLevel; // 0=HighPurity, 1=EcoHighBandBypass, 2=EmergencyBypass
    public int EpActive;      // 0=Passthrough, 1=DirectML, 2=CUDA, 3=CPU
    public ulong InputOverruns;
    public ulong OutputUnderruns;
    public ulong ProcessedHops;
    public FfiStemMixerMeters Meters;
    public float MdxInferMs;
    public float ScnetInferMs;
    public int EngineMode; // 0=UltraLowCausal4Stem, 1=TwoStemHqFast, 2=FourStemHybridHq
}

/// <summary>
/// Zero-overhead .NET 10 Native P/Invoke bridge to the unified Rust DSP Core (`vexaldsp_ffi.dll`).
/// Gracefully detects DLL availability so managed fallbacks remain safe in design-time or missing-DLL scenarios.
/// </summary>
public static unsafe partial class NativeDspInterop
{
    private const string LibName = "vexaldsp_ffi";

    private static readonly Lazy<bool> _isAvailable = new(ProbeNativeDll);
    private static string _engineInfo = "Managed C# Fallback";

    public static bool IsAvailable => _isAvailable.Value;
    public static string EngineInfo
    {
        get
        {
            _ = _isAvailable.Value;
            return _engineInfo;
        }
    }

    private static bool ProbeNativeDll()
    {
        try
        {
            Span<byte> buf = stackalloc byte[256];
            fixed (byte* p = buf)
            {
                nuint len = vexaldsp_engine_info(p, (nuint)buf.Length);
                if (len > 0)
                {
                    _engineInfo = Encoding.UTF8.GetString(buf[..(int)len]);
                    return true;
                }
            }
        }
        catch (DllNotFoundException)
        {
        }
        catch (EntryPointNotFoundException)
        {
        }
        catch (BadImageFormatException)
        {
        }
        return false;
    }

    // =========================================================================
    // 0. ENGINE INFO
    // =========================================================================

    [LibraryImport(LibName)]
    private static partial nuint vexaldsp_engine_info(byte* outBuf, nuint maxLen);

    // =========================================================================
    // 1. EBU R128 REAL-TIME METER
    // =========================================================================

    [LibraryImport(LibName)]
    public static partial nint ebu_meter_create(int sampleRate);

    [LibraryImport(LibName)]
    public static partial void ebu_meter_destroy(nint ptr);

    [LibraryImport(LibName)]
    public static partial void ebu_meter_reset(nint ptr);

    [LibraryImport(LibName)]
    public static partial void ebu_meter_reset_integrated(nint ptr);

    [LibraryImport(LibName)]
    public static partial float ebu_meter_process_sample(nint ptr, float l, float r);

    [LibraryImport(LibName)]
    public static partial float ebu_meter_process_interleaved(nint ptr, float* interleaved, int frames);

    [LibraryImport(LibName)]
    public static partial int ebu_meter_snapshot(nint ptr, FfiLoudnessSnapshot* outSnap);

    // =========================================================================
    // 2. REAL-TIME 65536-PT 2-IN-1 FFT ENGINE
    // =========================================================================

    [LibraryImport(LibName)]
    public static partial nint rt_fft_create(int sampleRate);

    [LibraryImport(LibName)]
    public static partial void rt_fft_destroy(nint ptr);

    [LibraryImport(LibName)]
    public static partial int rt_fft_compute_2in1(
        nint ptr,
        float* ringL,
        float* ringR,
        int ringLen,
        int ringWrite,
        int fftLen,
        float* outCombDb,
        float* outMidDb,
        float* outSideDb,
        float* outLeftDb,
        float* outRightDb,
        FfiFftSummary* outSummary);

    // =========================================================================
    // 3. ULTRA-FAST MULTIBAND STEREO WAVEFORM (SYMPHONIA)
    // =========================================================================

    [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
    public static partial int waveform_compute_file(
        string filePathUtf8,
        int requestedBins,
        float* outMinL,
        float* outMaxL,
        float* outRmsL,
        float* outToneL,
        float* outMinR,
        float* outMaxR,
        float* outRmsR,
        float* outToneR,
        FfiWaveformMeta* outMeta);

    // =========================================================================
    // 4. REAL-TIME LIVE MASTERING PREVIEW
    // =========================================================================

    [LibraryImport(LibName)]
    public static partial nint live_preview_create(int sampleRate);

    [LibraryImport(LibName)]
    public static partial void live_preview_destroy(nint ptr);

    [LibraryImport(LibName)]
    public static partial void live_preview_set_params(nint ptr, FfiLiveMasteringParams parameters);

    [LibraryImport(LibName)]
    public static partial void live_preview_reset(nint ptr);

    [LibraryImport(LibName)]
    public static partial void live_preview_process_interleaved(nint ptr, float* interleaved, int frames);

    // =========================================================================
    // 5. REAL-TIME CLUB & STAGE SPEAKER / VENUE ACOUSTIC SIMULATOR
    // =========================================================================

    [LibraryImport(LibName)]
    public static partial nint club_sim_create(int sampleRate);

    [LibraryImport(LibName)]
    public static partial void club_sim_destroy(nint ptr);

    [LibraryImport(LibName)]
    public static partial void club_sim_reset(nint ptr);

    [LibraryImport(LibName)]
    public static partial int club_sim_load_ir(nint ptr, float* irLeft, float* irRight, int irFrames);

    [LibraryImport(LibName)]
    public static partial void club_sim_set_params(nint ptr, FfiClubStageParams parameters);

    [LibraryImport(LibName)]
    public static partial float club_sim_process_interleaved(nint ptr, float* interleaved, int frames);

    // =========================================================================
    // 6. REAL-TIME MULTI-STEM MIXER ENGINE (ZERO-CLICK 12ms COSINE RAMP)
    // =========================================================================

    [LibraryImport(LibName)]
    public static partial nint stem_mixer_create(int sampleRate, int numStems);

    [LibraryImport(LibName)]
    public static partial void stem_mixer_destroy(nint ptr);

    [LibraryImport(LibName)]
    public static partial void stem_mixer_set_num_stems(nint ptr, int numStems);

    [LibraryImport(LibName)]
    public static partial void stem_mixer_set_channel(
        nint ptr,
        int idx,
        int muted,
        int solo,
        int kill,
        float gainDb,
        float pan);

    [LibraryImport(LibName)]
    public static partial void stem_mixer_set_residual_mode(nint ptr, int mode);

    [LibraryImport(LibName)]
    public static partial void stem_mixer_set_master_gain_db(nint ptr, float gainDb);

    [LibraryImport(LibName)]
    public static partial void stem_mixer_reset_all(nint ptr);

    [LibraryImport(LibName)]
    public static partial int stem_mixer_process(
        nint ptr,
        float** stemPtrs,
        int numStems,
        float* residualPtr,
        float* outInterleaved,
        int frames,
        FfiStemMixerMeters* outMeters);

    // =========================================================================
    // 7. REAL-TIME (< 100 ms) CAUSAL ONNX LIVE STEM ENGINE
    // =========================================================================

    [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
    public static partial nint live_engine_create(
        string? modelPathUtf8,
        int epMode,
        int dmlDeviceId,
        int sampleRate,
        int nFft,
        int hopSize);

    [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
    public static partial nint live_hybrid_engine_create(
        string? mdxModelPathUtf8,
        string? scnetModelPathUtf8,
        int hybridMode,
        int epMode,
        int dmlDeviceId,
        int sampleRate);

    [LibraryImport(LibName)]
    public static partial void live_engine_destroy(nint ptr);

    [LibraryImport(LibName)]
    public static partial int live_engine_push_input(nint ptr, float* interleaved, int frames);

    [LibraryImport(LibName)]
    public static partial int live_engine_pull_output(nint ptr, float* outInterleaved, int frames);

    [LibraryImport(LibName)]
    public static partial void live_engine_set_stem_params(
        nint ptr,
        int idx,
        int muted,
        int solo,
        int kill,
        float gainDb,
        float pan);

    [LibraryImport(LibName)]
    public static partial void live_engine_set_master_gain_db(nint ptr, float gainDb);

    [LibraryImport(LibName)]
    public static partial void live_engine_set_residual_mode(nint ptr, int mode);

    [LibraryImport(LibName)]
    public static partial void live_engine_reset_all(nint ptr);

    [LibraryImport(LibName)]
    public static partial int live_engine_get_telemetry(nint ptr, FfiLiveEngineTelemetry* outTelemetry);
}

public sealed class NativeEbuMeterHandle : SafeHandle
{
    public NativeEbuMeterHandle(int sampleRate) : base(IntPtr.Zero, ownsHandle: true)
    {
        if (NativeDspInterop.IsAvailable)
            SetHandle(NativeDspInterop.ebu_meter_create(sampleRate));
    }

    public override bool IsInvalid => handle == IntPtr.Zero;

    protected override bool ReleaseHandle()
    {
        if (handle != IntPtr.Zero)
        {
            NativeDspInterop.ebu_meter_destroy(handle);
            handle = IntPtr.Zero;
        }
        return true;
    }
}

public sealed class NativeRtFftHandle : SafeHandle
{
    public NativeRtFftHandle(int sampleRate) : base(IntPtr.Zero, ownsHandle: true)
    {
        if (NativeDspInterop.IsAvailable)
            SetHandle(NativeDspInterop.rt_fft_create(sampleRate));
    }

    public override bool IsInvalid => handle == IntPtr.Zero;

    protected override bool ReleaseHandle()
    {
        if (handle != IntPtr.Zero)
        {
            NativeDspInterop.rt_fft_destroy(handle);
            handle = IntPtr.Zero;
        }
        return true;
    }
}

public sealed class NativeLivePreviewHandle : SafeHandle
{
    public NativeLivePreviewHandle(int sampleRate) : base(IntPtr.Zero, ownsHandle: true)
    {
        if (NativeDspInterop.IsAvailable)
            SetHandle(NativeDspInterop.live_preview_create(sampleRate));
    }

    public override bool IsInvalid => handle == IntPtr.Zero;

    protected override bool ReleaseHandle()
    {
        if (handle != IntPtr.Zero)
        {
            NativeDspInterop.live_preview_destroy(handle);
            handle = IntPtr.Zero;
        }
        return true;
    }
}

public sealed class NativeClubStageSimHandle : SafeHandle
{
    public NativeClubStageSimHandle(int sampleRate) : base(IntPtr.Zero, ownsHandle: true)
    {
        if (NativeDspInterop.IsAvailable)
            SetHandle(NativeDspInterop.club_sim_create(sampleRate));
    }

    public override bool IsInvalid => handle == IntPtr.Zero;

    protected override bool ReleaseHandle()
    {
        if (handle != IntPtr.Zero)
        {
            NativeDspInterop.club_sim_destroy(handle);
            handle = IntPtr.Zero;
        }
        return true;
    }
}

public sealed class NativeStemMixerHandle : SafeHandle
{
    public NativeStemMixerHandle(int sampleRate, int numStems) : base(IntPtr.Zero, ownsHandle: true)
    {
        if (NativeDspInterop.IsAvailable)
            SetHandle(NativeDspInterop.stem_mixer_create(sampleRate, numStems));
    }

    public override bool IsInvalid => handle == IntPtr.Zero;

    protected override bool ReleaseHandle()
    {
        if (handle != IntPtr.Zero)
        {
            NativeDspInterop.stem_mixer_destroy(handle);
            handle = IntPtr.Zero;
        }
        return true;
    }
}

public sealed class NativeLiveEngineHandle : SafeHandle
{
    public NativeLiveEngineHandle(
        string? modelPath,
        int epMode,
        int dmlDeviceId,
        int sampleRate,
        int nFft = 2048,
        int hopSize = 512) : base(IntPtr.Zero, ownsHandle: true)
    {
        if (NativeDspInterop.IsAvailable)
            SetHandle(NativeDspInterop.live_engine_create(modelPath, epMode, dmlDeviceId, sampleRate, nFft, hopSize));
    }

    private NativeLiveEngineHandle(nint rawHandle) : base(IntPtr.Zero, ownsHandle: true)
    {
        SetHandle(rawHandle);
    }

    public static NativeLiveEngineHandle CreateHybrid(
        string? mdxModelPath,
        string? scnetModelPath,
        int hybridMode,
        int epMode,
        int dmlDeviceId,
        int sampleRate)
    {
        nint h = NativeDspInterop.IsAvailable
            ? NativeDspInterop.live_hybrid_engine_create(
                mdxModelPath, scnetModelPath, hybridMode, epMode, dmlDeviceId, sampleRate)
            : IntPtr.Zero;
        return new NativeLiveEngineHandle(h);
    }

    public override bool IsInvalid => handle == IntPtr.Zero;

    protected override bool ReleaseHandle()
    {
        if (handle != IntPtr.Zero)
        {
            NativeDspInterop.live_engine_destroy(handle);
            handle = IntPtr.Zero;
        }
        return true;
    }
}

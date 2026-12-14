using System;
using System.Runtime.InteropServices;
using System.Threading;
using NAudio.Wave;

namespace VexalDSP.Studio.Services;

/// <summary>
/// Windows 10 (Build 20348+) / Windows 11 Native Process-Exclude Loopback Capture
/// (`VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK` + `PROCESS_LOOPBACK_MODE_EXCLUDE_TARGET_PROCESS_TREE`).
///
/// Captures ALL audio playing on the user's current default speakers/headphones while digitally
/// excluding THIS process (`VexalDSP.Studio.exe`) inside `audiodg.exe` — enabling direct same-device
/// real-time audio processing (Live Stems) with ZERO acoustic or digital feedback loop!
/// </summary>
public sealed unsafe class ProcessExcludeLoopbackCapture : IDisposable
{
    private const string VirtualAudioDeviceProcessLoopback = "VAD\\Process_Loopback";
    private const uint AudclntActivationTypeProcessLoopback = 1;
    private const uint ProcessLoopbackModeExcludeTargetProcessTree = 1;
    private const uint AudclntStreamflagsLoopback = 0x00020000u;
    private const uint AudclntStreamflagsAutoconvertPcm = 0x80000000u;
    private const uint AudclntStreamflagsSrcDefaultQuality = 0x08000000u;
    private const uint AudclntBufferflagsSilent = 0x2u;

    private IntPtr _pAudioClient;
    private IntPtr _pCaptureClient;
    private Thread? _captureThread;
    private volatile bool _running;
    private bool _disposed;

    public int SampleRate { get; }
    public int Channels { get; } = 2;
    public bool IsRunning => _running;

    /// <summary>
    /// Fires on every captured packet with interleaved float32 stereo samples (`floatCount = frames * 2`).
    /// </summary>
    public event Action<float[], int>? SamplesAvailable;

    public ProcessExcludeLoopbackCapture(int sampleRate = 48000)
    {
        SampleRate = Math.Max(8000, sampleRate);
    }

    public static bool TryStart(int sampleRate, Action<float[], int> onSamples, out ProcessExcludeLoopbackCapture? capture, out string? error)
    {
        capture = null;
        error = null;
        if (!OperatingSystem.IsWindowsVersionAtLeast(10, 0, 20348))
        {
            error = "Windows build < 20348 không hỗ trợ Process-Exclude Loopback.";
            return false;
        }

        var inst = new ProcessExcludeLoopbackCapture(sampleRate);
        inst.SamplesAvailable += onSamples;
        if (inst.Start(out error))
        {
            capture = inst;
            return true;
        }
        inst.Dispose();
        return false;
    }

    public bool Start(out string? error)
    {
        error = null;
        if (_running) return true;

        var iidAudioClient = new Guid("1CB9AD4C-DBFA-4c32-B178-C2F568A703B2");
        var actParams = new AUDIOCLIENT_ACTIVATION_PARAMS
        {
            ActivationType = AudclntActivationTypeProcessLoopback,
            ProcessLoopbackParams = new AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS
            {
                TargetProcessId = (uint)Environment.ProcessId,
                ProcessLoopbackMode = ProcessLoopbackModeExcludeTargetProcessTree,
            },
        };

        IntPtr pParams = Marshal.AllocCoTaskMem(Marshal.SizeOf<AUDIOCLIENT_ACTIVATION_PARAMS>());
        try
        {
            Marshal.StructureToPtr(actParams, pParams, false);
            var propVar = new PROPVARIANT_BLOB
            {
                vt = 65, // VT_BLOB
                cbSize = (uint)Marshal.SizeOf<AUDIOCLIENT_ACTIVATION_PARAMS>(),
                pBlobData = pParams,
            };

            var handler = new ActivationHandler();
            int hr = ActivateAudioInterfaceAsync(
                VirtualAudioDeviceProcessLoopback,
                ref iidAudioClient,
                ref propVar,
                handler,
                out IntPtr op);

            if (op != IntPtr.Zero)
                Marshal.Release(op);

            if (hr != 0)
            {
                error = $"ActivateAudioInterfaceAsync thất bại (HR=0x{hr:X8}).";
                return false;
            }

            if (!handler.Done.Wait(4000) || handler.ResultHr != 0 || handler.AudioClientPtr == IntPtr.Zero)
            {
                error = $"Kích hoạt Process-Exclude Loopback thất bại (HR=0x{handler.ResultHr:X8}).";
                return false;
            }

            _pAudioClient = handler.AudioClientPtr;

            int initHr = InitializeAudioClient(_pAudioClient, SampleRate, Channels);
            if (initHr != 0)
            {
                error = $"IAudioClient.Initialize thất bại (HR=0x{initHr:X8}).";
                ReleaseCom();
                return false;
            }

            int capHr = GetCaptureClient(_pAudioClient, out _pCaptureClient);
            if (capHr != 0 || _pCaptureClient == IntPtr.Zero)
            {
                error = $"GetService(IAudioCaptureClient) thất bại (HR=0x{capHr:X8}).";
                ReleaseCom();
                return false;
            }

            int startHr = StartAudioClient(_pAudioClient);
            if (startHr != 0)
            {
                error = $"IAudioClient.Start thất bại (HR=0x{startHr:X8}).";
                ReleaseCom();
                return false;
            }

            _running = true;
            _captureThread = new Thread(CaptureLoop)
            {
                Name = "ProcessExcludeLoopbackThread",
                IsBackground = true,
                Priority = ThreadPriority.AboveNormal,
            };
            _captureThread.Start();
            return true;
        }
        catch (Exception ex)
        {
            error = ex.Message;
            ReleaseCom();
            return false;
        }
        finally
        {
            Marshal.FreeCoTaskMem(pParams);
        }
    }

    private void CaptureLoop()
    {
        float[] scratch = new float[8192 * 2];
        IntPtr* vtbl = *(IntPtr**)_pCaptureClient;
        var getNext = (delegate* unmanaged[Stdcall]<IntPtr, uint*, int>)vtbl[5];
        var getBuf = (delegate* unmanaged[Stdcall]<IntPtr, IntPtr*, uint*, uint*, ulong*, ulong*, int>)vtbl[3];
        var relBuf = (delegate* unmanaged[Stdcall]<IntPtr, uint, int>)vtbl[4];

        while (_running)
        {
            bool gotAny = false;
            while (_running)
            {
                uint pktFrames = 0;
                if (getNext(_pCaptureClient, &pktFrames) != 0 || pktFrames == 0)
                    break;

                IntPtr dataPtr = IntPtr.Zero;
                uint numFrames = 0, flags = 0;
                ulong devPos = 0, qpc = 0;
                if (getBuf(_pCaptureClient, &dataPtr, &numFrames, &flags, &devPos, &qpc) != 0)
                    break;

                int floatCount = (int)numFrames * Channels;
                if (floatCount > 0)
                {
                    if (scratch.Length < floatCount)
                        scratch = new float[floatCount];

                    if ((flags & AudclntBufferflagsSilent) != 0 || dataPtr == IntPtr.Zero)
                    {
                        Array.Clear(scratch, 0, floatCount);
                    }
                    else
                    {
                        Marshal.Copy(dataPtr, scratch, 0, floatCount);
                    }

                    gotAny = true;
                    try
                    {
                        SamplesAvailable?.Invoke(scratch, floatCount);
                    }
                    catch
                    {
                        // Keep capture thread alive
                    }
                }

                relBuf(_pCaptureClient, numFrames);
            }

            if (!gotAny)
                Thread.Sleep(4);
        }
    }

    public void Stop()
    {
        _running = false;
        try { _captureThread?.Join(500); } catch { }
        _captureThread = null;
        ReleaseCom();
    }

    private void ReleaseCom()
    {
        if (_pAudioClient != IntPtr.Zero)
        {
            try { StopAudioClient(_pAudioClient); } catch { }
        }
        if (_pCaptureClient != IntPtr.Zero)
        {
            try { Marshal.Release(_pCaptureClient); } catch { }
            _pCaptureClient = IntPtr.Zero;
        }
        if (_pAudioClient != IntPtr.Zero)
        {
            try { Marshal.Release(_pAudioClient); } catch { }
            _pAudioClient = IntPtr.Zero;
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        Stop();
    }

    private static int InitializeAudioClient(IntPtr pAudioClient, int sr, int ch)
    {
        IntPtr pWf = Marshal.AllocCoTaskMem(Marshal.SizeOf<WAVEFORMATEX>());
        try
        {
            var wfx = new WAVEFORMATEX
            {
                wFormatTag = 3, // WAVE_FORMAT_IEEE_FLOAT
                nChannels = (ushort)ch,
                nSamplesPerSec = (uint)sr,
                nAvgBytesPerSec = (uint)(sr * ch * 4),
                nBlockAlign = (ushort)(ch * 4),
                wBitsPerSample = 32,
                cbSize = 0,
            };
            Marshal.StructureToPtr(wfx, pWf, false);
            IntPtr* vtbl = *(IntPtr**)pAudioClient;
            var fn = (delegate* unmanaged[Stdcall]<IntPtr, int, uint, long, long, IntPtr, IntPtr, int>)vtbl[3];
            uint flags = AudclntStreamflagsLoopback | AudclntStreamflagsAutoconvertPcm | AudclntStreamflagsSrcDefaultQuality;
            // 100 ms ring buffer (1_000_000 in 100-ns units)
            return fn(pAudioClient, 0, flags, 1_000_000, 0, pWf, IntPtr.Zero);
        }
        finally
        {
            Marshal.FreeCoTaskMem(pWf);
        }
    }

    private static int StartAudioClient(IntPtr p)
        => ((delegate* unmanaged[Stdcall]<IntPtr, int>)(*(IntPtr**)p)[10])(p);

    private static int StopAudioClient(IntPtr p)
        => ((delegate* unmanaged[Stdcall]<IntPtr, int>)(*(IntPtr**)p)[11])(p);

    private static int GetCaptureClient(IntPtr p, out IntPtr pCap)
    {
        var iid = new Guid("C8ADBD64-E71E-48a0-A4DE-185C395CD317");
        IntPtr res = IntPtr.Zero;
        int hr = ((delegate* unmanaged[Stdcall]<IntPtr, Guid*, IntPtr*, int>)(*(IntPtr**)p)[14])(p, &iid, &res);
        pCap = res;
        return hr;
    }

    [DllImport("Mmdevapi.dll", ExactSpelling = true, PreserveSig = true)]
    private static extern int ActivateAudioInterfaceAsync(
        [MarshalAs(UnmanagedType.LPWStr)] string deviceInterfacePath,
        ref Guid riid,
        ref PROPVARIANT_BLOB activationParams,
        [MarshalAs(UnmanagedType.Interface)] IActivateAudioInterfaceCompletionHandler completionHandler,
        out IntPtr activationOperation);

    [StructLayout(LayoutKind.Sequential)]
    private struct AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS
    {
        public uint TargetProcessId;
        public uint ProcessLoopbackMode;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct AUDIOCLIENT_ACTIVATION_PARAMS
    {
        public uint ActivationType;
        public AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS ProcessLoopbackParams;
    }

    [StructLayout(LayoutKind.Explicit, Size = 24)]
    private struct PROPVARIANT_BLOB
    {
        [FieldOffset(0)] public ushort vt;
        [FieldOffset(8)] public uint cbSize;
        [FieldOffset(16)] public IntPtr pBlobData;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct WAVEFORMATEX
    {
        public ushort wFormatTag;
        public ushort nChannels;
        public uint nSamplesPerSec;
        public uint nAvgBytesPerSec;
        public ushort nBlockAlign;
        public ushort wBitsPerSample;
        public ushort cbSize;
    }

    [ComImport, Guid("41D949AB-9862-444A-80F6-C261334DA5EB"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface IActivateAudioInterfaceCompletionHandler
    {
        [PreserveSig]
        int ActivateCompleted([MarshalAs(UnmanagedType.Interface)] IActivateAudioInterfaceAsyncOperation activateOperation);
    }

    [ComImport, Guid("72A22D78-CDE4-431D-B8CC-843A71199B6D"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface IActivateAudioInterfaceAsyncOperation
    {
        [PreserveSig]
        int GetActivateResult(out int activateResult, out IntPtr activatedInterface);
    }

    private sealed class ActivationHandler : IActivateAudioInterfaceCompletionHandler
    {
        public ManualResetEventSlim Done { get; } = new(false);
        public int ResultHr { get; private set; } = -1;
        public IntPtr AudioClientPtr { get; private set; }

        public int ActivateCompleted(IActivateAudioInterfaceAsyncOperation activateOperation)
        {
            activateOperation.GetActivateResult(out int hr, out IntPtr ptr);
            ResultHr = hr;
            AudioClientPtr = ptr;
            Done.Set();
            return 0;
        }
    }
}

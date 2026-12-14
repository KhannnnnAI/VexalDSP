using System;
using System.Runtime.InteropServices;
using System.Threading;

namespace VexalDSP.Studio.Services;

/// <summary>
/// Ultra-Low-Latency (< 10 ms) Event-Driven Windows Per-Process Loopback Capture
/// (`AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS` + `AUDCLNT_STREAMFLAGS_EVENTCALLBACK` + MMCSS `"Pro Audio"`).
///
/// Supports BOTH:
/// - `IncludeTargetProcessTree` (`mode = 0`): captures ONLY a selected application's process tree (Spotify, Chrome, etc.)
/// - `ExcludeTargetProcessTree` (`mode = 1`): captures all system audio except VexalDSP itself (zero feedback loop)
///
/// Zero heap allocations inside the capture loop: passes raw unmanaged float32 stereo pointer + frame count
/// directly to the consumer (`Action<nint, int>`) so Rust `live_engine_push_input` copies in-place!
/// </summary>
public sealed unsafe class PerProcessLoopbackCapture : IDisposable
{
    private const string VirtualAudioDeviceProcessLoopback = "VAD\\Process_Loopback";
    private const uint AudclntActivationTypeProcessLoopback = 1;
    private const uint ProcessLoopbackModeIncludeTargetProcessTree = 0;
    private const uint ProcessLoopbackModeExcludeTargetProcessTree = 1;

    private const uint AudclntStreamflagsLoopback = 0x00020000u;
    private const uint AudclntStreamflagsEventCallback = 0x00040000u;
    private const uint AudclntStreamflagsAutoconvertPcm = 0x80000000u;
    private const uint AudclntStreamflagsSrcDefaultQuality = 0x08000000u;
    private const uint AudclntBufferflagsSilent = 0x2u;

    private IntPtr _pAudioClient;
    private IntPtr _pCaptureClient;
    private IntPtr _hEvent;
    private bool _eventDrivenActive;
    private Thread? _captureThread;
    private volatile bool _running;
    private bool _disposed;

    public int SampleRate { get; }
    public int Channels { get; } = 2;
    public uint TargetPid { get; }
    public bool IncludeMode { get; }
    public bool IsRunning => _running;
    public bool IsEventDriven => _eventDrivenActive;

    /// <summary>
    /// Zero-allocation unmanaged packet callback: `(float* interleavedStereoPtr, int frames)`.
    /// Note: pointer is valid only for the duration of the callback!
    /// </summary>
    public event Action<nint, int>? RawPacketAvailable;

    /// <summary>
    /// Optional managed callback reusing a single pre-allocated scratch array `(float[] scratch, int floatCount)`.
    /// </summary>
    public event Action<float[], int>? SamplesAvailable;

    public PerProcessLoopbackCapture(int sampleRate = 44100, uint targetPid = 0, bool includeMode = false)
    {
        SampleRate = Math.Max(8000, sampleRate);
        IncludeMode = includeMode && targetPid != 0;
        TargetPid = IncludeMode ? targetPid : (uint)Environment.ProcessId;
    }

    public bool Start(out string? error)
    {
        error = null;
        if (_running) return true;
        if (!OperatingSystem.IsWindowsVersionAtLeast(10, 0, 20348))
        {
            error = "Windows build < 20348 không hỗ trợ Per-Process Loopback.";
            return false;
        }

        var iidAudioClient = new Guid("1CB9AD4C-DBFA-4c32-B178-C2F568A703B2");
        var actParams = new AUDIOCLIENT_ACTIVATION_PARAMS
        {
            ActivationType = AudclntActivationTypeProcessLoopback,
            ProcessLoopbackParams = new AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS
            {
                TargetProcessId = TargetPid,
                ProcessLoopbackMode = IncludeMode
                    ? ProcessLoopbackModeIncludeTargetProcessTree
                    : ProcessLoopbackModeExcludeTargetProcessTree,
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

            if (hr != 0 || !handler.Done.Wait(4000) || handler.ResultHr != 0 || handler.AudioClientPtr == IntPtr.Zero)
            {
                error = $"ActivateAudioInterfaceAsync thất bại (HR=0x{(hr != 0 ? hr : handler.ResultHr):X8}).";
                return false;
            }

            _pAudioClient = handler.AudioClientPtr;

            // Try Event-Driven 10 ms WASAPI buffer first, then 20 ms, then non-event fallback
            int initHr = InitializeAudioClient(_pAudioClient, SampleRate, Channels, useEventCallback: true, bufferDuration100Ns: 100_000);
            if (initHr != 0)
                initHr = InitializeAudioClient(_pAudioClient, SampleRate, Channels, useEventCallback: true, bufferDuration100Ns: 200_000);
            if (initHr == 0)
            {
                _hEvent = CreateEventW(IntPtr.Zero, false, false, null);
                if (_hEvent != IntPtr.Zero && SetEventHandle(_pAudioClient, _hEvent) == 0)
                {
                    _eventDrivenActive = true;
                }
                else
                {
                    if (_hEvent != IntPtr.Zero) { CloseHandle(_hEvent); _hEvent = IntPtr.Zero; }
                    _eventDrivenActive = false;
                }
            }
            else
            {
                _eventDrivenActive = false;
                initHr = InitializeAudioClient(_pAudioClient, SampleRate, Channels, useEventCallback: false, bufferDuration100Ns: 200_000);
                if (initHr != 0)
                {
                    error = $"IAudioClient.Initialize thất bại (HR=0x{initHr:X8}).";
                    ReleaseCom();
                    return false;
                }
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
                Name = IncludeMode ? $"PerProcLoopback_PID_{TargetPid}" : "PerProcLoopback_ExcludeSelf",
                IsBackground = true,
                Priority = ThreadPriority.Highest,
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
        // Elevate thread with Windows MMCSS "Pro Audio" for deterministic < 10 ms scheduling
        uint taskIdx = 0;
        IntPtr mmcssHandle = IntPtr.Zero;
        try { mmcssHandle = AvSetMmThreadCharacteristicsW("Pro Audio", ref taskIdx); } catch { }

        // Pre-allocated zero-allocation buffers (never resized in normal operation)
        float[] managedScratch = new float[8192 * 2];
        float[] silenceBuf = new float[4096 * 2];

        IntPtr* vtbl = *(IntPtr**)_pCaptureClient;
        var getNext = (delegate* unmanaged[Stdcall]<IntPtr, uint*, int>)vtbl[5];
        var getBuf = (delegate* unmanaged[Stdcall]<IntPtr, IntPtr*, uint*, uint*, ulong*, ulong*, int>)vtbl[3];
        var relBuf = (delegate* unmanaged[Stdcall]<IntPtr, uint, int>)vtbl[4];

        try
        {
            fixed (float* pSilence = silenceBuf)
            {
                while (_running)
                {
                    if (_eventDrivenActive && _hEvent != IntPtr.Zero)
                    {
                        WaitForSingleObject(_hEvent, 25);
                        if (!_running) break;
                    }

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

                        int frames = (int)numFrames;
                        int floatCount = frames * Channels;
                        if (frames > 0)
                        {
                            gotAny = true;
                            bool isSilent = (flags & AudclntBufferflagsSilent) != 0 || dataPtr == IntPtr.Zero;

                            var rawCb = RawPacketAvailable;
                            if (rawCb is not null)
                            {
                                try
                                {
                                    if (isSilent)
                                    {
                                        int rem = frames;
                                        int chunkMax = silenceBuf.Length / Channels;
                                        while (rem > 0)
                                        {
                                            int n = Math.Min(rem, chunkMax);
                                            rawCb((nint)pSilence, n);
                                            rem -= n;
                                        }
                                    }
                                    else
                                    {
                                        rawCb(dataPtr, frames);
                                    }
                                }
                                catch { }
                            }

                            var managedCb = SamplesAvailable;
                            if (managedCb is not null)
                            {
                                if (managedScratch.Length < floatCount)
                                    managedScratch = new float[floatCount];
                                if (isSilent)
                                    Array.Clear(managedScratch, 0, floatCount);
                                else
                                    Marshal.Copy(dataPtr, managedScratch, 0, floatCount);
                                try { managedCb(managedScratch, floatCount); } catch { }
                            }
                        }

                        relBuf(_pCaptureClient, numFrames);
                    }

                    if (!_eventDrivenActive && !gotAny)
                        Thread.Sleep(2);
                }
            }
        }
        finally
        {
            if (mmcssHandle != IntPtr.Zero)
            {
                try { AvRevertMmThreadCharacteristics(mmcssHandle); } catch { }
            }
        }
    }

    public void Stop()
    {
        _running = false;
        if (_hEvent != IntPtr.Zero)
        {
            try { SetEvent(_hEvent); } catch { }
        }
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
        if (_hEvent != IntPtr.Zero)
        {
            try { CloseHandle(_hEvent); } catch { }
            _hEvent = IntPtr.Zero;
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        Stop();
    }

    private static int InitializeAudioClient(IntPtr pAudioClient, int sr, int ch, bool useEventCallback, long bufferDuration100Ns = 200_000)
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
            if (useEventCallback)
                flags |= AudclntStreamflagsEventCallback;
            return fn(pAudioClient, 0, flags, bufferDuration100Ns, 0, pWf, IntPtr.Zero);
        }
        finally
        {
            Marshal.FreeCoTaskMem(pWf);
        }
    }

    private static int StartAudioClient(IntPtr p) => ((delegate* unmanaged[Stdcall]<IntPtr, int>)(*(IntPtr**)p)[10])(p);
    private static int StopAudioClient(IntPtr p) => ((delegate* unmanaged[Stdcall]<IntPtr, int>)(*(IntPtr**)p)[11])(p);
    private static int SetEventHandle(IntPtr p, IntPtr hEvt) => ((delegate* unmanaged[Stdcall]<IntPtr, IntPtr, int>)(*(IntPtr**)p)[13])(p, hEvt);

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

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern IntPtr CreateEventW(IntPtr lpEventAttributes, bool bManualReset, bool bInitialState, string? lpName);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern uint WaitForSingleObject(IntPtr hHandle, uint dwMilliseconds);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool SetEvent(IntPtr hEvent);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool CloseHandle(IntPtr hObject);

    [DllImport("avrt.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern IntPtr AvSetMmThreadCharacteristicsW(string taskName, ref uint taskIndex);

    [DllImport("avrt.dll", SetLastError = true)]
    private static extern bool AvRevertMmThreadCharacteristics(IntPtr avrtHandle);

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

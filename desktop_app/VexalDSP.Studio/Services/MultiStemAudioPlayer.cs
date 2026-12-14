using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using VexalDSP.Studio.Interop;
using VexalDSP.Studio.Models;
using NAudio.CoreAudioApi;
using NAudio.Wave;

namespace VexalDSP.Studio.Services;

/// <summary>
/// Dedicated Zero-Latency Progressive Multi-Stem Audio Engine for Module 2 (`TAB SAMPLES`).
/// - Sample-accurate synchronized playback across 2–6 stereo stems + Phase-Exact Residual
/// - Supports Progressive Chunk Appending (starts playing after Chunk 0 in ~1.5-2s while chunks 1..N decode in background!)
/// - Powered by Rust `NativeStemMixerHandle` (`vexaldsp_ffi.dll`, 12 ms click-free cosine ramp on Mute/Solo/Kill/Gain/Pan)
/// - Built-in A-B Region Loop + Instant One-Shot Sample Pad Audition!
/// </summary>
public sealed class MultiStemAudioPlayer : IDisposable
{
    private readonly object _lock = new();
    private IWavePlayer? _output;
    private MMDevice? _mmDevice;
    private MultiStemProvider? _provider;
    private bool _disposed;

    public event Action<FfiStemMixerMeters>? MetersUpdated;
    public event Action? PlaybackStateChanged;

    public bool IsLoaded
    {
        get { lock (_lock) return _provider is not null && _provider.ReadyFrames > 0; }
    }

    public bool IsPlaying
    {
        get { lock (_lock) return _output?.PlaybackState == PlaybackState.Playing; }
    }

    public TimeSpan CurrentTime
    {
        get { lock (_lock) return _provider?.CurrentTime ?? TimeSpan.Zero; }
    }

    public TimeSpan ReadyTime
    {
        get { lock (_lock) return _provider?.ReadyTime ?? TimeSpan.Zero; }
    }

    public TimeSpan TotalTime
    {
        get { lock (_lock) return _provider?.TotalTime ?? TimeSpan.Zero; }
    }

    public double ProgressRatio
    {
        get
        {
            lock (_lock)
            {
                if (_provider is null || _provider.TotalTime.TotalSeconds <= 0.01) return 0.0;
                return Math.Clamp(_provider.CurrentTime.TotalSeconds / _provider.TotalTime.TotalSeconds, 0.0, 1.0);
            }
        }
    }

    public double ReadyRatio
    {
        get
        {
            lock (_lock)
            {
                if (_provider is null || _provider.TotalTime.TotalSeconds <= 0.01) return 0.0;
                return Math.Clamp(_provider.ReadyTime.TotalSeconds / _provider.TotalTime.TotalSeconds, 0.0, 1.0);
            }
        }
    }

    /// <summary>
    /// Start a progressive multi-stem playback session before all chunks have finished separating.
    /// </summary>
    public void BeginProgressiveSession(
        int sampleRate,
        double totalDurationSec,
        IReadOnlyList<string> stemIds,
        AudioOutputRoutingConfig? routing = null)
    {
        lock (_lock)
        {
            StopAndReleaseInternal();
            var prov = new MultiStemProvider(
                sampleRate,
                totalDurationSec,
                stemIds,
                m => MetersUpdated?.Invoke(m));
            InitOutputLocked(prov, routing);
        }
        PlaybackStateChanged?.Invoke();
    }

    /// <summary>
    /// Append a newly separated progressive chunk (e.g. 10s WAVs) seamlessly without interrupting playback!
    /// </summary>
    public void AppendChunkFiles(Dictionary<string, string> stemPathsById, string? residualPath)
    {
        MultiStemProvider? prov;
        lock (_lock) prov = _provider;
        if (prov is null) return;

        var stemArrays = new float[prov.StemIds.Count][];
        int frames = 0;

        for (int i = 0; i < prov.StemIds.Count; i++)
        {
            string id = prov.StemIds[i];
            if (stemPathsById.TryGetValue(id, out string? p) && File.Exists(p))
            {
                stemArrays[i] = ReadStereoFloat32Wav(p, prov.SampleRate, out int f);
                if (frames == 0) frames = f;
            }
        }

        if (frames <= 0) return;

        for (int i = 0; i < stemArrays.Length; i++)
            stemArrays[i] ??= new float[frames * 2];

        float[]? resArr = null;
        if (!string.IsNullOrWhiteSpace(residualPath) && File.Exists(residualPath))
            resArr = ReadStereoFloat32Wav(residualPath, prov.SampleRate, out _);

        prov.AppendChunk(stemArrays, resArr, frames);
        PlaybackStateChanged?.Invoke();
    }

    /// <summary>
    /// Load finalized full-track stem files into synchronized memory blocks (preserves current playback position if desired).
    /// </summary>
    public async Task LoadFinalStemsAsync(
        StemSeparationResponse response,
        AudioOutputRoutingConfig? routing = null,
        bool autoPlay = false)
    {
        int sr = Math.Max(8000, response.SampleRate);
        var ids = new List<string>(response.Stems.Count);
        foreach (var s in response.Stems) ids.Add(s.Id);

        var loaded = await Task.Run(() =>
        {
            var arrays = new float[response.Stems.Count][];
            int minFrames = int.MaxValue;
            for (int i = 0; i < response.Stems.Count; i++)
            {
                arrays[i] = ReadStereoFloat32Wav(response.Stems[i].Path, sr, out int f);
                if (f < minFrames) minFrames = f;
            }
            if (minFrames == int.MaxValue || minFrames <= 0) minFrames = 0;

            float[]? resArr = null;
            if (!string.IsNullOrWhiteSpace(response.ResidualPath) && File.Exists(response.ResidualPath))
                resArr = ReadStereoFloat32Wav(response.ResidualPath, sr, out _);
            return (arrays, resArr, minFrames);
        });

        if (loaded.minFrames <= 0) return;

        lock (_lock)
        {
            bool wasPlaying = _output?.PlaybackState == PlaybackState.Playing;
            TimeSpan prevPos = _provider?.CurrentTime ?? TimeSpan.Zero;
            var prevStates = _provider?.CaptureChannelStates();

            StopAndReleaseInternal();
            var prov = new MultiStemProvider(
                sr,
                response.DurationSec,
                ids,
                m => MetersUpdated?.Invoke(m));
            prov.AppendChunk(loaded.arrays, loaded.resArr, loaded.minFrames);

            if (prevStates is not null)
            {
                for (int i = 0; i < Math.Min(prevStates.Length, ids.Count); i++)
                {
                    var st = prevStates[i];
                    prov.SetChannelState(i, st.Muted, st.Solo, st.Kill, st.GainDb, st.Pan);
                }
            }
            if (prevPos > TimeSpan.Zero && prevPos < prov.ReadyTime)
                prov.SeekSeconds(prevPos.TotalSeconds);

            InitOutputLocked(prov, routing);
            if (autoPlay || wasPlaying)
                _output?.Play();
        }
        PlaybackStateChanged?.Invoke();
    }

    public void Play()
    {
        lock (_lock)
        {
            if (_output is null || _provider is null || _provider.ReadyFrames <= 0) return;
            _provider.ClearOneShotAudition();
            if (_provider.CurrentTime >= _provider.ReadyTime - TimeSpan.FromMilliseconds(80))
                _provider.SeekSeconds(0);
            _output.Play();
        }
        PlaybackStateChanged?.Invoke();
    }

    public void Pause()
    {
        lock (_lock)
        {
            _output?.Pause();
        }
        PlaybackStateChanged?.Invoke();
    }

    public void TogglePlayPause()
    {
        if (IsPlaying) Pause();
        else Play();
    }

    public void Stop()
    {
        lock (_lock)
        {
            _output?.Pause();
            _provider?.ClearOneShotAudition();
            _provider?.SeekSeconds(0);
        }
        PlaybackStateChanged?.Invoke();
    }

    public void SeekRatio(double ratio)
    {
        lock (_lock)
        {
            if (_provider is null || _provider.TotalTime.TotalSeconds <= 0.01) return;
            double sec = Math.Clamp(ratio, 0.0, 0.998) * _provider.TotalTime.TotalSeconds;
            _provider.SeekSeconds(sec);
        }
    }

    public void SeekSeconds(double seconds)
    {
        lock (_lock) _provider?.SeekSeconds(seconds);
    }

    public void SetChannelState(int idx, bool muted, bool solo, bool kill, float gainDb, float pan)
    {
        lock (_lock) _provider?.SetChannelState(idx, muted, solo, kill, gainDb, pan);
    }

    public void SetResidualMode(int mode)
    {
        lock (_lock) _provider?.SetResidualMode(mode);
    }

    public void SetLoop(bool enabled, double startSec, double endSec)
    {
        lock (_lock) _provider?.SetLoop(enabled, startSec, endSec);
    }

    /// <summary>
    /// Hot-swap the playback device (`Headphones` / `Speakers` / `USB DAC` / `ASIO`) seamlessly mid-playback
    /// while preserving exact playhead position, loaded stem chunks, and all Mute/Solo/Gain states!
    /// </summary>
    public void ApplyAudioRouting(AudioOutputRoutingConfig routing)
    {
        lock (_lock)
        {
            if (_provider is null) return;
            bool wasPlaying = _output?.PlaybackState == PlaybackState.Playing;
            try { _output?.Stop(); } catch { }
            try { _output?.Dispose(); } catch { }
            try { _mmDevice?.Dispose(); } catch { }
            _output = null;
            _mmDevice = null;

            InitOutputLocked(_provider, routing);
            if (wasPlaying)
                _output?.Play();
        }
        PlaybackStateChanged?.Invoke();
    }

    /// <summary>
    /// Instantly audition a single sample slice (either one specific stem or the current active stem mix).
    /// Stops cleanly at `endSec` without altering the user's permanent Mute/Solo states!
    /// </summary>
    public void AuditionSlice(int? soloStemIndex, double startSec, double endSec)
    {
        lock (_lock)
        {
            if (_output is null || _provider is null || _provider.ReadyFrames <= 0) return;
            _provider.TriggerOneShotAudition(soloStemIndex, startSec, endSec);
            if (_output.PlaybackState != PlaybackState.Playing)
                _output.Play();
        }
        PlaybackStateChanged?.Invoke();
    }

    private void InitOutputLocked(MultiStemProvider prov, AudioOutputRoutingConfig? routing)
    {
        int lat = Math.Clamp(routing?.LatencyMs ?? 25, 10, 120);
        MMDevice? mm = AudioDeviceEnumeratorService.ResolveWasapiDevice(routing?.MasterDeviceId);
        IWavePlayer output;

        if (routing?.DriverMode == AudioDriverMode.Asio && !string.IsNullOrWhiteSpace(routing.AsioDriverName))
        {
            try
            {
                var asio = new AsioOut(routing.AsioDriverName) { ChannelOffset = Math.Max(0, routing.AsioChannelOffset) };
                asio.Init(prov);
                output = asio;
                mm?.Dispose();
                mm = null;
            }
            catch
            {
                output = CreateWasapiOrWaveOut(prov, ref mm, lat);
            }
        }
        else
        {
            output = CreateWasapiOrWaveOut(prov, ref mm, lat);
        }

        _provider = prov;
        _output = output;
        _mmDevice = mm;
    }

    private static IWavePlayer CreateWasapiOrWaveOut(ISampleProvider prov, ref MMDevice? mm, int lat)
    {
        if (mm is not null)
        {
            try
            {
                var w = new WasapiOut(mm, AudioClientShareMode.Shared, useEventSync: true, latency: lat);
                w.Init(prov);
                return w;
            }
            catch
            {
                mm.Dispose();
                mm = null;
            }
        }
        try
        {
            var w = new WasapiOut(AudioClientShareMode.Shared, useEventSync: true, latency: Math.Max(25, lat));
            w.Init(prov);
            return w;
        }
        catch
        {
            var wo = new WaveOutEvent { DesiredLatency = Math.Max(48, lat), NumberOfBuffers = 3 };
            wo.Init(prov);
            return wo;
        }
    }

    private static float[] ReadStereoFloat32Wav(string path, int expectedSr, out int frames)
    {
        using var reader = new AudioFileReader(path);
        ISampleProvider src = reader;
        if (src.WaveFormat.Channels == 1)
            src = new NAudio.Wave.SampleProviders.MonoToStereoSampleProvider(src);
        if (src.WaveFormat.SampleRate != expectedSr)
            src = new NAudio.Wave.SampleProviders.WdlResamplingSampleProvider(src, expectedSr);

        var list = new List<float>(Math.Max(16384, (int)(reader.Length / 2)));
        float[] tmp = new float[16384];
        int read;
        while ((read = src.Read(tmp, 0, tmp.Length)) > 0)
        {
            for (int i = 0; i < read; i++)
                list.Add(tmp[i]);
        }
        frames = list.Count / 2;
        return list.ToArray();
    }

    private void StopAndReleaseInternal()
    {
        try { _output?.Stop(); } catch { }
        try { _output?.Dispose(); } catch { }
        try { _mmDevice?.Dispose(); } catch { }
        try { _provider?.Dispose(); } catch { }
        _output = null;
        _mmDevice = null;
        _provider = null;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        lock (_lock) StopAndReleaseInternal();
    }

    private sealed class MultiStemProvider : ISampleProvider, IDisposable
    {
        private sealed class ChunkBlock
        {
            public required long StartFrame;
            public required int Frames;
            public required float[][] Stems;
            public float[]? Residual;
        }

        private readonly object _chunkLock = new();
        private readonly object _mixerLock = new();
        private readonly List<ChunkBlock> _chunks = new();
        private readonly NativeStemMixerHandle? _mixer;
        private readonly Action<FfiStemMixerMeters> _onMeters;
        private readonly (bool Muted, bool Solo, bool Kill, float GainDb, float Pan)[] _states =
            new (bool, bool, bool, float, float)[8];

        private long _readyFrames;
        private long _playheadFrame;
        private readonly long _totalFrames;

        // A-B Region Loop
        private volatile bool _loopEnabled;
        private long _loopStartFrame;
        private long _loopEndFrame;

        // One-Shot Sample Pad Audition
        private volatile bool _auditionActive;
        private int? _auditionSoloStem;
        private long _auditionEndFrame;

        private float[] _mixScratch = new float[4096 * 2];

        public int SampleRate { get; }
        public IReadOnlyList<string> StemIds { get; }
        public WaveFormat WaveFormat { get; }
        public long ReadyFrames => Interlocked.Read(ref _readyFrames);
        public TimeSpan CurrentTime => TimeSpan.FromSeconds(Interlocked.Read(ref _playheadFrame) / (double)SampleRate);
        public TimeSpan ReadyTime => TimeSpan.FromSeconds(ReadyFrames / (double)SampleRate);
        public TimeSpan TotalTime => TimeSpan.FromSeconds(Math.Max(_totalFrames, ReadyFrames) / (double)SampleRate);

        public MultiStemProvider(
            int sampleRate,
            double totalDurationSec,
            IReadOnlyList<string> stemIds,
            Action<FfiStemMixerMeters> onMeters)
        {
            SampleRate = Math.Max(8000, sampleRate);
            StemIds = stemIds;
            _totalFrames = Math.Max(1, (long)Math.Round(Math.Max(0.1, totalDurationSec) * SampleRate));
            WaveFormat = WaveFormat.CreateIeeeFloatWaveFormat(SampleRate, 2);
            _onMeters = onMeters;

            _mixer = NativeDspInterop.IsAvailable
                ? new NativeStemMixerHandle(SampleRate, Math.Clamp(stemIds.Count, 1, 8))
                : null;
            if (_mixer is { IsInvalid: false })
                NativeDspInterop.stem_mixer_set_residual_mode(_mixer.DangerousGetHandle(), 1);
        }

        public (bool Muted, bool Solo, bool Kill, float GainDb, float Pan)[] CaptureChannelStates()
        {
            lock (_mixerLock)
                return (ValueTuple<bool, bool, bool, float, float>[])_states.Clone();
        }

        public void AppendChunk(float[][] stemArrays, float[]? residual, int frames)
        {
            lock (_chunkLock)
            {
                long start = _readyFrames;
                _chunks.Add(new ChunkBlock
                {
                    StartFrame = start,
                    Frames = frames,
                    Stems = stemArrays,
                    Residual = residual,
                });
                Interlocked.Exchange(ref _readyFrames, start + frames);
            }
        }

        public void SeekSeconds(double seconds)
        {
            long ready = ReadyFrames;
            long target = (long)Math.Round(Math.Max(0.0, seconds) * SampleRate);
            if (ready > 0) target = Math.Clamp(target, 0, Math.Max(0, ready - 1));
            else target = 0;
            Interlocked.Exchange(ref _playheadFrame, target);
        }

        public void SetChannelState(int idx, bool muted, bool solo, bool kill, float gainDb, float pan)
        {
            if (idx < 0 || idx >= 8) return;
            lock (_mixerLock)
            {
                _states[idx] = (muted, solo, kill, gainDb, pan);
                if (!_auditionActive)
                    PushChannelToNativeLocked(idx, muted, solo, kill, gainDb, pan);
            }
        }

        public void SetResidualMode(int mode)
        {
            lock (_mixerLock)
            {
                if (_mixer is { IsInvalid: false })
                    NativeDspInterop.stem_mixer_set_residual_mode(_mixer.DangerousGetHandle(), mode);
            }
        }

        public void SetLoop(bool enabled, double startSec, double endSec)
        {
            long a = (long)Math.Round(Math.Max(0.0, startSec) * SampleRate);
            long b = (long)Math.Round(Math.Max(startSec + 0.1, endSec) * SampleRate);
            _loopStartFrame = a;
            _loopEndFrame = b;
            _loopEnabled = enabled && b > a + 128;
        }

        public void TriggerOneShotAudition(int? soloStemIdx, double startSec, double endSec)
        {
            long a = (long)Math.Round(Math.Max(0.0, startSec) * SampleRate);
            long b = (long)Math.Round(Math.Max(startSec + 0.04, endSec) * SampleRate);
            lock (_mixerLock)
            {
                _auditionSoloStem = soloStemIdx;
                _auditionEndFrame = b;
                _auditionActive = true;
                if (soloStemIdx.HasValue)
                {
                    for (int i = 0; i < StemIds.Count; i++)
                        PushChannelToNativeLocked(i, muted: i != soloStemIdx.Value, solo: i == soloStemIdx.Value, kill: false, gainDb: 0f, pan: 0f);
                }
                else
                {
                    RestoreNativeStatesLocked();
                }
            }
            Interlocked.Exchange(ref _playheadFrame, a);
        }

        public void ClearOneShotAudition()
        {
            if (!_auditionActive) return;
            lock (_mixerLock)
            {
                _auditionActive = false;
                _auditionSoloStem = null;
                RestoreNativeStatesLocked();
            }
        }

        private void PushChannelToNativeLocked(int idx, bool muted, bool solo, bool kill, float gainDb, float pan)
        {
            if (_mixer is { IsInvalid: false })
                NativeDspInterop.stem_mixer_set_channel(_mixer.DangerousGetHandle(), idx, muted ? 1 : 0, solo ? 1 : 0, kill ? 1 : 0, gainDb, pan);
        }

        private void RestoreNativeStatesLocked()
        {
            for (int i = 0; i < StemIds.Count; i++)
            {
                var s = _states[i];
                PushChannelToNativeLocked(i, s.Muted, s.Solo, s.Kill, s.GainDb, s.Pan);
            }
        }

        public int Read(float[] buffer, int offset, int count)
        {
            int reqFrames = count / 2;
            if (reqFrames <= 0) return 0;

            Array.Clear(buffer, offset, reqFrames * 2);
            long ready = ReadyFrames;
            if (ready <= 0) return reqFrames * 2;

            int writtenFrames = 0;
            FfiStemMixerMeters lastMeters = default;

            while (writtenFrames < reqFrames)
            {
                long pos = Interlocked.Read(ref _playheadFrame);

                // Handle One-Shot Sample Pad end
                if (_auditionActive && pos >= _auditionEndFrame)
                {
                    ClearOneShotAudition();
                    break;
                }

                // Handle A-B Loop wrap
                if (!_auditionActive && _loopEnabled && pos >= _loopEndFrame && _loopEndFrame <= ready)
                {
                    pos = Math.Clamp(_loopStartFrame, 0, Math.Max(0, ready - 1));
                    Interlocked.Exchange(ref _playheadFrame, pos);
                }

                if (pos >= ready)
                {
                    // Reached end of currently separated audio (progressive tail or EOF): emit silence cleanly
                    break;
                }

                ChunkBlock? blk = FindChunkAt(pos);
                if (blk is null) break;

                int localOffset = (int)(pos - blk.StartFrame);
                int availInChunk = blk.Frames - localOffset;
                int stepFrames = Math.Min(reqFrames - writtenFrames, availInChunk);

                if (_auditionActive && pos + stepFrames > _auditionEndFrame)
                    stepFrames = Math.Max(1, (int)(_auditionEndFrame - pos));
                else if (!_auditionActive && _loopEnabled && pos < _loopEndFrame && pos + stepFrames > _loopEndFrame)
                    stepFrames = Math.Max(1, (int)(_loopEndFrame - pos));

                if (_mixScratch.Length < stepFrames * 2)
                    _mixScratch = new float[stepFrames * 2];

                lastMeters = MixChunkSegment(blk, localOffset, stepFrames, _mixScratch);
                Array.Copy(_mixScratch, 0, buffer, offset + writtenFrames * 2, stepFrames * 2);

                writtenFrames += stepFrames;
                Interlocked.Exchange(ref _playheadFrame, pos + stepFrames);
            }

            _onMeters(lastMeters);
            return reqFrames * 2;
        }

        private ChunkBlock? FindChunkAt(long frame)
        {
            lock (_chunkLock)
            {
                for (int i = 0; i < _chunks.Count; i++)
                {
                    var c = _chunks[i];
                    if (frame >= c.StartFrame && frame < c.StartFrame + c.Frames)
                        return c;
                }
                return null;
            }
        }

        private unsafe FfiStemMixerMeters MixChunkSegment(ChunkBlock blk, int frameOffset, int frames, float[] outBuf)
        {
            int floatOff = frameOffset * 2;
            int nStems = blk.Stems.Length;
            FfiStemMixerMeters meters = default;

            lock (_mixerLock)
            {
                if (_mixer is { IsInvalid: false })
                {
                    var handles = new GCHandle[nStems];
                    GCHandle resHandle = default;
                    float** ptrs = stackalloc float*[8];
                    try
                    {
                        for (int s = 0; s < nStems; s++)
                        {
                            handles[s] = GCHandle.Alloc(blk.Stems[s], GCHandleType.Pinned);
                            ptrs[s] = (float*)handles[s].AddrOfPinnedObject() + floatOff;
                        }
                        float* resPtr = null;
                        if (blk.Residual is not null && blk.Residual.Length >= (frameOffset + frames) * 2)
                        {
                            resHandle = GCHandle.Alloc(blk.Residual, GCHandleType.Pinned);
                            resPtr = (float*)resHandle.AddrOfPinnedObject() + floatOff;
                        }
                        fixed (float* outPtr = outBuf)
                        {
                            NativeDspInterop.stem_mixer_process(
                                _mixer.DangerousGetHandle(),
                                ptrs,
                                nStems,
                                resPtr,
                                outPtr,
                                frames,
                                &meters);
                        }
                    }
                    finally
                    {
                        for (int s = 0; s < nStems; s++)
                            if (handles[s].IsAllocated) handles[s].Free();
                        if (resHandle.IsAllocated) resHandle.Free();
                    }
                    return meters;
                }
            }

            // Managed fallback
            int floats = frames * 2;
            Array.Clear(outBuf, 0, floats);
            for (int s = 0; s < nStems; s++)
            {
                var st = _states[s];
                bool on = _auditionActive && _auditionSoloStem.HasValue
                    ? (_auditionSoloStem.Value == s)
                    : (!st.Muted && !st.Kill);
                if (!on) continue;
                float g = MathF.Pow(10f, st.GainDb / 20f);
                for (int i = 0; i < floats; i++)
                    outBuf[i] += blk.Stems[s][floatOff + i] * g;
            }
            return meters;
        }

        public void Dispose()
        {
            lock (_mixerLock)
            {
                try { _mixer?.Dispose(); } catch { }
            }
        }
    }
}

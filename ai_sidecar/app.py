import os
import sys
import uuid
import gc
import time
import tempfile
import threading

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import numpy as np
import soundfile as sf

try:
    import vexaldsp_native as _rust_dsp
    _HAS_RUST_DSP = True
except Exception:
    _rust_dsp = None
    _HAS_RUST_DSP = False
from audiosr import (
    super_resolution,
    super_resolution_batch,
    build_model,
    offload_model_to_cpu,
    ensure_model_on_device,
    clear_vram_cache,
    get_igpu_info,
    get_or_init_igpu_engine,
    release_igpu_cache,
    HybridDualGPUScheduler,
)
from edm_postprocess import (
    run_edm_mastering_postprocess,
    repair_sr_spectral_continuity,
    measure_qc_metrics,
    format_qc_markdown,
    create_timestamped_output_dir,
    sanitize_output_name,
)
from audio_inspector import (
    inspect_audio_file,
    deep_tempo_scan,
    compute_bar_aligned_chunk_params,
    warp_audio_to_target_bpm,
)
from hybrid_fusion import (
    inspect_hybrid_pair,
    run_hybrid_visual_fusion,
)
from genre_profiles import (
    DEFAULT_GENRE_ID,
    get_genre_profile,
    suggest_genre_from_inspection,
)

def detect_audio_end(audio, sr, window_size=2048, hop_length=512, threshold_db=-50):
    """Detect the end of actual audio content using RMS energy"""
    import librosa
    # Calculate RMS energy
    rms = librosa.feature.rms(y=audio, frame_length=window_size, hop_length=hop_length)[0]
    
    # Convert to dB
    db = librosa.amplitude_to_db(rms, ref=np.max)
    
    # Find the last frame above threshold
    valid_frames = np.where(db > threshold_db)[0]
    
    if len(valid_frames) > 0:
        last_frame = valid_frames[-1]
        # Convert frame index to sample index
        last_sample = (last_frame + 1) * hop_length
        return last_sample
    return len(audio)

def calculate_amplitude_stats(audio):
    """Calculate amplitude statistics for audio normalization"""
    rms = np.sqrt(np.mean(np.square(audio)))
    peak = np.max(np.abs(audio))
    return rms, peak

def normalize_chunk_amplitude(processed_chunk, original_chunk, sr=48000):
    """
    Normalize processed chunk to match original chunk's Mid-Band (200 Hz - 10 kHz) RMS.
    Avoids the old min(rms_ratio, peak_ratio) bug where a single HiFi-GAN transient spike
    darkened an entire 4-second chunk by -3 dB (creating vertical brightness blocks on Spek).
    """
    import scipy.signal as _sig

    orig = np.asarray(original_chunk, dtype=np.float64)
    proc = np.asarray(processed_chunk, dtype=np.float64)
    if len(proc) < 128 or len(orig) < 128:
        return processed_chunk

    nyq = 0.5 * float(sr)
    if len(proc) > 512 and nyq > 11000.0:
        sos_mid = _sig.butter(3, [200.0 / nyq, 10000.0 / nyq], btype="bandpass", output="sos")
        orig_ref = _sig.sosfilt(sos_mid, orig)
        proc_ref = _sig.sosfilt(sos_mid, proc)
    else:
        orig_ref = orig
        proc_ref = proc

    orig_rms = float(np.sqrt(np.mean(np.square(orig_ref)) + 1e-12))
    proc_rms = float(np.sqrt(np.mean(np.square(proc_ref)) + 1e-12))
    if proc_rms < 1e-8 or orig_rms < 1e-8:
        return processed_chunk

    scale_factor = float(np.clip(orig_rms / proc_rms, 0.55, 1.85))
    out = proc * scale_factor
    # Gentle soft safety knee ONLY for isolated > 0.96 micro-spikes instead of turning down the whole chunk
    abs_o = np.abs(out)
    mask = abs_o > 0.96
    if np.any(mask):
        over = abs_o[mask] - 0.96
        out[mask] = np.sign(out[mask]) * (0.96 + 0.035 * np.tanh(over / 0.035))
    return out.astype(np.float32)

def process_chunk(
    audiosr,
    chunk,
    sr,
    guidance_scale,
    ddim_steps,
    is_last_chunk=False,
    target_length=None,
    step_callback=None,
):
    orig_len = len(chunk)
    # Skip diffusion if chunk is effectively silent
    if orig_len == 0 or np.max(np.abs(chunk)) < 1e-6:
        if step_callback is not None:
            adjusted_ddim_steps = max(1, min(int(ddim_steps), 998))
            step_callback(adjusted_ddim_steps - 1)
        return np.zeros((1, orig_len), dtype=np.float32)

    # Create a temporary directory in the current working directory
    temp_dir = os.path.join(os.getcwd(), "temp_audio")
    os.makedirs(temp_dir, exist_ok=True)
    
    # Create a guaranteed unique temporary file path using uuid
    temp_path = os.path.join(temp_dir, f"chunk_{uuid.uuid4().hex}.wav")
    
    # Pad short chunks to AudioSR's native 5.12s frame so duration & length assertions always hold
    native_chunk_samples = int(round(5.12 * sr))
    if orig_len < native_chunk_samples:
        padded_chunk = np.pad(chunk, (0, native_chunk_samples - orig_len), mode="constant")
    else:
        padded_chunk = chunk

    try:
        # Save chunk to temporary file
        sf.write(temp_path, padded_chunk, sr)
        
        adjusted_ddim_steps = max(1, min(int(ddim_steps), 998))
        
        # Process the chunk
        processed_chunk = super_resolution(
            audiosr,
            temp_path,
            guidance_scale=guidance_scale,
            ddim_steps=adjusted_ddim_steps,
            ddim_callback=step_callback,
        )
        
        # Squeeze to 1D samples and trim back to the exact original chunk length (both at 48kHz)
        result = np.squeeze(processed_chunk)[:orig_len]
        
        # Normalize the processed chunk's amplitude relative to input chunk
        result = normalize_chunk_amplitude(result, chunk)
        
        return result.reshape(1, -1)
    
    finally:
        # Clean up: remove the temporary file safely with retry on Windows
        for attempt in range(5):
            try:
                if os.path.exists(temp_path):
                    os.remove(temp_path)
                break
            except Exception:
                time.sleep(0.05)
                gc.collect()

def _crossfade_reconstruct_channel(
    processed_list,
    original_chunks,
    overlap_size,
    sr,
    cutoff_hz=14500.0,
):
    """
    Phase-aware Split-Band chunk stitching:
    - Below `cutoff_hz` (phase-locked original audio): linear raised-cosine crossfade (0 dB dip).
    - Above `cutoff_hz` (uncorrelated AI high-band phase): Equal-Power sin/cos crossfade
      where sin^2 + cos^2 == 1.0 (completely eliminates the -3.01 dB vertical dark stripes at chunk seams!).
    """
    import scipy.signal as _sig

    nyq = 0.5 * float(sr)
    split_hz = float(np.clip(float(cutoff_hz or 14500.0), 4000.0, nyq * 0.85))
    sos_lp = _sig.butter(4, split_hz / nyq, btype="low", output="sos")

    stitched = []
    for i, (proc_1d, orig_1d) in enumerate(zip(processed_list, original_chunks)):
        orig_len = len(orig_1d)
        chunk_res = np.squeeze(proc_1d)[:orig_len].astype(np.float32, copy=False)
        if len(chunk_res) < orig_len:
            chunk_res = np.pad(chunk_res, (0, orig_len - len(chunk_res)), mode="constant")
        if orig_len > 0 and np.max(np.abs(orig_1d)) >= 1e-6:
            chunk_res = normalize_chunk_amplitude(chunk_res, orig_1d, sr=sr)

        chunk_2d = chunk_res.reshape(1, -1)
        if i > 0 and stitched:
            actual_overlap_size = min(overlap_size, chunk_2d.shape[1], stitched[-1].shape[1])
            if actual_overlap_size > 32:
                t = np.linspace(0.0, 1.0, actual_overlap_size, dtype=np.float64)
                # Correlated low-mid band: raised-cosine linear amplitude sum (w_in + w_out == 1.0)
                lin_in = 0.5 * (1.0 - np.cos(np.pi * t))
                lin_out = 1.0 - lin_in
                # Uncorrelated AI high band: Equal-Power crossfade (ep_in^2 + ep_out^2 == 1.0 -> 0.0 dB dip!)
                ep_in = np.sin(0.5 * np.pi * t)
                ep_out = np.cos(0.5 * np.pi * t)

                prev_ov = stitched[-1][0, -actual_overlap_size:].astype(np.float64)
                curr_ov = chunk_2d[0, :actual_overlap_size].astype(np.float64)

                # Micro-lag phase alignment (±4 samples) on correlated overlap to eliminate subtle phase-dip seams
                best_lag = 0
                if actual_overlap_size >= 256:
                    max_lag = 4
                    ref_s = prev_ov[max_lag:-max_lag]
                    ref_norm = float(np.sqrt(np.sum(ref_s * ref_s)) + 1e-12)
                    best_corr = -1.0
                    for lag in range(-max_lag, max_lag + 1):
                        cand = curr_ov[max_lag + lag : actual_overlap_size - max_lag + lag]
                        c_norm = float(np.sqrt(np.sum(cand * cand)) + 1e-12)
                        c_val = float(np.sum(ref_s * cand)) / (ref_norm * c_norm)
                        if c_val > best_corr:
                            best_corr = c_val
                            best_lag = lag
                    if best_lag != 0 and best_corr > 0.70:
                        if best_lag > 0 and chunk_2d.shape[1] > actual_overlap_size + best_lag:
                            chunk_2d = chunk_2d[:, best_lag:]
                            curr_ov = chunk_2d[0, :actual_overlap_size].astype(np.float64)
                        elif best_lag < 0:
                            pad_n = -best_lag
                            chunk_2d = np.pad(chunk_2d, ((0, 0), (pad_n, 0)), mode="edge")
                            curr_ov = chunk_2d[0, :actual_overlap_size].astype(np.float64)

                prev_lo = _sig.sosfiltfilt(sos_lp, prev_ov)
                curr_lo = _sig.sosfiltfilt(sos_lp, curr_ov)
                prev_hi = prev_ov - prev_lo
                curr_hi = curr_ov - curr_lo

                blended = (prev_lo * lin_out + curr_lo * lin_in) + (prev_hi * ep_out + curr_hi * ep_in)
                stitched[-1][0, -actual_overlap_size:] = blended.astype(np.float32)
                chunk_2d = chunk_2d[:, actual_overlap_size:]
            elif actual_overlap_size > 0:
                t = np.linspace(0.0, 1.0, actual_overlap_size, dtype=np.float32).reshape(1, -1)
                stitched[-1][:, -actual_overlap_size:] = (
                    stitched[-1][:, -actual_overlap_size:] * (1.0 - t) + chunk_2d[:, :actual_overlap_size] * t
                )
                chunk_2d = chunk_2d[:, actual_overlap_size:]

        if chunk_2d.shape[1] > 0:
            stitched.append(chunk_2d)

    if not stitched:
        return np.zeros((1, 0), dtype=np.float32)
    return np.concatenate(stitched, axis=1)


def compute_auto_upscale_freqs(
    true_ceiling_hz: float,
    max_cutoff_hz: float = 15500.0,
    is_lossy_container: bool = False,
):
    """
    Compute optimal track-wide AudioSR input cutoff & Phase 2 Seamless Crossover from the
    measured True Spectral Ceiling of the input track:
    - Lossy containers (.m4a/.aac/.mp3/.ogg/.opus) often exhibit adaptive psychoacoustic bandwidth
      switching (e.g. AAC peaks at 20 kHz on transients while rolling off sharply at 15.8–17.3 kHz).
      Locking them cleanly around <= 15.2 kHz crossover avoids leaving a dark AAC skirt below crossover!
    - True Lossless sources (>= 20.5 kHz ceiling, WAV/FLAC/AIFF) preserve original highs up to ~17.2 kHz.
    """
    ceil_val = float(true_ceiling_hz) if (true_ceiling_hz is not None and float(true_ceiling_hz) > 2000.0) else 16000.0
    if (not is_lossy_container) and ceil_val >= 20500.0:
        cap_in = float(np.clip(max(float(max_cutoff_hz), 17800.0), 8000.0, 18000.0))
    else:
        cap_in = float(np.clip(float(max_cutoff_hz), 8000.0, 15800.0))
    input_cutoff_hz = float(np.clip(round((ceil_val * 0.90) / 100.0) * 100.0, 4000.0, cap_in))
    auto_crossover_hz = float(np.clip(round((input_cutoff_hz - 800.0) / 100.0) * 100.0, 6000.0, cap_in - 800.0))
    return input_cutoff_hz, auto_crossover_hz


def process_audio_channels_dual_gpu(
    audiosr,
    channels_to_process,
    sr,
    guidance_scale,
    ddim_steps,
    progress=None,
    chunk_duration=5.12,
    overlap_duration=1.54,
    hybrid_dual_gpu=True,
    chunk_batch_size=6,
    sampler_type="ddim",
    vocoder_precision="fp16_hybrid",
    seed=42,
    input_cutoff_hz=None,
):
    """
    Process 1 or 2 audio channels simultaneously with Always-On 100% Dual-GPU acceleration:
    - RTX 4060 (CUDA): Batched CFG + Multi-Chunk/Stereo Batching + channels_last
    - Intel UHD (OpenVINO iGPU): Async Fast-Latent Work-Stealing with coherent Stereo seeds
    - Overlap-Add 25%–50% (`1.10s–2.56s`) with Hann / Raised-Cosine windowing
    """
    chunk_duration = float(np.clip(chunk_duration, 3.0, 5.12))
    chunk_size = int(round(chunk_duration * sr))
    max_ov = min(2.56, chunk_duration * 0.50)
    overlap_duration = float(np.clip(overlap_duration, 0.25, max_ov))
    overlap_size = int(round(overlap_duration * sr))
    stride = max(1, chunk_size - overlap_size)
    adjusted_ddim_steps = max(1, min(int(ddim_steps), 998))

    # Slice every channel into chunks up front
    per_ch_raw_chunks = []
    for ch_idx, ch_audio in enumerate(channels_to_process):
        total_samples = len(ch_audio)
        if total_samples <= chunk_size:
            num_chunks = 1
        else:
            num_chunks = 1 + int(np.ceil((total_samples - chunk_size) / stride))
        ch_list = []
        for i in range(num_chunks):
            start = i * stride
            end = min(start + chunk_size, total_samples)
            seg = ch_audio[start:end]
            if len(seg) == 0:
                break
            ch_list.append(seg)
        per_ch_raw_chunks.append(ch_list)

    # Interleave stereo chunks (L_0, R_0, L_1, R_1, ...) and assign identical diffusion seed
    # per timestamp `local_idx` so L & R share coherent high-frequency Stereo phase!
    flat_chunks = []
    flat_map = []     # (ch_idx, chunk_idx_in_ch)
    chunk_seeds = []  # identical for L_k and R_k
    max_chunks_per_ch = max((len(c) for c in per_ch_raw_chunks), default=0)
    for local_idx in range(max_chunks_per_ch):
        for ch_idx in range(len(per_ch_raw_chunks)):
            if local_idx < len(per_ch_raw_chunks[ch_idx]):
                flat_chunks.append(per_ch_raw_chunks[ch_idx][local_idx])
                flat_map.append((ch_idx, local_idx))
                chunk_seeds.append(int(seed) + local_idx)

    total_flat = len(flat_chunks)
    total_channels = len(channels_to_process)

    # Initialize Intel UHD iGPU Engine automatically when hybrid_dual_gpu=True (default 100% Dual-GPU)
    igpu_eng = None
    if hybrid_dual_gpu:
        if progress is not None:
            progress(0.02, desc="Đang kích hoạt 100% Dual-GPU (RTX 4060 CUDA + Intel UHD iGPU OpenVINO)...")
        igpu_eng = get_or_init_igpu_engine(
            audiosr,
            model_name=getattr(audiosr, "_model_name", "basic"),
            enable_unet_worker=True,
        )

    scheduler = HybridDualGPUScheduler(
        audiosr_model=audiosr,
        igpu_engine=igpu_eng,
        chunk_batch_size=max(1, min(8, int(chunk_batch_size))),
        enable_igpu_poststage=bool(hybrid_dual_gpu and igpu_eng is not None),
        enable_igpu_work_stealing=bool(hybrid_dual_gpu and igpu_eng is not None),
        vocoder_precision=str(vocoder_precision or "fp16_hybrid"),
    )

    cut_str = f"{float(input_cutoff_hz):.0f}Hz" if input_cutoff_hz is not None else "Auto"
    print(
        f"[Dual-GPU Engine] Total chunks={total_flat} ({total_channels} ch) | "
        f"batch={scheduler.chunk_batch_size} | sampler={sampler_type} | cutoff={cut_str} | "
        f"Intel iGPU WorkSteal={scheduler.enable_igpu_work_stealing}"
    )

    def _on_dual_progress(snap):
        if progress is None:
            return
        done_c = int(snap.get("completed_chunks", 0))
        tot_c = max(1, int(snap.get("total_chunks", total_flat)))
        step_now = int(snap.get("ddim_step", 0))
        step_tot = max(1, int(snap.get("ddim_total", adjusted_ddim_steps)))
        eff_sps = float(snap.get("effective_steps_per_sec", 0.0))
        d_c = int(snap.get("dgpu_chunks", 0))
        i_c = int(snap.get("igpu_chunks", 0))
        i_post = int(snap.get("igpu_poststage_chunks", 0))
        in_flight_frac = min(1.0, step_now / step_tot) * (min(int(snap.get("active_batch_size", 1)), max(1, tot_c - done_c)) / tot_c)
        frac = min(0.99, (done_c / tot_c) + in_flight_frac * 0.85)

        if hasattr(progress, "on_dual_gpu_update"):
            progress.on_dual_gpu_update(snap)
        elif hasattr(progress, "on_ddim_step"):
            progress.on_ddim_step(
                step=step_now,
                total_steps=step_tot,
                chunk_idx=min(tot_c, done_c + 1),
                total_chunks=tot_c,
                channel_idx=1,
                total_channels=total_channels,
            )

        mode_tag = f"Dual-GPU (RTX:{d_c} • iGPU:{i_c}+{i_post}offload)" if snap.get("hybrid_active") else f"RTX Batched ({d_c}/{tot_c})"
        progress(
            frac,
            desc=f"{mode_tag} • Chunk {done_c}/{tot_c} — Step {step_now}/{step_tot} ({eff_sps:.1f} step/s)",
        )

    processed_flat, dual_stats = scheduler.process_chunks_dual_gpu(
        chunks_list=flat_chunks,
        sr=sr,
        guidance_scale=guidance_scale,
        ddim_steps=adjusted_ddim_steps,
        seed=seed,
        sampler_type=sampler_type,
        cutoff_hz=input_cutoff_hz,
        chunk_seeds=chunk_seeds,
        progress_callback=_on_dual_progress,
    )

    # Regroup processed chunks back to each channel and crossfade-stitch
    per_ch_proc = [[None] * len(per_ch_raw_chunks[c]) for c in range(total_channels)]
    for flat_idx, (ch_idx, local_idx) in enumerate(flat_map):
        per_ch_proc[ch_idx][local_idx] = processed_flat[flat_idx]

    reconstructed_channels = []
    for ch_idx in range(total_channels):
        stitched = _crossfade_reconstruct_channel(
            processed_list=per_ch_proc[ch_idx],
            original_chunks=per_ch_raw_chunks[ch_idx],
            overlap_size=overlap_size,
            sr=sr,
            cutoff_hz=input_cutoff_hz if input_cutoff_hz is not None else 14500.0,
        )
        reconstructed_channels.append(np.squeeze(stitched))

    return reconstructed_channels, dual_stats


def process_audio_channel(
    audiosr,
    audio_channel,
    sr,
    guidance_scale,
    ddim_steps,
    channel_idx=0,
    total_channels=1,
    progress=None,
    chunk_duration=5.12,
    overlap_duration=0.5,
    hybrid_dual_gpu=True,
    chunk_batch_size=6,
    sampler_type="ddim",
    vocoder_precision="fp16_hybrid",
    input_cutoff_hz=None,
):
    """Process a single audio channel using Beat-Synchronized chunks & Dual-GPU acceleration."""
    reconstructed, _ = process_audio_channels_dual_gpu(
        audiosr=audiosr,
        channels_to_process=[audio_channel],
        sr=sr,
        guidance_scale=guidance_scale,
        ddim_steps=ddim_steps,
        progress=progress,
        chunk_duration=chunk_duration,
        overlap_duration=overlap_duration,
        hybrid_dual_gpu=hybrid_dual_gpu,
        chunk_batch_size=chunk_batch_size,
        sampler_type=sampler_type,
        vocoder_precision=vocoder_precision,
        input_cutoff_hz=input_cutoff_hz,
    )
    out = reconstructed[0]
    return out.reshape(1, -1) if out.ndim == 1 else out

def ensure_safe_headroom(audio: np.ndarray, ceiling_db: float = -0.30) -> np.ndarray:
    """Ensure audio stays strictly within Beatport standard ceiling (-0.30 dBFS) to guarantee 0 clipped samples."""
    ceiling_lin = 10.0 ** (ceiling_db / 20.0)
    max_val = float(np.max(np.abs(audio))) if audio.size > 0 else 0.0
    if max_val > ceiling_lin:
        audio = audio * (ceiling_lin / max_val)
    return audio

def convert_audio_for_gradio(audio):
    """Convert audio to the format expected by Gradio with safe -0.30 dBFS headroom."""
    audio = audio.astype(np.float32)
    audio = ensure_safe_headroom(audio, ceiling_db=-0.30)
    if len(audio.shape) == 2 and audio.shape[0] == 2:  # If first dimension is channels
        audio = audio.T
    return audio

_cached_models = {}
_IDLE_OFFLOAD_SEC = 120.0
_idle_offload_lock = threading.Lock()
_idle_offload_timer = None


def cancel_idle_vram_offload():
    global _idle_offload_timer
    with _idle_offload_lock:
        if _idle_offload_timer is not None:
            _idle_offload_timer.cancel()
            _idle_offload_timer = None


def schedule_idle_vram_offload(delay_sec: float = _IDLE_OFFLOAD_SEC):
    """Keep AudioSR model warm in VRAM for consecutive renders, then auto-offload to CPU after idle timeout."""
    global _idle_offload_timer

    def _do_offload():
        global _idle_offload_timer
        with _idle_offload_lock:
            _idle_offload_timer = None
        try:
            for mdl in list(_cached_models.values()):
                offload_model_to_cpu(mdl)
            clear_vram_cache()
            print(f"[VRAM Manager] Đã tự động offload model về CPU RAM sau {delay_sec:.0f}s không hoạt động.")
        except Exception:
            pass

    with _idle_offload_lock:
        if _idle_offload_timer is not None:
            _idle_offload_timer.cancel()
        t = threading.Timer(float(delay_sec), _do_offload)
        t.daemon = True
        t.start()
        _idle_offload_timer = t


def _fast_load_audio_48k(audio_file: str, target_sr: int = 48000):
    """Fast stereo/mono loader returning channels-first float32 at target_sr using soundfile/Rust Symphonia first."""
    path_str = str(audio_file)
    try:
        data, file_sr = sf.read(path_str, always_2d=True, dtype="float32")
        if int(file_sr) != int(target_sr):
            if _HAS_RUST_DSP and data.shape[1] >= 2:
                res = _rust_dsp.resample_stereo_f64(
                    np.ascontiguousarray(data[:, :2], dtype=np.float64), int(file_sr), int(target_sr)
                )
                return res.T.astype(np.float32, copy=False), int(target_sr)
            elif _HAS_RUST_DSP and data.shape[1] == 1:
                mono_st = np.column_stack([data[:, 0], data[:, 0]]).astype(np.float64)
                res = _rust_dsp.resample_stereo_f64(np.ascontiguousarray(mono_st, dtype=np.float64), int(file_sr), int(target_sr))
                return res[:, 0].astype(np.float32, copy=False), int(target_sr)
            else:
                import scipy.signal as _sig
                g = np.gcd(int(file_sr), int(target_sr))
                data = _sig.resample_poly(data, up=int(target_sr) // g, down=int(file_sr) // g, axis=0).astype(np.float32)
        if data.shape[1] == 1:
            return data[:, 0].astype(np.float32, copy=False), int(target_sr)
        return data[:, :2].T.astype(np.float32, copy=False), int(target_sr)
    except Exception:
        pass

    if _HAS_RUST_DSP and hasattr(_rust_dsp, "decode_audio_stereo"):
        try:
            st_f32, dec_sr, dec_ch, _, _ = _rust_dsp.decode_audio_stereo(path_str)
            if int(dec_sr) != int(target_sr):
                res = _rust_dsp.resample_stereo_f64(
                    np.ascontiguousarray(st_f32, dtype=np.float64), int(dec_sr), int(target_sr)
                )
                arr = res.T.astype(np.float32, copy=False)
            else:
                arr = st_f32.T.astype(np.float32, copy=False)
            if int(dec_ch) == 1:
                return arr[0], int(target_sr)
            return arr, int(target_sr)
        except Exception:
            pass

    import librosa
    return librosa.load(path_str, sr=target_sr, mono=False)


def release_vram(keep_in_cpu=True):
    """Release GPU VRAM occupied by cached models (offload to CPU RAM or drop completely)."""
    cancel_idle_vram_offload()
    if keep_in_cpu:
        for mdl in _cached_models.values():
            offload_model_to_cpu(mdl)
    else:
        for mdl in list(_cached_models.values()):
            offload_model_to_cpu(mdl)
        _cached_models.clear()
    clear_vram_cache()


def get_or_load_model(model_name):
    cancel_idle_vram_offload()
    # Keep at most ONE AudioSR model loaded at a time so switching models never stacks VRAM
    stale_keys = [k for k in list(_cached_models.keys()) if k != model_name]
    if stale_keys:
        for k in stale_keys:
            mdl = _cached_models.pop(k, None)
            offload_model_to_cpu(mdl)
            del mdl
        clear_vram_cache()

    if model_name not in _cached_models:
        print(f"Loading {model_name} model into cache...")
        _cached_models[model_name] = build_model(model_name=model_name)
    else:
        ensure_model_on_device(_cached_models[model_name])
    return _cached_models[model_name]

def inspect_audio_ui(audio_file):
    """Run Deep Audio Inspection when user uploads an audio file in Gradio."""
    if not audio_file or not os.path.exists(str(audio_file)):
        return "*(Chưa có file được nạp)*", ""
    res = inspect_audio_file(audio_file)
    sp = res["specs"]
    tp = res["tempo"]
    md = (
        f"### 🔍 Giám Định Tệp Âm Thanh & Phân Tích Nhịp Chuyên Sâu\n"
        f"- **Tần số mẫu:** `{sp['sample_rate_khz']}` | **Độ sâu bit:** `{sp['bit_depth']}` | "
        f"**Chất lượng:** `{sp['bitrate_str']}` | **Kênh:** `{sp['channels_str']} ({sp['duration_str']})`\n"
        f"- **Trần phổ thực tế (True Spectral Ceiling):** `{sp.get('true_ceiling_khz', '—')}` — {sp.get('quality_verdict', '')}\n"
        f"- **BPM Chủ Đạo:** `{tp['primary_bpm']:.2f} BPM` — **{tp['status_badge']}**\n"
        f"- **Biên độ nhịp:** {tp['drift_description']}\n"
        f"- **Khuyến nghị:** {tp['recommendation']}"
    )
    return md, str(tp["target_bpm"])


def inference(
    audio_file,
    model_name,
    guidance_scale,
    ddim_steps,
    enable_edm_postprocess=True,
    target_lufs=-8.5,
    crossover_freq=10000.0,
    enable_tempo_sync=True,
    target_bpm=None,
    hybrid_dual_gpu=True,
    chunk_batch_size=6,
    sampler_type="ddim",
    vocoder_precision="fp16_hybrid",
    auto_crossover=True,
    genre_profile=DEFAULT_GENRE_ID,
    high_lpf_cutoff=None,
    mastering_standard=None,
    export_sr=48000,
    export_subtype="PCM_24",
    trim_silence=True,
    progress=None,
    return_qc_dict=False,
):
    if not audio_file:
        raise ValueError("Vui lòng nạp file âm thanh đầu vào trước khi nhấn chạy!")

    # Resolve active Genre Profile (Techno 18.5kHz, Melodic Techno 19.8kHz, Festival 21.6kHz, Pop/Vocal...)
    prof = get_genre_profile(genre_profile)
    eff_high_lpf = (
        float(np.clip(float(high_lpf_cutoff), 16500.0, 24000.0))
        if (high_lpf_cutoff is not None and str(high_lpf_cutoff).strip() != "")
        else float(prof["high_lpf_cutoff"])
    )

    # Step 0: Deep File Specs & Tempo Inspection
    if progress is not None:
        progress(0.02, desc="Đang giám định thông số file (kHz, bit, kbps) & quét nhịp BPM chuyên sâu...")
    inspection = inspect_audio_file(audio_file)
    file_specs = inspection["specs"]
    tempo_profile = inspection["tempo"]

    # Lock track-wide AudioSR Input Cutoff & Phase 2 Crossover to the measured True Spectral Ceiling + Genre cap
    true_ceiling_hz = float(file_specs.get("true_ceiling_hz", 16000.0))
    ext_lower = os.path.splitext(str(audio_file))[1].lower()
    is_lossy_src = ext_lower in {".m4a", ".aac", ".mp3", ".ogg", ".opus", ".wma", ".mp4", ".webm", ".mkv", ".mov"}
    auto_in_cutoff_hz, auto_xover_hz = compute_auto_upscale_freqs(
        true_ceiling_hz,
        max_cutoff_hz=float(prof.get("max_input_cutoff_hz", 15500.0)),
        is_lossy_container=is_lossy_src,
    )
    if bool(auto_crossover):
        effective_input_cutoff_hz = auto_in_cutoff_hz
        effective_crossover_hz = auto_xover_hz
    else:
        effective_crossover_hz = float(np.clip(float(crossover_freq), 6000.0, 15600.0))
        effective_input_cutoff_hz = float(
            np.clip(min(auto_in_cutoff_hz, effective_crossover_hz + 400.0), 4000.0, 15500.0)
        )
    print(
        f"[Genre Profile: {prof['name']}] LPF={eff_high_lpf/1000:.1f}kHz | "
        f"AirSlope={prof['air_slope_db']:+.1f}dB | SubMono={prof['side_hpf']:.0f}Hz | "
        f"TPMode={prof['true_peak_mode']}"
    )
    print(
        f"[Upscale Cutoff Lock] Trần phổ gốc: {true_ceiling_hz:.0f} Hz -> "
        f"AudioSR Input Cutoff: {effective_input_cutoff_hz:.0f} Hz | "
        f"Phase 2 Crossover: {effective_crossover_hz:.0f} Hz (auto_crossover={bool(auto_crossover)})"
    )

    parsed_bpm = None
    if target_bpm is not None and str(target_bpm).strip() != "":
        try:
            val = float(str(target_bpm).strip())
            if 60.0 <= val <= 200.0:
                parsed_bpm = val
        except ValueError:
            parsed_bpm = None

    effective_bpm = parsed_bpm if parsed_bpm is not None else float(tempo_profile["target_bpm"])

    # Load the audio file with original number of channels at 48 kHz (Rust Symphonia / soundfile fast path)
    audio, sr = _fast_load_audio_48k(audio_file, target_sr=48000)

    # Step 1A: Tempo-Aware Stabilization & Beat-Synchronized Chunk Calculation DURING Upscale
    # Overlap-Add 30% (~1.54s on 5.12s) default to eliminate periodic vertical chunk seams!
    chunk_dur = 5.12
    overlap_dur = 1.54
    beat_sec_eff = None
    if enable_tempo_sync:
        if progress is not None:
            progress(
                0.06,
                desc=f"Pha 1: Đang đồng bộ & nắn chuẩn Tempo ({tempo_profile['primary_bpm']:.2f} ➔ {effective_bpm:.1f} BPM)...",
            )
        audio, _ = warp_audio_to_target_bpm(
            audio,
            sr=sr,
            target_bpm=effective_bpm,
            tempo_profile=tempo_profile,
        )
        chunk_params = compute_bar_aligned_chunk_params(effective_bpm)
        chunk_dur = chunk_params["chunk_duration_sec"]
        overlap_dur = chunk_params["overlap_duration_sec"]
        beat_sec_eff = chunk_params["beat_sec"]
        ov_pct = (overlap_dur / max(chunk_dur, 0.1)) * 100.0
        print(
            f"[Beat-Sync Overlap-Add] Khóa {effective_bpm:.1f} BPM: "
            f"{chunk_params['beats_per_chunk']} phách/chunk ({chunk_dur:.3f}s), "
            f"overlap {overlap_dur:.3f}s ({ov_pct:.1f}% — Hann / Raised-Cosine)"
        )

    # Detect mono or dual-mono (identical L/R channels) to avoid processing the same channel twice
    duplicate_mono_to_stereo = False
    if len(audio.shape) == 1:
        channels_to_process = [audio]
        duplicate_mono_to_stereo = True
    elif audio.shape[0] == 2 and np.allclose(audio[0], audio[1], atol=1e-4):
        print("Detected identical Left/Right channels (dual-mono) — processing once for 2x speedup.")
        channels_to_process = [audio[0]]
        duplicate_mono_to_stereo = True
    else:
        channels_to_process = [audio[ch] for ch in range(audio.shape[0])]

    total_channels = len(channels_to_process)
    audio_len_sec = (len(channels_to_process[0])) / sr
    print(f"\n=== [PHA 1: TEMPO-AWARE AUDIOSR SUPER-RESOLUTION ({audio_len_sec:.2f}s)] ===")
    print(f"Distinct channels to process: {total_channels}")

    class _ScaledProgress:
        """Maps child [0..1] fraction into parent [start..end] while forwarding on_ddim_step."""
        def __init__(self, parent, start=0.12, end=0.94):
            self._parent = parent
            self._start = start
            self._span = max(0.0, end - start)

        def __call__(self, frac, desc=""):
            if self._parent is not None:
                mapped = self._start + float(frac) * self._span
                self._parent(mapped, desc=desc)

        def on_ddim_step(self, **kwargs):
            if self._parent is not None and hasattr(self._parent, "on_ddim_step"):
                self._parent.on_ddim_step(**kwargs)

        def on_dual_gpu_update(self, snap):
            if self._parent is not None and hasattr(self._parent, "on_dual_gpu_update"):
                self._parent.on_dual_gpu_update(snap)

    phase1_progress = _ScaledProgress(progress, 0.12, 0.94) if progress is not None else None

    # Load or bring cached model onto GPU right before Phase 1 diffusion starts
    audiosr = get_or_load_model(model_name=model_name)

    # Process all channels simultaneously with Always-On 100% Dual-GPU (RTX 4060 + Intel UHD iGPU)
    dual_stats = {}
    try:
        processed_channels, dual_stats = process_audio_channels_dual_gpu(
            audiosr=audiosr,
            channels_to_process=channels_to_process,
            sr=sr,
            guidance_scale=guidance_scale,
            ddim_steps=ddim_steps,
            progress=phase1_progress,
            chunk_duration=chunk_dur,
            overlap_duration=overlap_dur,
            hybrid_dual_gpu=bool(hybrid_dual_gpu),
            chunk_batch_size=int(chunk_batch_size),
            sampler_type=str(sampler_type or "ddim"),
            vocoder_precision=str(vocoder_precision or "fp16_hybrid"),
            input_cutoff_hz=effective_input_cutoff_hz,
        )
    finally:
        # Keep model warm in VRAM for 120s for consecutive renders, then auto-offload to CPU RAM
        schedule_idle_vram_offload(_IDLE_OFFLOAD_SEC)

    if duplicate_mono_to_stereo:
        processed_channels = [processed_channels[0], processed_channels[0].copy()]

    # Align channel lengths safely before stacking
    min_len = min(len(ch) for ch in processed_channels)
    processed_channels = [ch[:min_len] for ch in processed_channels]
    sr_stereo = np.stack(processed_channels)  # shape: (2, samples)

    # Ensure tempo-stabilized reference audio matches sr_stereo length for Phase 2 FIR Crossover
    if len(audio.shape) == 1:
        orig_ref_stereo = np.stack([audio[:min_len], audio[:min_len]])
    else:
        orig_ref_stereo = audio[:, :min_len]

    # Save into a unique completion-timestamped subfolder: output/<YYYY-MM-DD_HH-MM-SS> - <track_name>/
    base_out_dir = os.path.join(os.getcwd(), "output")
    raw_base_name = os.path.splitext(os.path.basename(str(audio_file)))[0]
    base_name = sanitize_output_name(raw_base_name)
    out_dir = create_timestamped_output_dir(base_out_dir, base_name)

    # Layer 3: Continuous Spectral Repair & Natural Tilt Calibration on SR 48 kHz BEFORE saving!
    # Eliminates +4.9 dB 18-19.5 kHz AI bulge, heals any stubborn 20-24 kHz vertical black cutouts,
    # and locks clean -1.0 dBTP headroom so SR_48kHz sounds silky & tear-free on its own AND feeds clean air to Phase 2!
    if progress is not None:
        progress(0.945, desc="Pha 1B: Đang vá liên tục phổ 48 kHz (triệt gồ 18–19.5kHz & lấp lỗ đen 20–24kHz)...")
    sr_repaired = repair_sr_spectral_continuity(
        sr_stereo.T,
        orig_audio=orig_ref_stereo.T,
        sr=48000,
        crossover_hz=float(effective_crossover_hz),
        protect_headroom=True,
    )
    sr_raw_audio = sr_repaired.astype(np.float32)  # (samples, 2)
    sr_out_path = os.path.join(out_dir, f"SR_{base_name}.wav")
    sf.write(sr_out_path, sr_raw_audio, 48000, subtype="PCM_24")
    print(f"[Pha 1] Đã lưu file AudioSR 48 kHz liền mạch (Đã vá phổ & đồng bộ {effective_bpm:.1f} BPM): {sr_out_path}")

    # Clean up temporary chunk files safely
    temp_dir = os.path.join(os.getcwd(), "temp_audio")
    try:
        gc.collect()
        if os.path.exists(temp_dir):
            for file in os.listdir(temp_dir):
                if file.startswith("chunk_") and file.endswith(".wav"):
                    try:
                        os.remove(os.path.join(temp_dir, file))
                    except Exception:
                        pass
    except Exception as e:
        print(f"Warning: Could not clean up temporary directory: {e}")

    # Phase 2: Final Post-Processing Stage (Genre-Calibrated 6-Stage Mastering — Default 48 kHz / 24-bit WAV)
    eff_exp_sr = int(export_sr) if export_sr in (44100, 48000) else 48000
    eff_exp_sub = str(export_subtype) if str(export_subtype) in ("PCM_16", "PCM_24") else ("PCM_16" if eff_exp_sr == 44100 else "PCM_24")
    if enable_edm_postprocess:
        eff_std_p2 = str(mastering_standard or prof.get("mastering_standard", "club")).lower()
        if progress is not None:
            progress(0.96, desc=f"Pha 2: Đang chạy Hậu kỳ [{prof['short_name']}] (LPF {eff_high_lpf/1000:.1f} kHz / {eff_exp_sr/1000:.1f}kHz {eff_exp_sub})...")
        master_out_path = os.path.join(out_dir, f"MASTER_{base_name}.wav")
        master_audio, qc_metrics, qc_md = run_edm_mastering_postprocess(
            original_audio=orig_ref_stereo.T,
            sr_audio=sr_repaired,
            output_path=master_out_path,
            crossover_freq=float(effective_crossover_hz),
            target_lufs=float(target_lufs),
            ceiling_dbtp=-0.38 if eff_std_p2 in ("stage", "festival") else -1.00,
            high_lpf_cutoff=eff_high_lpf,
            export_sr=eff_exp_sr,
            export_subtype=eff_exp_sub,
            sr=48000,
            genre_profile=prof["id"],
            mastering_standard=mastering_standard,
            trim_silence=bool(trim_silence),
            beat_sec=beat_sec_eff,
            skip_sr_repair=True,
        )
        export_master_audio = (eff_exp_sr, master_audio)
        export_master_file = master_out_path
        print(f"[Pha 2] Đã xuất file Master hoàn thiện ({eff_exp_sr/1000:.1f} kHz / {eff_exp_sub}): {master_out_path}")
    else:
        export_master_audio = None
        export_master_file = None
        qc_metrics = measure_qc_metrics(sr_raw_audio, sr=48000, orig_audio=orig_ref_stereo.T)
        qc_md = (
            "ℹ️ **Chế độ Hậu kỳ Mastering đang TẮT** — Chỉ xuất file AudioSR Pha 1.\n\n"
            + format_qc_markdown(
                qc_metrics,
                target_lufs=float(target_lufs),
                export_sr=48000,
                export_subtype="PCM_24",
                high_lpf_cutoff=eff_high_lpf,
                genre_name=prof["name"],
                true_peak_mode=prof["true_peak_mode"],
            )
        )

    dual_gpu_line = ""
    if dual_stats:
        eff_sps = dual_stats.get("effective_steps_per_sec", 0.0)
        d_ch = dual_stats.get("dgpu_chunks", 0)
        i_ch = dual_stats.get("igpu_chunks", 0)
        i_post = dual_stats.get("igpu_poststage_chunks", 0)
        elap = dual_stats.get("elapsed_sec", 0.0)
        if dual_stats.get("hybrid_active"):
            dual_gpu_line = (
                f"- **Tăng Tốc Dual-GPU 100% (RTX + Intel UHD iGPU):** "
                f"`{eff_sps:.1f} effective step/s` trong `{elap:.1f}s` "
                f"(RTX: `{d_ch}` chunks • iGPU Work-Steal: `{i_ch}` chunks • iGPU Offload Vocoder/Decode: `{i_post}` chunks)\n"
            )
        else:
            dual_gpu_line = (
                f"- **Tăng Tốc Batched CUDA:** `{eff_sps:.1f} effective step/s` trong `{elap:.1f}s` (`{d_ch}` chunks)\n"
            )

    tempo_summary_md = (
        f"### ⏱️ Báo Cáo Giám Định Tệp Gốc, Hồ Sơ Thể Loại & Đồng Bộ Nhịp\n"
        f"- **Hồ Sơ Thể Loại Áp Dụng:** **`{prof['name']}`** (Trần LPF `{eff_high_lpf/1000:.1f} kHz` • Air Slope `{prof['air_slope_db']:+.1f} dB` • Sub Mono `< {prof['side_hpf']:.0f} Hz` • Mode `{prof['true_peak_mode']}`)\n"
        f"- **Thông số tệp đầu vào:** `{file_specs['sample_rate_khz']}` | `{file_specs['bit_depth']}` | `{file_specs['bitrate_str']}` | `{file_specs['channels_str']}` | Trần phổ gốc: **`{file_specs.get('true_ceiling_khz', '—')}`**\n"
        f"- **Khóa Điểm Cắt Upscale (Auto-Sync Cutoff):** AudioSR Input Cutoff = **`{effective_input_cutoff_hz/1000:.1f} kHz`** | Phase 2 Crossover = **`{effective_crossover_hz/1000:.1f} kHz`** ({'Tự động theo trần phổ thực' if auto_crossover else 'Thủ công'})\n"
        f"- **Nhịp BPM ban đầu:** `{tempo_profile['primary_bpm']:.2f} BPM` ({tempo_profile['drift_description']})\n"
        + dual_gpu_line
        + f"- **Trạng thái xử lý Tempo trong Upscale:** "
        + (
            f"✅ **Đã khóa chuẩn Beatgrid `{effective_bpm:.2f} BPM`** (Chia chunk {chunk_dur:.2f}s theo ô nhịp)\n\n"
            if enable_tempo_sync
            else "ℹ️ **Giữ nguyên nhịp gốc (Tắt đồng bộ Tempo)**\n\n"
        )
    )
    qc_md = tempo_summary_md + qc_md

    export_sr_audio = (48000, sr_raw_audio)
    export_sr_file = sr_out_path

    print(f"\n=======================================================")
    print(f"✅ HOÀN TẤT XUẤT 2 FILE:")
    print(f"1. File AudioSR AI (48kHz/24-bit): {sr_out_path}")
    if export_master_file:
        print(f"2. File Club Master ({eff_exp_sr/1000:.1f}kHz/{eff_exp_sub}): {export_master_file}")
    print(f"=======================================================\n")

    if progress is not None:
        progress(1.0, desc="Hoàn tất xuất cả 2 file (AudioSR + Club Master)!")

    if return_qc_dict:
        return export_sr_audio, export_sr_file, export_master_audio, export_master_file, qc_md, qc_metrics
    return export_sr_audio, export_sr_file, export_master_audio, export_master_file, qc_md


def standalone_edm_postprocess_ui(
    orig_file,
    sr_file,
    crossover_freq,
    target_lufs,
    enable_limiting,
    genre_profile=DEFAULT_GENRE_ID,
    high_lpf_cutoff=None,
    mastering_standard=None,
    export_sr=48000,
    export_subtype="PCM_24",
    trim_silence=True,
    return_qc_dict=False,
):
    if not orig_file or not sr_file:
        raise ValueError("Vui lòng nạp đủ cả File Gốc ban đầu và File đã chạy AudioSR!")

    prof = get_genre_profile(genre_profile)
    eff_lpf = (
        float(np.clip(float(high_lpf_cutoff), 16500.0, 24000.0))
        if (high_lpf_cutoff is not None and str(high_lpf_cutoff).strip() != "")
        else float(prof["high_lpf_cutoff"])
    )

    base_out_dir = os.path.join(os.getcwd(), "output")
    raw_base_name = os.path.splitext(os.path.basename(str(orig_file)))[0]
    base_name = sanitize_output_name(raw_base_name)
    out_dir = create_timestamped_output_dir(base_out_dir, base_name)
    master_out_path = os.path.join(out_dir, f"MASTER_{base_name}.wav")

    eff_exp_sr = int(export_sr) if export_sr in (44100, 48000) else 48000
    eff_exp_sub = str(export_subtype) if str(export_subtype) in ("PCM_16", "PCM_24") else ("PCM_16" if eff_exp_sr == 44100 else "PCM_24")
    eff_std = str(mastering_standard or prof.get("mastering_standard", "club")).lower()
    master_audio, qc_metrics, qc_md = run_edm_mastering_postprocess(
        original_audio=orig_file,
        sr_audio=sr_file,
        output_path=master_out_path,
        crossover_freq=float(crossover_freq),
        target_lufs=float(target_lufs),
        ceiling_dbtp=-0.38 if eff_std in ("stage", "festival") else -1.00,
        high_lpf_cutoff=eff_lpf,
        enable_limiting=bool(enable_limiting),
        export_sr=eff_exp_sr,
        export_subtype=eff_exp_sub,
        sr=48000,
        genre_profile=prof["id"],
        mastering_standard=mastering_standard,
        trim_silence=bool(trim_silence),
    )
    if return_qc_dict:
        return (eff_exp_sr, master_audio), master_out_path, qc_md, qc_metrics
    return (eff_exp_sr, master_audio), master_out_path, qc_md


def inspect_hybrid_pair_ui(hq_file, vis_file):
    """Run fast diagnostic preview when both HQ Base A and Visual LQ B are loaded in Gradio."""
    if not hq_file or not vis_file:
        return "*(Vui lòng nạp đủ cả Nguồn A [HQ Base] và Nguồn B [File/Video Visual] để xem bản đồ ghép vùng tự động)*", ""
    res = inspect_hybrid_pair(hq_file, vis_file)
    hq_s = res["hq_specs"]
    vis_s = res["vis_specs"]
    seg_lines = "\n".join(
        f"  - `{s['start_str']} ➔ {s['end_str']}` ({s['duration_sec']}s): **{s['label']}**"
        for s in res["segments"]
    )
    md = (
        f"### 🧬 Bản Đồ Cấu Trúc & Giám Định Kép (Preview Trước Khi Chạy AI)\n"
        f"- **Nguồn A (HQ Base):** `{hq_s['sample_rate_khz']}` | `{hq_s['bit_depth']}` | `{hq_s['bitrate_str']}` | Trần phổ: **`{hq_s['true_ceiling_khz']}`** ({hq_s['quality_verdict']})\n"
        f"- **Nguồn B (Visual LQ):** `{vis_s['sample_rate_khz']}` | `{vis_s['bit_depth']}` | `{vis_s['bitrate_str']}` | Trần phổ: **`{vis_s['true_ceiling_khz']}`** ({vis_s['quality_verdict']})\n"
        f"- **Khớp Nhịp & Offset:** Khóa về **`{res['effective_bpm']:.2f} BPM`** | Độ lệch khởi đầu B: **`{res['offset_sec']:+.2f}s`** | Tương quan: **`{res['alignment_confidence']*100:.1f}%`**\n"
        f"- **Số Cụm Effect Visual Phát Hiện:** **`{res['sfx_cluster_count']} cụm`** sẽ được tách riêng & AI Upscale\n"
        f"- **Phân Vùng Thời Lượng (`{res['total_hybrid_duration_str']}`):**\n{seg_lines}"
    )
    return md, str(res["effective_bpm"])


def hybrid_fusion_ui(
    hq_file,
    vis_file,
    model_name="basic",
    guidance_scale=2.2,
    ddim_steps=30,
    sfx_sensitivity=0.65,
    sfx_gain_db=0.0,
    unmask_depth_pct=18.0,
    sub_policy="smart_breakdown",
    upscale_hq_if_lossy=True,
    enable_tempo_sync=True,
    target_bpm=None,
    enable_edm_mastering=True,
    target_lufs=-5.0,
    progress=None,
):
    if not hq_file or not vis_file:
        raise ValueError("Vui lòng nạp đủ Nguồn A (File Chất Lượng Cao) và Nguồn B (File/Video Visual có Effect)!")

    parsed_bpm = None
    if target_bpm is not None and str(target_bpm).strip() != "":
        try:
            val = float(str(target_bpm).strip())
            if 60.0 <= val <= 200.0:
                parsed_bpm = val
        except ValueError:
            parsed_bpm = None

    audiosr_model = get_or_load_model(model_name=model_name)

    try:
        res = run_hybrid_visual_fusion(
            hq_file=hq_file,
            visual_file=vis_file,
            audiosr_model=audiosr_model,
            process_channel_fn=process_audio_channel,
            model_name=model_name,
            guidance_scale=float(guidance_scale),
            ddim_steps=int(ddim_steps),
            sfx_sensitivity=float(sfx_sensitivity),
            sfx_gain_db=float(sfx_gain_db),
            unmask_depth=float(unmask_depth_pct) / 100.0,
            sub_policy=str(sub_policy),
            upscale_hq_if_lossy=bool(upscale_hq_if_lossy),
            enable_tempo_sync=bool(enable_tempo_sync),
            target_bpm=parsed_bpm,
            enable_edm_mastering=bool(enable_edm_mastering),
            target_lufs=float(target_lufs),
            progress=progress,
        )
    finally:
        offload_model_to_cpu(audiosr_model)

    return (
        res["stem_sfx_audio"],
        res["stem_sfx_path"],
        res["hybrid_sr_audio"],
        res["hybrid_sr_path"],
        res["master_audio"],
        res["master_path"],
        res["qc_markdown"],
    )


# Create temp directory on startup
temp_dir = os.path.join(os.getcwd(), "temp_audio")
os.makedirs(temp_dir, exist_ok=True)


if __name__ == "__main__":
    from server import main as run_native_sidecar
    run_native_sidecar()

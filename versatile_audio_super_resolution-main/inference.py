import gc
import os
import sys
import random

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import numpy as np
from scipy.signal.windows import hann
import soundfile as sf
import torch
import pathlib
from cog import BasePredictor, Input, Path
import tempfile
import argparse
import librosa
from audiosr import (
    build_model,
    super_resolution,
    offload_model_to_cpu,
    clear_vram_cache,
    get_or_init_igpu_engine,
    HybridDualGPUScheduler,
)
from scipy import signal
import pyloudnorm as pyln
from edm_postprocess import (
    run_edm_mastering_postprocess,
    create_timestamped_output_dir,
    sanitize_output_name,
)
from audio_inspector import (
    inspect_audio_file,
    compute_bar_aligned_chunk_params,
    warp_audio_to_target_bpm,
)


import warnings
warnings.filterwarnings("ignore")

os.environ["TOKENIZERS_PARALLELISM"] = "true"
torch.set_float32_matmul_precision("high")

def match_array_shapes(array_1:np.ndarray, array_2:np.ndarray):
    if (len(array_1.shape) == 1) & (len(array_2.shape) == 1):
        if array_1.shape[0] > array_2.shape[0]:
            array_1 = array_1[:array_2.shape[0]]
        elif array_1.shape[0] < array_2.shape[0]:
            array_1 = np.pad(array_1, ((array_2.shape[0] - array_1.shape[0], 0)), 'constant', constant_values=0)
    else:
        if array_1.shape[1] > array_2.shape[1]:
            array_1 = array_1[:,:array_2.shape[1]]
        elif array_1.shape[1] < array_2.shape[1]:
            padding = array_2.shape[1] - array_1.shape[1]
            array_1 = np.pad(array_1, ((0,0), (0,padding)), 'constant', constant_values=0)
    return array_1


def lr_filter(audio, cutoff, filter_type, order=12, sr=48000):
    audio = audio.T
    nyquist = 0.5 * sr
    normal_cutoff = cutoff / nyquist
    b, a = signal.butter(order//2, normal_cutoff, btype=filter_type, analog=False)
    sos = signal.tf2sos(b, a)
    filtered_audio = signal.sosfiltfilt(sos, audio)
    return filtered_audio.T

class Predictor(BasePredictor):
    def setup(self, model_name="basic", device="auto"):
        self.model_name = model_name
        self.device = device
        self.sr = 48000
        print("Loading Model...")
        self.audiosr = build_model(model_name=self.model_name, device=self.device)
        # print(self.audiosr)
        # exit()
        print("Model loaded!")

    def process_audio(
        self,
        input_file,
        chunk_size=5.12,
        overlap=0.1,
        seed=None,
        guidance_scale=3.5,
        ddim_steps=50,
        input_cutoff=12000,
        multiband_ensemble=False,
        tempo_sync=True,
        target_bpm=None,
        hybrid_dual_gpu=True,
        chunk_batch_size=6,
        sampler_type="ddim",
        vocoder_precision="fp16_hybrid",
    ):
        input_file = str(input_file)
        inspection = inspect_audio_file(input_file)
        specs = inspection["specs"]
        tempo_profile = inspection["tempo"]
        print(
            f"[Deep Inspector] {specs['sample_rate_khz']} | {specs['bit_depth']} | "
            f"{specs['bitrate_str']} | BPM: {tempo_profile['primary_bpm']:.2f} ({tempo_profile['drift_description']})"
        )

        crossover_freq = input_cutoff - 1000
        audio, sr = librosa.load(input_file, sr=input_cutoff * 2, mono=False)
        audio = audio.T
        sr = input_cutoff * 2

        if tempo_sync:
            effective_bpm = float(target_bpm) if (target_bpm is not None and float(target_bpm) > 0) else float(tempo_profile["target_bpm"])
            audio, _ = warp_audio_to_target_bpm(audio, sr=sr, target_bpm=effective_bpm, tempo_profile=tempo_profile)
            chunk_params = compute_bar_aligned_chunk_params(effective_bpm, ideal_chunk_sec=min(chunk_size, 5.12))
            chunk_size = chunk_params["chunk_duration_sec"]
            overlap = chunk_params["overlap_duration_sec"] / max(chunk_size, 1e-6)
            print(
                f"[Beat-Sync Chunking] Khóa {effective_bpm:.1f} BPM: "
                f"{chunk_params['beats_per_chunk']} phách/chunk ({chunk_size:.3f}s)"
            )

        print(f"audio.shape = {audio.shape}")
        print(f"input cutoff = {input_cutoff}")
        
        is_stereo = len(audio.shape) == 2
        audio_channels = [audio] if not is_stereo else [audio[:, 0], audio[:, 1]]
        print("audio is stereo" if is_stereo else "Audio is mono")

        chunk_samples = int(chunk_size * sr)
        overlap_samples = int(overlap * chunk_samples)
        output_chunk_samples = int(chunk_size * self.sr)
        output_overlap_samples = int(overlap * output_chunk_samples)
        enable_overlap = overlap > 0
        print(f"enable_overlap = {enable_overlap}")
        
        def process_chunks(audio):
            chunks = []
            original_lengths = []
            start = 0
            while start < len(audio):
                end = min(start + chunk_samples, len(audio))
                chunk = audio[start:end]
                if len(chunk) < chunk_samples:
                    original_lengths.append(len(chunk))
                    chunk = np.concatenate([chunk, np.zeros(chunk_samples - len(chunk))])
                else:
                    original_lengths.append(chunk_samples)
                chunks.append(chunk)
                start += chunk_samples - overlap_samples if enable_overlap else chunk_samples
            return chunks, original_lengths

        # Process both channels (mono or stereo)
        chunks_per_channel = [process_chunks(channel) for channel in audio_channels]
        sample_rate_ratio = self.sr / sr
        total_length = len(chunks_per_channel[0][0]) * output_chunk_samples - (len(chunks_per_channel[0][0]) - 1) * (output_overlap_samples if enable_overlap else 0)
        reconstructed_channels = [np.zeros((1, total_length)) for _ in audio_channels]

        meter_before = pyln.Meter(sr)
        meter_after = pyln.Meter(self.sr)
        
        # Interleave Stereo L/R chunks and assign identical diffusion seed per timestamp for Stereo coherence
        flat_chunks = []
        flat_map = []
        chunk_seeds = []
        base_seed = int(seed or 42)
        max_n = max((len(c[0]) for c in chunks_per_channel), default=0)
        for i in range(max_n):
            for ch_idx, (chunks, original_lengths) in enumerate(chunks_per_channel):
                if i < len(chunks):
                    flat_chunks.append(chunks[i])
                    flat_map.append((ch_idx, i, original_lengths[i]))
                    chunk_seeds.append(base_seed + i)

        igpu_eng = None
        if hybrid_dual_gpu:
            igpu_eng = get_or_init_igpu_engine(
                self.audiosr,
                model_name=getattr(self.audiosr, "_model_name", self.model_name),
                enable_unet_worker=True,
            )

        scheduler = HybridDualGPUScheduler(
            audiosr_model=self.audiosr,
            igpu_engine=igpu_eng,
            chunk_batch_size=max(1, min(8, int(chunk_batch_size))),
            enable_igpu_poststage=bool(hybrid_dual_gpu and igpu_eng is not None),
            enable_igpu_work_stealing=bool(hybrid_dual_gpu and igpu_eng is not None),
            vocoder_precision=str(vocoder_precision or "fp16_hybrid"),
        )
        processed_flat, dual_stats = scheduler.process_chunks_dual_gpu(
            chunks_list=flat_chunks,
            sr=sr,
            guidance_scale=guidance_scale,
            ddim_steps=ddim_steps,
            seed=base_seed,
            sampler_type=sampler_type,
            cutoff_hz=float(min(input_cutoff, 15500)),
            chunk_seeds=chunk_seeds,
        )
        print(
            f"[Dual-GPU Summary] {dual_stats.get('effective_steps_per_sec', 0):.1f} effective step/s | "
            f"elapsed={dual_stats.get('elapsed_sec', 0):.2f}s | "
            f"RTX={dual_stats.get('dgpu_chunks', 0)} chunks | "
            f"Intel iGPU={dual_stats.get('igpu_chunks', 0)} steal + {dual_stats.get('igpu_poststage_chunks', 0)} offload"
        )

        # Reconstruct channels with loudness normalization & linear overlap crossfade
        for flat_idx, (ch_idx, i, orig_len) in enumerate(flat_map):
            chunks = chunks_per_channel[ch_idx][0]
            chunk = chunks[i]
            loudness_before = meter_before.integrated_loudness(chunk)
            out_chunk = np.squeeze(processed_flat[flat_idx])
            num_samples_to_keep = int(orig_len * sample_rate_ratio)
            out_chunk = out_chunk[:num_samples_to_keep]
            if len(out_chunk) < num_samples_to_keep:
                out_chunk = np.pad(out_chunk, (0, num_samples_to_keep - len(out_chunk)), mode="constant")
            loudness_after = meter_after.integrated_loudness(out_chunk)
            if not (np.isneginf(loudness_after) or np.isneginf(loudness_before) or np.isnan(loudness_after) or np.isnan(loudness_before)):
                out_chunk = pyln.normalize.loudness(out_chunk, loudness_after, loudness_before)

            if enable_overlap:
                actual_overlap_samples = min(output_overlap_samples, num_samples_to_keep)
                fade_out = np.linspace(1., 0., actual_overlap_samples)
                fade_in = np.linspace(0., 1., actual_overlap_samples)

                if i == 0:
                    out_chunk[-actual_overlap_samples:] *= fade_out
                elif i < len(chunks) - 1:
                    out_chunk[:actual_overlap_samples] *= fade_in
                    out_chunk[-actual_overlap_samples:] *= fade_out
                else:
                    out_chunk[:actual_overlap_samples] *= fade_in

            start = i * (output_chunk_samples - output_overlap_samples if enable_overlap else output_chunk_samples)
            end = start + out_chunk.shape[0]
            reconstructed_channels[ch_idx][0, start:end] += out_chunk.flatten()

        reconstructed_audio = np.stack(reconstructed_channels, axis=-1) if is_stereo else reconstructed_channels[0]

        if multiband_ensemble:
            low, _ = librosa.load(input_file, sr=48000, mono=False)
            output = match_array_shapes(reconstructed_audio[0].T, low)
            low = lr_filter(low.T, crossover_freq, 'lowpass', order=10)
            high = lr_filter(output.T, crossover_freq, 'highpass', order=10)
            high = lr_filter(high, 23000, 'lowpass', order=2)
            output = low + high
        else:
            output = reconstructed_audio[0]
        # print(output, type(output))
        return output


    def predict(self,
        input_file: Path = Input(description="Audio to upsample"),
        ddim_steps: int = Input(description="Number of inference steps", default=50, ge=10, le=500),
        guidance_scale: float = Input(description="Scale for classifier free guidance", default=3.5, ge=1.0, le=20.0),
        overlap: float = Input(description="overlap size", default=0.04),
        chunk_size: float = Input(description="chunksize", default=10.24),
        seed: int = Input(description="Random seed. Leave blank to randomize the seed", default=None),
        output_folder: str = "output",
        multiband_ensemble: bool = False,
        input_cutoff: int = 12000,
        edm_master: bool = False,
        target_lufs: float = None,
        crossover_freq: float = 10000.0,
        tempo_sync: bool = True,
        target_bpm: float = 0.0,
        hybrid_dual_gpu: bool = True,
        chunk_batch_size: int = 6,
        sampler_type: str = "ddim",
        vocoder_precision: str = "fp16_hybrid",
        genre_profile: str = "melodic_techno",
        high_lpf_cutoff: float = None,
    ) -> Path:
        input_file_str = str(input_file)
        if seed == 0 or seed is None:
            seed = random.randint(0, 2**32 - 1)
        print(f"Setting seed to: {seed}")
        print(f"overlap = {overlap}")
        print(f"guidance_scale = {guidance_scale}")
        print(f"ddim_steps = {ddim_steps}")
        print(f"chunk_size = {chunk_size}")
        print(f"multiband_ensemble = {multiband_ensemble}")
        print(f"edm_master = {edm_master}")
        print(f"tempo_sync = {tempo_sync}")
        print(f"input file = {os.path.basename(input_file_str)}")
        
        output_dir = output_folder if output_folder else "output"
        os.makedirs(output_dir, exist_ok=True)
        waveform = self.process_audio(
            input_file_str,
            chunk_size=chunk_size,
            overlap=overlap,
            seed=seed,
            guidance_scale=guidance_scale,
            ddim_steps=ddim_steps,
            input_cutoff=input_cutoff,
            multiband_ensemble=multiband_ensemble,
            tempo_sync=tempo_sync,
            target_bpm=target_bpm if target_bpm and target_bpm > 0 else None,
            hybrid_dual_gpu=hybrid_dual_gpu,
            chunk_batch_size=chunk_batch_size,
            sampler_type=sampler_type,
            vocoder_precision=vocoder_precision,
        )
        
        target_ceiling = 10.0 ** (-0.30 / 20.0)  # ~ 0.96605 (-0.30 dBFS Beatport headroom)
        peak = float(np.max(np.abs(waveform))) if waveform.size > 0 else 0.0
        if peak > target_ceiling:
            waveform = waveform * (target_ceiling / peak)

        raw_filename = os.path.splitext(os.path.basename(input_file_str))[0]
        filename = sanitize_output_name(raw_filename)
        run_out_dir = create_timestamped_output_dir(output_dir, filename)
        out_filepath = os.path.join(run_out_dir, f"SR_{filename}.wav")
        sf.write(out_filepath, data=waveform, samplerate=48000, subtype="PCM_24")
        print(f"[Phase 1] AudioSR file created (48kHz / 24-bit PCM): {out_filepath}")
        del waveform
        offload_model_to_cpu(self.audiosr)
        clear_vram_cache()

        master_filepath = None
        final_path = out_filepath
        if edm_master:
            master_filepath = os.path.join(run_out_dir, f"MASTER_{filename}.wav")
            orig_for_master = input_file_str
            if tempo_sync:
                orig_48k, _ = librosa.load(input_file_str, sr=48000, mono=False)
                eff_bpm = target_bpm if (target_bpm and target_bpm > 0) else None
                warped_orig, _ = warp_audio_to_target_bpm(orig_48k, sr=48000, target_bpm=eff_bpm)
                orig_for_master = warped_orig.T if warped_orig.ndim == 2 else warped_orig
            run_edm_mastering_postprocess(
                original_audio=orig_for_master,
                sr_audio=out_filepath,
                output_path=master_filepath,
                crossover_freq=crossover_freq,
                target_lufs=target_lufs,
                ceiling_dbtp=-0.3,
                high_lpf_cutoff=high_lpf_cutoff,
                export_sr=44100,
                export_subtype="PCM_16",
                sr=48000,
                genre_profile=genre_profile,
            )
            print(f"[Phase 2] Club Master file created (44.1kHz / 16-bit PCM): {master_filepath}")
            final_path = master_filepath

        print(f"\n=======================================================")
        print(f"✅ HOÀN TẤT XUẤT 2 FILE:")
        print(f"📁 1. File AudioSR AI (48kHz / 24-bit): {out_filepath}")
        if master_filepath:
            print(f"📁 2. File Club Master (44.1kHz / 16-bit): {master_filepath}")
        print(f"=======================================================\n")

        try:
            return Path(final_path)
        except NotImplementedError:
            return pathlib.Path(final_path)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="AudioSR Super-Resolution & EDM/Club Mastering CLI.")
    parser.add_argument("--input", help="Path to input audio file", required=True)
    parser.add_argument("--output", help="Output folder", default="output")
    parser.add_argument("--ddim_steps", help="Number of ddim steps", type=int, required=False, default=50)
    parser.add_argument("--chunk_size", help="chunk size", type=float, required=False, default=10.24)
    parser.add_argument("--guidance_scale", help="Guidance scale value",  type=float, required=False, default=3.5)
    parser.add_argument("--seed", help="Seed value, 0 = random seed", type=int, required=False, default=0)
    parser.add_argument("--overlap", help="overlap value", type=float, required=False, default=0.04)
    parser.add_argument("--multiband_ensemble", action="store_true", help="Use multiband ensemble with input")
    parser.add_argument("--input_cutoff", help="Define the crossover of audio input in the multiband ensemble", type=int, required=False, default=12000)
    parser.add_argument("--edm_master", action="store_true", help="Run final Genre-Calibrated Mastering post-processing stage after AudioSR")
    parser.add_argument("--genre", help="Genre profile: techno_dark, melodic_techno, house_groove, festival_edm, bass_dnb, pop_hiphop, vocal_acapella", type=str, required=False, default="melodic_techno")
    parser.add_argument("--high_lpf", help="Optional override for Studio High-Air LPF cutoff in Hz (e.g. 18500 for Dark Techno)", type=float, required=False, default=None)
    parser.add_argument("--target_lufs", help="Target Drop Short-Term LUFS (default: from genre profile)", type=float, required=False, default=None)
    parser.add_argument("--crossover_freq", help="FIR Linear-Phase crossover frequency in Hz (default: 10000)", type=float, required=False, default=10000.0)
    parser.add_argument("--no_tempo_sync", action="store_true", help="Disable Tempo-Aware stabilization during Upscale")
    parser.add_argument("--target_bpm", help="Target BPM for Tempo Stabilization (0 = auto)", type=float, required=False, default=0.0)
    parser.add_argument("--no_igpu", action="store_true", help="Disable Intel iGPU Hybrid acceleration (use CUDA only)")
    parser.add_argument("--chunk_batch_size", help="Multi-chunk batch size on RTX GPU: 1/2/4/6/8 (default: 6)", type=int, required=False, default=6)
    parser.add_argument("--sampler", help="Sampler type: ddim or dpmpp_2m (default: ddim)", type=str, required=False, default="ddim")
    parser.add_argument("--vocoder_precision", help="HiFi-GAN Vocoder precision: fp16_hybrid, bf16_hybrid, or fp32 (default: fp16_hybrid)", type=str, required=False, default="fp16_hybrid")

    args = parser.parse_args()

    p = Predictor()
    p.setup(device='auto')

    out = p.predict(
        args.input,
        ddim_steps=args.ddim_steps,
        guidance_scale=args.guidance_scale,
        seed=args.seed,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        output_folder=args.output,
        multiband_ensemble=args.multiband_ensemble,
        input_cutoff=args.input_cutoff,
        edm_master=args.edm_master,
        target_lufs=args.target_lufs,
        crossover_freq=args.crossover_freq,
        tempo_sync=not args.no_tempo_sync,
        target_bpm=args.target_bpm,
        hybrid_dual_gpu=not args.no_igpu,
        chunk_batch_size=args.chunk_batch_size,
        sampler_type=args.sampler,
        vocoder_precision=args.vocoder_precision,
        genre_profile=args.genre,
        high_lpf_cutoff=args.high_lpf,
    )

    del p
    gc.collect()
    torch.cuda.empty_cache()

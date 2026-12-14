import os
import re

import yaml
import torch
import torchaudio
import numpy as np
import torch.nn.functional as F
import gc

import audiosr.latent_diffusion.modules.phoneme_encoder.text as text
from audiosr.latent_diffusion.models.ddpm import LatentDiffusion
from audiosr.latent_diffusion.util import get_vits_phoneme_ids_no_padding
from audiosr.utils import (
    default_audioldm_config,
    download_checkpoint,
    read_audio_file,
    lowpass_filtering_prepare_inference,
    wav_feature_extraction,
    normalize_wav,
    pad_wav,
)
import os


def seed_everything(seed):
    import random, os
    import numpy as np
    import torch

    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False


def text2phoneme(data):
    return text._clean_text(re.sub(r"<.*?>", "", data), ["english_cleaners2"])


def text_to_filename(text):
    return text.replace(" ", "_").replace("'", "_").replace('"', "_")


def extract_kaldi_fbank_feature(waveform, sampling_rate, log_mel_spec):
    norm_mean = -4.2677393
    norm_std = 4.5689974

    if sampling_rate != 16000:
        waveform_16k = torchaudio.functional.resample(
            waveform, orig_freq=sampling_rate, new_freq=16000
        )
    else:
        waveform_16k = waveform

    waveform_16k = waveform_16k - waveform_16k.mean()
    fbank = torchaudio.compliance.kaldi.fbank(
        waveform_16k,
        htk_compat=True,
        sample_frequency=16000,
        use_energy=False,
        window_type="hanning",
        num_mel_bins=128,
        dither=0.0,
        frame_shift=10,
    )

    TARGET_LEN = log_mel_spec.size(0)

    # cut and pad
    n_frames = fbank.shape[0]
    p = TARGET_LEN - n_frames
    if p > 0:
        m = torch.nn.ZeroPad2d((0, 0, 0, p))
        fbank = m(fbank)
    elif p < 0:
        fbank = fbank[:TARGET_LEN, :]

    fbank = (fbank - norm_mean) / (norm_std * 2)

    return {"ta_kaldi_fbank": fbank}  # [1024, 128]


def make_batch_for_super_resolution(
    input_file,
    waveform=None,
    fbank=None,
    sampling_rate=48000,
    cutoff_hz=None,
):
    if waveform is None:
        # Original logic if no waveform is provided
        log_mel_spec, stft, waveform, duration, target_frame = read_audio_file(input_file)
    else:
        # Fast in-memory path (no disk temp WAV I/O)
        wf = np.asarray(waveform, dtype=np.float32)
        if wf.ndim == 1:
            wf = wf[None, :]
        elif wf.ndim == 2 and wf.shape[0] > wf.shape[1]:
            wf = wf.T[:1, :]
        else:
            wf = wf[:1, :]

        if sampling_rate != 48000:
            wf_t = torch.from_numpy(wf)
            wf = torchaudio.functional.resample(wf_t, int(sampling_rate), 48000).numpy()
            sampling_rate = 48000

        duration = wf.shape[-1] / float(sampling_rate)
        # Pad cleanly to a multiple of 5.12s (avoid float modulo precision drift on exact 5.12s)
        n_blocks = max(1, int(np.ceil((duration - 1e-6) / 5.12)))
        pad_duration = n_blocks * 5.12
        target_frame = int(round(pad_duration * 100))

        wf_norm = normalize_wav(wf[0])[None, :]
        waveform = pad_wav(wf_norm, target_length=int(round(sampling_rate * pad_duration)))

        log_mel_spec, stft = wav_feature_extraction(torch.from_numpy(waveform), target_frame)

    batch = {
        "waveform": torch.FloatTensor(waveform),
        "stft": torch.FloatTensor(stft),
        "log_mel_spec": torch.FloatTensor(log_mel_spec),
        "sampling_rate": 48000,
    }

    batch.update(lowpass_filtering_prepare_inference(batch, cutoff_hz=cutoff_hz))

    assert "waveform_lowpass" in batch.keys()
    lowpass_mel, _ = wav_feature_extraction(
        batch["waveform_lowpass"], target_frame
    )
    batch["lowpass_mel"] = lowpass_mel

    for k in batch.keys():
        if isinstance(batch[k], torch.Tensor):
            batch[k] = batch[k].float().unsqueeze(0)

    return batch, duration


def make_multi_chunk_batch(waveforms, sampling_rate=48000, cutoff_hz=None):
    """Build a single stacked multi-chunk batch tensor in memory (zero disk I/O)."""
    if not waveforms:
        return None, 0.0
    sub_batches = []
    durations = []
    for wf in waveforms:
        b, dur = make_batch_for_super_resolution(
            None, waveform=wf, sampling_rate=sampling_rate, cutoff_hz=cutoff_hz
        )
        sub_batches.append(b)
        durations.append(dur)

    if len(sub_batches) == 1:
        return sub_batches[0], durations[0]

    merged = {}
    for k, v in sub_batches[0].items():
        if isinstance(v, torch.Tensor):
            merged[k] = torch.cat([sb[k] for sb in sub_batches], dim=0)
        else:
            merged[k] = v
    return merged, durations[0]


def round_up_duration(duration):
    return int(round(duration / 2.5) + 1) * 2.5


def clear_vram_cache():
    """Force Python GC and release cached CUDA memory blocks back to the OS."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass


def _resolve_device(device):
    if device is None or device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        elif torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            return torch.device("cpu")
    return torch.device(device)


def _resolve_compute_dtype(device, dtype="auto"):
    if isinstance(dtype, torch.dtype):
        return dtype
    if device.type != "cuda":
        return torch.float32
    d = str(dtype or "auto").strip().lower()
    if d in ("fp32", "float32", "float"):
        return torch.float32
    if d in ("bf16", "bfloat16"):
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if d in ("fp16", "float16", "half"):
        return torch.float16
    # "auto" on CUDA: prefer bfloat16 on Ampere/Ada+ (same dynamic range as fp32, no overflow), else fp16
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def _can_share_first_stage_vae(state_dict):
    """Check whether cond_stage_models.0.vae encoder/quant_conv weights match first_stage_model exactly."""
    checked = 0
    for k, v in state_dict.items():
        if k.startswith("first_stage_model.encoder.") or k.startswith("first_stage_model.quant_conv."):
            cond_k = "cond_stage_models.0.vae." + k[len("first_stage_model."):]
            if cond_k not in state_dict:
                return False
            if not torch.equal(v, state_dict[cond_k]):
                return False
            checked += 1
    return checked > 0


def offload_model_to_cpu(latent_diffusion):
    """Move an AudioSR model off GPU to CPU RAM and free CUDA cache while idle or during CPU post-processing."""
    if latent_diffusion is None:
        return
    try:
        current_dev = latent_diffusion.betas.device
    except Exception:
        current_dev = getattr(latent_diffusion, "device", torch.device("cpu"))
    if isinstance(current_dev, str):
        current_dev = torch.device(current_dev)
    if current_dev.type == "cuda":
        latent_diffusion.to(torch.device("cpu"))
        latent_diffusion.device = torch.device("cpu")
        clear_vram_cache()


def ensure_model_on_device(latent_diffusion, device=None):
    """Ensure the AudioSR model is loaded on its target compute device before inference."""
    if latent_diffusion is None:
        return
    target = _resolve_device(device) if device is not None else getattr(latent_diffusion, "_preferred_device", None)
    if target is None:
        target = _resolve_device("auto")
    try:
        current_dev = latent_diffusion.betas.device
    except Exception:
        current_dev = getattr(latent_diffusion, "device", torch.device("cpu"))
    if isinstance(current_dev, str):
        current_dev = torch.device(current_dev)
    if current_dev != target:
        latent_diffusion.to(target)
        latent_diffusion.device = target


def set_vocoder_precision(latent_diffusion, vocoder_precision="fp16_hybrid"):
    """Hot-switch HiFi-GAN Vocoder precision ('fp16_hybrid', 'bf16_hybrid', or 'fp32') without reloading."""
    if latent_diffusion is None:
        return "fp32"
    fs = getattr(latent_diffusion, "first_stage_model", None)
    voc = getattr(fs, "vocoder", None) if fs is not None else None
    if voc is None:
        return "fp32"
    if hasattr(voc, "set_precision"):
        mode = voc.set_precision(vocoder_precision)
        latent_diffusion._vocoder_precision = mode
        return mode
    return "fp32"


def build_model(
    ckpt_path=None,
    config=None,
    device=None,
    model_name="basic",
    dtype="auto",
    vocoder_fp32=False,
    vocoder_precision="fp16_hybrid",
):
    device = _resolve_device(device)
    compute_dtype = _resolve_compute_dtype(device, dtype=dtype)
    eff_voc_prec = "fp32" if vocoder_fp32 else str(vocoder_precision or "fp16_hybrid")

    print("Loading AudioSR: %s" % model_name)
    print(
        "Loading model on %s (compute_dtype=%s, vocoder=%s)"
        % (device, str(compute_dtype).replace("torch.", ""), eff_voc_prec)
    )

    if ckpt_path is None:
        ckpt_path = download_checkpoint(model_name)

    if config is not None:
        assert type(config) is str
        config = yaml.load(open(config, "r"), Loader=yaml.FullLoader)
    else:
        config = default_audioldm_config(model_name)

    # Load checkpoint on CPU first so we can inspect/prune unused training-only & duplicate weights
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    state_dict = checkpoint.get("state_dict", checkpoint)

    can_share_vae = _can_share_first_stage_vae(state_dict)

    # Prune keys that are never used during AudioSR inference (CLAP ~764MB, EMA ~985MB, duplicate VAE/Vocoder ~1579MB)
    pruned_sd = {}
    for k, v in state_dict.items():
        if k.startswith("clap.") or k.startswith("model_ema."):
            continue
        if can_share_vae and k.startswith("cond_stage_models.0.vae."):
            continue
        if (not can_share_vae) and (
            k.startswith("cond_stage_models.0.vae.decoder.")
            or k.startswith("cond_stage_models.0.vae.post_quant_conv.")
            or k.startswith("cond_stage_models.0.vae.vocoder.")
        ):
            continue
        pruned_sd[k] = v

    del checkpoint, state_dict

    model_params = dict(config["model"]["params"])
    model_params["device"] = device
    model_params["use_ema"] = False
    model_params["load_clap"] = False
    model_params["share_first_stage_vae"] = can_share_vae

    latent_diffusion = LatentDiffusion(**model_params)

    if not can_share_vae:
        for cond_mod in latent_diffusion.cond_stage_models:
            if hasattr(cond_mod, "drop_unused_decoder_and_vocoder"):
                cond_mod.drop_unused_decoder_and_vocoder()

    latent_diffusion.load_state_dict(pruned_sd, strict=False)
    del pruned_sd
    gc.collect()

    latent_diffusion.eval()
    for p in latent_diffusion.parameters():
        p.requires_grad_(False)

    # Cast heavy compute modules (UNet + VAE encoder/decoder) to half/bf16 on CUDA to halve VRAM & boost Tensor Cores
    if compute_dtype != torch.float32:
        latent_diffusion.model.to(dtype=compute_dtype)
        fs = latent_diffusion.first_stage_model
        fs.encoder.to(dtype=compute_dtype)
        fs.decoder.to(dtype=compute_dtype)
        fs.quant_conv.to(dtype=compute_dtype)
        fs.post_quant_conv.to(dtype=compute_dtype)
        if not can_share_vae:
            for cond_mod in latent_diffusion.cond_stage_models:
                if getattr(cond_mod, "vae", None) is not None:
                    cond_mod.vae.encoder.to(dtype=compute_dtype)
                    cond_mod.vae.quant_conv.to(dtype=compute_dtype)

    latent_diffusion = latent_diffusion.to(device)
    latent_diffusion.device = device
    latent_diffusion._preferred_device = device
    latent_diffusion._compute_dtype = compute_dtype
    latent_diffusion._model_name = model_name

    # Apply HiFi-GAN Vocoder precision (Hybrid BF16 torso + FP32 output head by default on CUDA)
    set_vocoder_precision(latent_diffusion, eff_voc_prec)

    # Optimize UNet 2D convolutions with channels_last (NHWC) for CUDA Tensor Cores
    if device.type == "cuda":
        try:
            latent_diffusion.model.to(memory_format=torch.channels_last)
            latent_diffusion.model.diffusion_model._use_channels_last = True
        except Exception:
            latent_diffusion.model.diffusion_model._use_channels_last = False

    if device.type == "cuda":
        alloc_mb = torch.cuda.memory_allocated(device) / (1024 ** 2)
        print(f"AudioSR loaded on {device} | VRAM allocated: {alloc_mb:.1f} MB (shared_vae={can_share_vae})")

    return latent_diffusion


def super_resolution(
    latent_diffusion,
    input_file,
    seed=42,
    ddim_steps=200,
    guidance_scale=3.5,
    latent_t_per_second=12.8,
    config=None,
    ddim_callback=None,
    sampler_type="ddim",
    waveform_array=None,
    sampling_rate=48000,
    cutoff_hz=None,
):
    seed_everything(int(seed))
    ensure_model_on_device(latent_diffusion)

    batch, duration = make_batch_for_super_resolution(
        input_file,
        waveform=waveform_array,
        sampling_rate=sampling_rate,
        cutoff_hz=cutoff_hz,
    )

    try:
        with torch.inference_mode():
            waveform = latent_diffusion.generate_batch(
                batch,
                unconditional_guidance_scale=guidance_scale,
                ddim_steps=ddim_steps,
                duration=duration,
                callback=ddim_callback,
                sampler_type=sampler_type,
            )
    finally:
        del batch

    return waveform


def super_resolution_batch(
    latent_diffusion,
    waveforms,
    sampling_rate=48000,
    seed=42,
    ddim_steps=50,
    guidance_scale=3.5,
    ddim_callback=None,
    sampler_type="ddim",
    external_encode_fn=None,
    external_decode_fn=None,
    external_vocoder_fn=None,
    cutoff_hz=None,
):
    """Run AudioSR on a batch of N in-memory 1D waveforms simultaneously (zero disk I/O)."""
    if not waveforms:
        return []
    seed_everything(int(seed))
    ensure_model_on_device(latent_diffusion)

    batch, duration = make_multi_chunk_batch(
        waveforms, sampling_rate=sampling_rate, cutoff_hz=cutoff_hz
    )
    try:
        with torch.inference_mode():
            out_batch = latent_diffusion.generate_batch(
                batch,
                unconditional_guidance_scale=guidance_scale,
                ddim_steps=ddim_steps,
                duration=duration,
                callback=ddim_callback,
                sampler_type=sampler_type,
                external_encode_fn=external_encode_fn,
                external_decode_fn=external_decode_fn,
                external_vocoder_fn=external_vocoder_fn,
            )
    finally:
        del batch

    # out_batch shape: (B, 1, samples) -> return list of 1D float32 arrays
    return [np.squeeze(out_batch[i]).astype(np.float32, copy=False) for i in range(out_batch.shape[0])]


def super_resolution_long_audio(
    latent_diffusion,
    input_file,
    seed=42,
    ddim_steps=200,
    guidance_scale=3.5,
    chunk_duration_s=15,
    overlap_duration_s=2
):
    """
    Processes a long audio file by chunking it, running super-resolution on each chunk,
    and reconstructing the full audio with cross-fading in overlap regions.
    """
    seed_everything(int(seed))
    ensure_model_on_device(latent_diffusion)

    if chunk_duration_s <= overlap_duration_s:
        raise ValueError("Chunk duration must be greater than overlap duration.")
    
    # 1. Load the entire audio file once
    waveform, sr = torchaudio.load(input_file)

    # Resample to 48000 Hz
    if sr != 48000:
        resampler = torchaudio.transforms.Resample(sr, 48000)
        waveform = resampler(waveform)
        sr = 48000

    # Ensure waveform is mono for processing
    if waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)
    
    waveform = waveform.unsqueeze(0) # Add a batch dimension

    # 2. Define chunk and overlap sizes in samples
    chunk_samples = int(chunk_duration_s * sr)
    overlap_samples = int(overlap_duration_s * sr)
    step_samples = chunk_samples - overlap_samples
    total_samples = waveform.shape[2]
    
    # Create a buffer for the final output
    final_waveform = torch.zeros_like(waveform)
    # Create a buffer to track overlap contributions for normalization
    overlap_contribution_map = torch.zeros_like(waveform)

    # 3. Create a linear fade-in/fade-out window for cross-fading
    fade_window = torch.hann_window(2 * overlap_samples, periodic=False)
    fade_in = fade_window[:overlap_samples]
    fade_out = fade_window[overlap_samples:]

    # 4. Iterate over chunks
    for start_sample in range(0, total_samples, step_samples):
        end_sample = start_sample + chunk_samples
        
        # Get the current chunk
        chunk_waveform = waveform[:, :, start_sample:end_sample]
        
        # *** NEW: Record the original peak amplitude of the chunk ***
        # Add a small epsilon to avoid division by zero for silent chunks
        original_peak = torch.max(torch.abs(chunk_waveform)) + 1e-8
        
        # Pad the last chunk if it's shorter than chunk_samples
        current_chunk_len = chunk_waveform.shape[2]
        if current_chunk_len < chunk_samples:
            padding_needed = chunk_samples - current_chunk_len
            chunk_waveform = F.pad(chunk_waveform, (0, padding_needed))

        print(f"Processing chunk from {start_sample/sr:.2f}s to {end_sample/sr:.2f}s")

        # --- This part replaces the original `super_resolution` logic ---
        # Prepare batch from the waveform chunk directly
        batch, duration = make_batch_for_super_resolution(None, waveform=chunk_waveform.squeeze(0).numpy())
        
        with torch.inference_mode():
            # Run inference on the single chunk
            processed_chunk = latent_diffusion.generate_batch(
                batch,
                unconditional_guidance_scale=guidance_scale,
                ddim_steps=ddim_steps,
                duration=duration,
            ) # This should return a tensor
        
        # Ensure the processed chunk is a tensor
        if isinstance(processed_chunk, np.ndarray):
            processed_chunk = torch.from_numpy(processed_chunk)

        # Trim padding from the last chunk if necessary
        processed_chunk = processed_chunk[:, :, :current_chunk_len]

        # *** NEW: Rescale the output chunk to match the original peak volume ***
        processed_peak = torch.max(torch.abs(processed_chunk)) + 1e-8
        # Apply the scaling factor
        processed_chunk = (processed_chunk / processed_peak) * original_peak

        # 5. Apply cross-fading window to the overlap regions
        # The very first chunk has no left overlap to fade in
        if start_sample > 0:
            processed_chunk[:, :, :overlap_samples] *= fade_in
        
        # The very last chunk has no right overlap to fade out
        if end_sample < total_samples:
            processed_chunk[:, :, -overlap_samples:] *= fade_out

        # 6. Add the processed chunk to the final waveform (Overlap-Add)
        final_waveform[:, :, start_sample:end_sample] += processed_chunk.to(final_waveform.device)

        # Update the contribution map for normalization
        window_contribution = torch.ones(current_chunk_len)
        if start_sample > 0:
            window_contribution[:overlap_samples] = fade_in
        if end_sample < total_samples:
            window_contribution[-overlap_samples:] = fade_out
        overlap_contribution_map[:, :, start_sample:end_sample] += window_contribution.to(overlap_contribution_map.device)

        # Clean up memory
        del batch, processed_chunk
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 7. Normalize the overlapping regions
    # Avoid division by zero in non-overlapping parts
    overlap_contribution_map[overlap_contribution_map == 0] = 1.0
    final_waveform /= overlap_contribution_map
    
    # Clamp the final output to avoid clipping
    final_waveform = torch.clamp(final_waveform, -1.0, 1.0)
    
    return final_waveform.squeeze(0) # Remove batch dimension before saving

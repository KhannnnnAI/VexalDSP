"""
Evaluate Causal Streaming Band-SCNet ONNX Model on MUSDB18-HQ Test Set (50 Tracks)
Computes median SDR (dB) per stem (Vocals, Drums, Bass, Other) + overall median SDR + Null-Sum error.

Usage:
  python eval_sdr_musdb.py --onnx assets/models/live_stems/band_scnet_causal_fp16.onnx --max-tracks 50
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import fast_bss_eval
import numpy as np
import torch  # Load CUDA/cuDNN DLLs before onnxruntime-gpu
import onnxruntime as ort
import soundfile as sf

STEM_NAMES = ("vocals", "drums", "bass", "other")
N_FFT = 2048
HOP = 512


def run_streaming_onnx_on_waveform(sess: ort.InferenceSession, mix_stereo: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Exact hop-by-hop causal STFT -> ONNX Stateful -> cRM + Mixture Consistency -> OLA iSTFT
    matching Rust `CausalStftProcessor` 1:1.
    mix_stereo: `[L, 2]` float32
    Returns: `(stems [4, L, 2], avg_infer_ms)`
    """
    n_samples = mix_stereo.shape[0]
    f_bins = N_FFT // 2 + 1
    n_idx = np.arange(N_FFT, dtype=np.float32)
    win = np.sqrt(np.maximum(0.0, 0.5 * (1.0 - np.cos(2.0 * np.pi * n_idx / N_FFT))))
    ola_scale = 1.0 / 2.0  # 75% overlap sqrt-Hann sum(w^2) == 2.0

    # Prepare zero initial hidden states from ONNX metadata
    inputs = sess.get_inputs()
    in_names = [i.name for i in inputs]
    states = []
    for inp in inputs[1:]:
        shape = [d if isinstance(d, int) and d > 0 else 1 for d in inp.shape]
        states.append(np.zeros(shape, dtype=np.float32))

    pad_len = ((n_samples + HOP - 1) // HOP) * HOP + N_FFT
    padded = np.zeros((pad_len, 2), dtype=np.float32)
    padded[:n_samples] = mix_stereo

    out_ola = np.zeros((4, pad_len, 2), dtype=np.float32)
    total_infer_s = 0.0
    n_hops = (pad_len - N_FFT) // HOP + 1

    for h in range(n_hops):
        start = h * HOP
        seg_l = padded[start : start + N_FFT, 0] * win
        seg_r = padded[start : start + N_FFT, 1] * win
        spec_l = np.fft.rfft(seg_l).astype(np.complex64)
        spec_r = np.fft.rfft(seg_r).astype(np.complex64)

        packed = np.stack([spec_l.real, spec_l.imag, spec_r.real, spec_r.imag], axis=0)[None, :, :, None]
        feed = {in_names[0]: packed}
        for i, st in enumerate(states):
            feed[in_names[i + 1]] = st

        t0 = time.perf_counter()
        outs = sess.run(None, feed)
        total_infer_s += time.perf_counter() - t0

        masks = outs[0][0, :, :, :, 0]  # [4, 4, F]
        states = outs[1:]

        # Apply cRM + Mixture Consistency
        x_l = spec_l
        x_r = spec_r
        s_l = np.empty((4, f_bins), dtype=np.complex64)
        s_r = np.empty((4, f_bins), dtype=np.complex64)
        for s in range(4):
            ml = masks[s, 0] + 1j * masks[s, 1]
            mr = masks[s, 2] + 1j * masks[s, 3]
            s_l[s] = ml * x_l
            s_r[s] = mr * x_r

        corr_l = 0.25 * (x_l - s_l.sum(axis=0))
        corr_r = 0.25 * (x_r - s_r.sum(axis=0))
        s_l += corr_l
        s_r += corr_r

        for s in range(4):
            out_ola[s, start : start + N_FFT, 0] += np.fft.irfft(s_l[s], n=N_FFT).astype(np.float32) * win * ola_scale
            out_ola[s, start : start + N_FFT, 1] += np.fft.irfft(s_r[s], n=N_FFT).astype(np.float32) * win * ola_scale

    avg_ms = (total_infer_s * 1000.0) / max(1, n_hops)
    return out_ola[:, :n_samples, :], avg_ms


def evaluate(args: argparse.Namespace) -> None:
    test_root = Path(args.musdb_root) / "test"
    tracks = sorted([p for p in test_root.iterdir() if p.is_dir()])[: args.max_tracks]
    assert tracks, f"No test tracks found in {test_root}"

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if args.cuda else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(args.onnx, providers=providers)
    print(f"Evaluating {args.onnx} on {len(tracks)} MUSDB18-HQ test tracks (EP={sess.get_providers()[0]})...")

    per_stem_sdrs = {s: [] for s in STEM_NAMES}
    null_errs = []
    infer_times = []

    for idx, tr in enumerate(tracks, 1):
        mix, sr = sf.read(str(tr / "mixture.wav"), dtype="float32")
        if args.max_sec > 0:
            mix = mix[: int(args.max_sec * sr)]
        refs = np.stack([sf.read(str(tr / f"{s}.wav"), dtype="float32")[0][: mix.shape[0]] for s in STEM_NAMES], axis=0)

        preds, avg_ms = run_streaming_onnx_on_waveform(sess, mix)
        infer_times.append(avg_ms)

        # Null-Sum check (ignoring edge N_FFT samples)
        sl = slice(N_FFT, max(N_FFT + 1, mix.shape[0] - N_FFT))
        null_diff = np.max(np.abs(preds[:, sl, :].sum(axis=0) - mix[sl, :]))
        null_db = 20.0 * np.log10(max(float(null_diff), 1e-12))
        null_errs.append(null_db)

        # Fast BSS Eval SDR per stem (averaged across L/R)
        track_sdrs = {}
        for s_idx, s_name in enumerate(STEM_NAMES):
            ref_s = refs[s_idx, sl, :].T   # [2, T]
            est_s = preds[s_idx, sl, :].T  # [2, T]
            if np.sqrt(np.mean(ref_s ** 2)) < 1e-4:
                continue
            sdr = fast_bss_eval.sdr(ref_s, est_s)
            val = float(np.median(sdr))
            per_stem_sdrs[s_name].append(val)
            track_sdrs[s_name] = val

        summary = " ".join(f"{k}={v:.2f}" for k, v in track_sdrs.items())
        print(f"[{idx:02d}/{len(tracks)}] {tr.name[:32]:32s} | {summary} | infer={avg_ms:.2f}ms | null={null_db:.1f}dBFS")

    print("\n=== MUSDB18-HQ MEDIAN SDR SUMMARY ===")
    medians = []
    for s in STEM_NAMES:
        med = float(np.median(per_stem_sdrs[s])) if per_stem_sdrs[s] else float("nan")
        medians.append(med)
        print(f"  {s:8s}: {med:.2f} dB")
    print(f"  OVERALL : {np.nanmean(medians):.2f} dB (Target > 7.5 dB)")
    print(f"  Avg Infer: {np.mean(infer_times):.2f} ms/hop | Worst Null-Sum: {np.max(null_errs):.1f} dBFS")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=str, required=True)
    ap.add_argument("--musdb-root", type=str, default=r"C:\Datasets\musdb18hq")
    ap.add_argument("--max-tracks", type=int, default=50)
    ap.add_argument("--max-sec", type=float, default=30.0, help="Seconds per track (0 = full track)")
    ap.add_argument("--cuda", action="store_true", help="Use Python ORT CUDA EP (default: CPU EP for ORT 1.16 stability)")
    evaluate(ap.parse_args())

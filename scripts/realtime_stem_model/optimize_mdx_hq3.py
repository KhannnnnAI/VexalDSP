"""
Phase 1: Optimize UVR-MDX-NET-Inst_HQ_3.onnx for Real-Time VexalDSP (< 145 ms)
- Rewrites static time axis dim_t: 256 -> 32 (8x FLOPs reduction, zero retraining!)
- Folds BatchNormalization into Conv via onnxsim.simplify
- Exports FP16 (keep_io_types=True for DirectML/CUDA) and Dynamic INT8 (CPU fallback)
- Benchmarks Vocal SDR on MUSDB18-HQ test tracks comparing:
    (a) Full UVR offline dim_t=256
    (b) Sliding causal dim_t=32 with lookahead=512 / 1024 / 2048 & 16ms Hann OLA
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import onnxsim
import soundfile as sf
import torch
from onnx import shape_inference
from onnxconverter_common import float16
from onnxruntime.quantization import QuantType, quantize_dynamic

# Compatibility shim for onnx >= 1.16 with onnxruntime 1.16 quantization helper
if not hasattr(onnx, "mapping"):
    from onnx import helper as _onnx_helper

    class _OnnxMappingShim:
        TENSOR_TYPE_TO_NP_TYPE = {}
        for _tid in range(1, 17):
            try:
                TENSOR_TYPE_TO_NP_TYPE[_tid] = _onnx_helper.tensor_dtype_to_np_dtype(_tid)
            except Exception:
                pass

    onnx.mapping = _OnnxMappingShim()

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_UVR_MDX = os.path.join(
    os.environ.get("LOCALAPPDATA", ""),
    "Programs",
    "Ultimate Vocal Remover",
    "models",
    "MDX_Net_Models",
    "UVR-MDX-NET-Inst_HQ_3.onnx",
)
DEFAULT_OUT_DIR = os.path.join(REPO_ROOT, "assets", "models", "live_stems")
DEFAULT_MUSDB_TEST = r"C:\Datasets\musdb18hq\test"

N_FFT = 6144
HOP_STFT = 1024
DIM_F = 3072
N_BINS = N_FFT // 2 + 1
COMPENSATE = 1.022


def rewrite_and_export(src_onnx: str, out_dir: str, dim_t: int = 32) -> Tuple[str, str, str]:
    assert dim_t >= 32 and dim_t % 32 == 0, f"dim_t must be a multiple of 32 (got {dim_t})"
    os.makedirs(out_dir, exist_ok=True)

    print(f"[1/4] Loading source MDX ONNX: {src_onnx}")
    model = onnx.load(src_onnx)
    g = model.graph

    # Clear cached intermediate value_info so shape_inference recomputes cleanly for new dim_t
    del g.value_info[:]

    for inp in g.input:
        dims = inp.type.tensor_type.shape.dim
        assert len(dims) == 4, f"Expected 4D input, got {len(dims)}D"
        dims[0].ClearField("dim_param")
        dims[0].dim_value = 1
        dims[1].dim_value = 4
        dims[2].dim_value = DIM_F
        dims[3].ClearField("dim_param")
        dims[3].dim_value = dim_t

    for outp in g.output:
        dims = outp.type.tensor_type.shape.dim
        if len(dims) == 4:
            dims[0].ClearField("dim_param")
            dims[0].dim_value = 1
            dims[1].dim_value = 4
            dims[2].dim_value = DIM_F
            dims[3].ClearField("dim_param")
            dims[3].dim_value = dim_t

    print(f"[2/4] Running shape inference + onnxsim simplify (dim_t={dim_t}, folding BatchNorm)...")
    model = shape_inference.infer_shapes(model)
    onnx.checker.check_model(model)

    inp_name = g.input[0].name
    m_simp, ok = onnxsim.simplify(
        model,
        overwrite_input_shapes={inp_name: [1, 4, DIM_F, dim_t]},
        perform_optimization=True,
    )
    if not ok:
        print("  Warning: onnxsim returned ok=False, keeping inferred model.")
        m_simp = model
    else:
        ops_before = len(model.graph.node)
        ops_after = len(m_simp.graph.node)
        print(f"  Simplified graph cleanly: {ops_before} -> {ops_after} nodes (BN folded into Conv).")

    fp32_path = os.path.join(out_dir, f"mdx_hq3_t{dim_t}_fp32.onnx")
    fp16_path = os.path.join(out_dir, f"mdx_hq3_t{dim_t}_fp16.onnx")
    int8_path = os.path.join(out_dir, f"mdx_hq3_t{dim_t}_int8.onnx")

    onnx.save(m_simp, fp32_path)

    print(f"[3/4] Converting to FP16 (keep_io_types=True) -> {fp16_path}")
    m_fp16 = float16.convert_float_to_float16(
        m_simp,
        keep_io_types=True,
        min_positive_val=1e-6,
        max_finite_val=65500.0,
    )
    onnx.save(m_fp16, fp16_path)

    print(f"[4/4] Quantizing to Dynamic INT8 (CPU fallback) -> {int8_path}")
    quantize_dynamic(
        model_input=fp32_path,
        model_output=int8_path,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )

    for p in (fp32_path, fp16_path, int8_path):
        print(f"  {os.path.basename(p)}: {os.path.getsize(p) / (1024 * 1024):.2f} MB")

    return fp32_path, fp16_path, int8_path


def _create_ort_session(onnx_path: str) -> ort.InferenceSession:
    avail = ort.get_available_providers()
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if "CUDAExecutionProvider" in avail
        else ["CPUExecutionProvider"]
    )
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(onnx_path, sess_options=opts, providers=providers)


def _run_mdx_single_chunk(
    sess: ort.InferenceSession,
    inp_name: str,
    window_t: torch.Tensor,
    device: torch.device,
    chunk_2xc: np.ndarray,
    dim_t: int,
) -> Tuple[np.ndarray, float]:
    """Run exact-length stereo chunk `(2, chunk_size)` -> returns `(2, chunk_size)` Instrumental + infer_ms."""
    chunk_size = HOP_STFT * (dim_t - 1)
    x_t = torch.from_numpy(np.ascontiguousarray(chunk_2xc, dtype=np.float32)).to(device)
    spec_c = torch.stft(
        x_t,
        n_fft=N_FFT,
        hop_length=HOP_STFT,
        window=window_t,
        center=True,
        return_complex=True,
    )  # (2, n_bins, dim_t)
    spec_ri = torch.view_as_real(spec_c)  # (2, n_bins, dim_t, 2)
    spec_4ch = spec_ri.permute(0, 3, 1, 2).reshape(1, 4, N_BINS, dim_t)
    spec_in = spec_4ch[:, :, :DIM_F, :].contiguous().cpu().numpy()

    t0 = time.perf_counter()
    out_np = sess.run(None, {inp_name: spec_in})[0]
    infer_ms = (time.perf_counter() - t0) * 1000.0

    out_t = torch.from_numpy(out_np).to(device)
    pad = torch.zeros((1, 4, N_BINS - DIM_F, dim_t), device=device, dtype=out_t.dtype)
    out_t = torch.cat([out_t, pad], dim=2)
    out_ri = out_t.reshape(2, 2, N_BINS, dim_t).permute(0, 2, 3, 1).contiguous()
    out_c = torch.view_as_complex(out_ri)
    wav_out = torch.istft(
        out_c,
        n_fft=N_FFT,
        hop_length=HOP_STFT,
        window=window_t,
        center=True,
        length=chunk_size,
    )
    return wav_out.cpu().numpy() * COMPENSATE, infer_ms


def run_sliding_causal_mdx(
    sess: ort.InferenceSession,
    audio_2xn: np.ndarray,
    dim_t: int,
    slide_hop: int,
    lookahead: int,
    fade_len: int = 704,
) -> Tuple[np.ndarray, np.ndarray, List[float]]:
    """
    Simulate exact Rust real-time sliding-window causal MDX runner:
    - Rolling context of `chunk_size = 1024 * (dim_t - 1)` samples
    - Slides every `slide_hop` samples
    - Extracts `[chunk_size - lookahead - slide_hop - fade_len : chunk_size - lookahead]`
    - Crossfades `fade_len` (16 ms) with Hann window against previous hop tail -> 0 click!
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    window_t = torch.hann_window(N_FFT, periodic=True, device=device)
    inp_name = sess.get_inputs()[0].name
    chunk_size = HOP_STFT * (dim_t - 1)

    n_total = audio_2xn.shape[1]
    inst_out = np.zeros((2, n_total), dtype=np.float32)

    # Half-Hann fade curve: fade_in goes 0->1, fade_out = 1 - fade_in
    t = np.linspace(0.0, np.pi, fade_len, endpoint=False, dtype=np.float32)
    fade_in = 0.5 * (1.0 - np.cos(t))
    fade_out = 1.0 - fade_in

    prev_tail = np.zeros((2, fade_len), dtype=np.float32)
    infer_times: List[float] = []

    # Causal rolling buffer: at emission time for output slice `[pos, pos + slide_hop)`,
    # the newest sample available in the buffer is `pos + slide_hop + lookahead - 1`.
    pos = 0
    while pos < n_total:
        end_sample = pos + slide_hop + lookahead
        start_sample = end_sample - chunk_size
        buf = np.zeros((2, chunk_size), dtype=np.float32)

        src_s = max(0, start_sample)
        src_e = min(n_total, end_sample)
        if src_e > src_s:
            dst_s = src_s - start_sample
            dst_e = dst_s + (src_e - src_s)
            buf[:, dst_s:dst_e] = audio_2xn[:, src_s:src_e]

        prim, ms = _run_mdx_single_chunk(sess, inp_name, window_t, device, buf, dim_t)
        infer_times.append(ms)

        # Region to emit: `slide_hop` samples ending at `chunk_size - lookahead`
        emit_end = chunk_size - lookahead
        emit_start = emit_end - slide_hop
        cur = prim[:, emit_start:emit_end].copy()

        # Crossfade first `fade_len` samples with `prev_tail`
        if pos > 0 and fade_len > 0:
            cur[:, :fade_len] = prev_tail * fade_out[None, :] + cur[:, :fade_len] * fade_in[None, :]

        # Save next `fade_len` samples from `emit_end .. emit_end + fade_len`?
        # Wait: causal tail is `prim[:, emit_end : emit_end + fade_len]` ONLY if lookahead >= fade_len!
        # Otherwise (when lookahead < fade_len), overlap `fade_len` INSIDE the hop by stepping backward!
        # Let's check: here `emit_end + fade_len <= chunk_size` iff `lookahead >= fade_len`.
        # If `lookahead < fade_len`, we instead pull `fade_len` from `emit_start .. emit_start + fade_len`
        # of the NEXT chunk (which requires keeping `prev_tail = prim[:, emit_end - fade_len : emit_end]`
        # and shifting emission back by `fade_len` -> equivalent to effective lookahead = max(lookahead, fade_len)).
        if lookahead >= fade_len:
            prev_tail = prim[:, emit_end : emit_end + fade_len].copy()
        else:
            prev_tail = cur[:, -fade_len:].copy()

        valid_len = min(slide_hop, n_total - pos)
        inst_out[:, pos : pos + valid_len] = cur[:, :valid_len]
        pos += slide_hop

    voc_out = audio_2xn - inst_out
    return voc_out, inst_out, infer_times


def benchmark_musdb(
    fp16_onnx: str,
    orig_onnx: str,
    musdb_test_dir: str,
    dim_t: int = 32,
    num_tracks: int = 5,
    clip_sec: float = 30.0,
) -> None:
    import fast_bss_eval

    test_root = Path(musdb_test_dir)
    if not test_root.is_dir():
        print(f"Skipping SDR benchmark: MUSDB18-HQ test dir not found at {test_root}")
        return

    tracks = sorted([p for p in test_root.iterdir() if p.is_dir() and (p / "mixture.wav").is_file()])[:num_tracks]
    if not tracks:
        print("Skipping SDR benchmark: no tracks found.")
        return

    print(f"\n=== SDR Benchmark on {len(tracks)} MUSDB18-HQ Test Tracks ({clip_sec:.0f}s active excerpts) ===")

    sess_fast = _create_ort_session(fp16_onnx)
    # Warmup 5 runs
    inp_name = sess_fast.get_inputs()[0].name
    dummy = np.zeros((1, 4, DIM_F, dim_t), dtype=np.float32)
    for _ in range(5):
        sess_fast.run(None, {inp_name: dummy})

    # Benchmark configurations: (label, slide_hop, lookahead)
    configs = [
        ("t32_hop4096_la1024 (2-Stem ~135ms)", 4096, 1024),
        ("t32_hop4096_la2048 (2-Stem ~158ms)", 4096, 2048),
        ("t32_hop5120_la1024 (2-Stem ~155ms)", 5120, 1024),
    ]

    # Also measure offline reference dim_t=256 if orig_onnx exists
    sess_orig = _create_ort_session(orig_onnx) if os.path.isfile(orig_onnx) else None

    results: Dict[str, List[float]] = {cfg[0]: [] for cfg in configs}
    if sess_orig is not None:
        results["ref_t256_offline"] = []
    times_by_cfg: Dict[str, List[float]] = {cfg[0]: [] for cfg in configs}

    for tr in tracks:
        mix, sr = sf.read(str(tr / "mixture.wav"), dtype="float32", always_2d=True)
        voc, _ = sf.read(str(tr / "vocals.wav"), dtype="float32", always_2d=True)
        mix = mix.T  # (2, N)
        voc = voc.T

        # Pick active 30s segment with strongest vocals
        seg_n = min(mix.shape[1], int(clip_sec * sr))
        best_s = 0
        best_e = -1.0
        for s in range(0, max(1, mix.shape[1] - seg_n), int(10 * sr)):
            e = float(np.mean(voc[:, s : s + seg_n] ** 2))
            if e > best_e:
                best_e = e
                best_s = s
        mix_seg = mix[:, best_s : best_s + seg_n]
        voc_seg = voc[:, best_s : best_s + seg_n]
        inst_seg = mix_seg - voc_seg

        ref = np.stack([voc_seg, inst_seg], axis=0)  # (2, 2, N)

        print(f"\nTrack: {tr.name}")
        if sess_orig is not None:
            v_ref, i_ref, _ = run_sliding_causal_mdx(
                sess_orig, mix_seg, dim_t=256, slide_hop=131072, lookahead=32768, fade_len=2048
            )
            sdr_ref = fast_bss_eval.sdr(ref, np.stack([v_ref, i_ref], axis=0))
            v_sdr = float(np.mean(sdr_ref[0]))
            results["ref_t256_offline"].append(v_sdr)
            print(f"  [ref_t256_offline]                  Vocal SDR = {v_sdr:6.2f} dB")

        for label, hop, la in configs:
            v_est, i_est, t_ms = run_sliding_causal_mdx(
                sess_fast, mix_seg, dim_t=dim_t, slide_hop=hop, lookahead=la, fade_len=704
            )
            sdr = fast_bss_eval.sdr(ref, np.stack([v_est, i_est], axis=0))
            v_sdr = float(np.mean(sdr[0]))
            i_sdr = float(np.mean(sdr[1]))
            results[label].append(v_sdr)
            times_by_cfg[label].extend(t_ms)
            print(
                f"  [{label:36s}] Vocal SDR = {v_sdr:6.2f} dB | Inst SDR = {i_sdr:6.2f} dB | "
                f"GPU P50 = {np.median(t_ms):.2f} ms"
            )

    print("\n=== SUMMARY (Mean Vocal SDR across 5 MUSDB18-HQ tracks) ===")
    for k, vals in results.items():
        if not vals:
            continue
        extra = ""
        if k in times_by_cfg and times_by_cfg[k]:
            arr = np.array(times_by_cfg[k])
            extra = f" | Python ORT-CUDA P50={np.median(arr):.2f}ms P95={np.percentile(arr, 95):.2f}ms"
        print(f"  {k:38s}: {np.mean(vals):6.2f} dB{extra}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=str, default=DEFAULT_UVR_MDX)
    ap.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR)
    ap.add_argument("--dim-t", type=int, default=32)
    ap.add_argument("--musdb-test", type=str, default=DEFAULT_MUSDB_TEST)
    ap.add_argument("--skip-benchmark", action="store_true")
    ap.add_argument("--num-tracks", type=int, default=5)
    args = ap.parse_args()

    fp32_p, fp16_p, int8_p = rewrite_and_export(args.src, args.out_dir, dim_t=args.dim_t)
    if not args.skip_benchmark:
        benchmark_musdb(fp16_p, args.src, args.musdb_test, dim_t=args.dim_t, num_tracks=args.num_tracks)


if __name__ == "__main__":
    main()

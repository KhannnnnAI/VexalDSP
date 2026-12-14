"""
Automated End-to-End Impulse Latency & Phase Null-Test Harness (Ultra-Low + Hybrid HQ)

Measures true sample-accurate End-to-End latency & GPU inference breakdown directly against the
compiled Rust `vexaldsp_ffi.dll` (`live_engine_create` & `live_hybrid_engine_create`):
  - `--hybrid-mode 0`: ULTRA-LOW Causal Band-SCNet (`n_fft=2048, hop=512`, < 60 ms)
  - `--hybrid-mode 1`: 2-STEM HQ FAST (`MDX-HQ3 dim_t=32 FP16`, ~135 ms)
  - `--hybrid-mode 2`: 4-STEM HYBRID HQ (`MDX-HQ3 dim_t=32 FP16` -> `Band-SCNet 2.60M FP16`, ~148 ms)
"""

from __future__ import annotations

import argparse
import ctypes
import os
import time

import numpy as np


class FfiStemMixerMeters(ctypes.Structure):
    _fields_ = [
        ("peak_l", ctypes.c_float * 8),
        ("peak_r", ctypes.c_float * 8),
        ("rms_db", ctypes.c_float * 8),
        ("master_peak_l", ctypes.c_float),
        ("master_peak_r", ctypes.c_float),
        ("active_mask", ctypes.c_uint32),
        ("num_stems", ctypes.c_uint32),
    ]


class FfiLiveEngineTelemetry(ctypes.Structure):
    _fields_ = [
        ("infer_ms_last", ctypes.c_float),
        ("infer_ms_avg", ctypes.c_float),
        ("e2e_latency_ms_est", ctypes.c_float),
        ("output_buffer_fill_ms", ctypes.c_float),
        ("drift_ppm", ctypes.c_float),
        ("throttle_level", ctypes.c_int32),
        ("ep_active", ctypes.c_int32),
        ("input_overruns", ctypes.c_uint64),
        ("output_underruns", ctypes.c_uint64),
        ("processed_hops", ctypes.c_uint64),
        ("meters", FfiStemMixerMeters),
        ("mdx_infer_ms", ctypes.c_float),
        ("scnet_infer_ms", ctypes.c_float),
        ("engine_mode", ctypes.c_int32),
    ]


EP_NAMES = {0: "IdentityPassthrough", 1: "DirectML", 2: "CUDA", 3: "CPU"}
MODE_NAMES = {
    0: "ULTRA-LOW CAUSAL 4-STEM",
    1: "2-STEM HQ FAST (MDX-HQ3 t32)",
    2: "4-STEM HYBRID HQ (MDX-HQ3 + Band-SCNet)",
}


def run_benchmark(
    dll_path: str,
    model_path: str,
    mdx_model_path: str,
    hybrid_mode: int,
    ep_pref: int,
    dml_dev: int,
    sr: int,
    hops: int,
) -> None:
    if not os.path.isfile(dll_path):
        raise FileNotFoundError(f"vexaldsp_ffi.dll not found at {dll_path}")

    vendor_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(dll_path))),
        "vendor",
        "onnxruntime",
        "win-x64",
    )
    if os.path.isdir(vendor_dir):
        os.add_dll_directory(vendor_dir)

    lib = ctypes.CDLL(dll_path)
    lib.live_engine_create.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.live_engine_create.restype = ctypes.c_void_p
    lib.live_hybrid_engine_create.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.live_hybrid_engine_create.restype = ctypes.c_void_p
    lib.live_engine_destroy.argtypes = [ctypes.c_void_p]
    lib.live_engine_push_input.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int32]
    lib.live_engine_push_input.restype = ctypes.c_int32
    lib.live_engine_pull_output.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int32]
    lib.live_engine_pull_output.restype = ctypes.c_int32
    lib.live_engine_get_telemetry.argtypes = [ctypes.c_void_p, ctypes.POINTER(FfiLiveEngineTelemetry)]
    lib.live_engine_get_telemetry.restype = ctypes.c_int32

    m_bytes = model_path.encode("utf-8") if model_path else b""
    mdx_bytes = mdx_model_path.encode("utf-8") if mdx_model_path else b""

    if hybrid_mode == 0:
        handle = lib.live_engine_create(m_bytes, ep_pref, dml_dev, sr, 2048, 512)
        hop = 512
    else:
        handle = lib.live_hybrid_engine_create(mdx_bytes, m_bytes, hybrid_mode, ep_pref, dml_dev, sr)
        hop = 4096 if hybrid_mode == 1 else 3072

    if not handle:
        raise RuntimeError(f"Engine creation failed (mode={hybrid_mode}, ep={ep_pref}, dml_dev={dml_dev})")

    try:
        total_hops = hops if hybrid_mode == 0 else min(hops, 30)
        total_frames = total_hops * hop
        impulse_pos = (12 if hybrid_mode == 0 else 12) * hop
        if impulse_pos >= total_frames - hop * 4:
            impulse_pos = 4 * hop

        inp = np.zeros((total_frames, 2), dtype=np.float32)
        inp[impulse_pos, :] = 0.9

        out = np.zeros((total_frames, 2), dtype=np.float32)
        infer_samples = []
        mdx_samples = []
        scnet_samples = []
        telem = FfiLiveEngineTelemetry()

        for h in range(total_hops):
            s0 = h * hop
            chunk_in = np.ascontiguousarray(inp[s0 : s0 + hop])
            lib.live_engine_push_input(handle, chunk_in.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hop)

            t_wait = time.perf_counter()
            while True:
                lib.live_engine_get_telemetry(handle, ctypes.byref(telem))
                if telem.processed_hops >= h + 1 or (time.perf_counter() - t_wait) > 2.0:
                    break
                time.sleep(0.0005)

            if h >= 3:
                infer_samples.append(telem.infer_ms_last)
                mdx_samples.append(telem.mdx_infer_ms)
                scnet_samples.append(telem.scnet_infer_ms)

            chunk_out = np.zeros((hop, 2), dtype=np.float32)
            lib.live_engine_pull_output(handle, chunk_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hop)
            out[s0 : s0 + hop] = chunk_out

        peak_idx = int(np.argmax(np.abs(out[:, 0])))
        delay_frames = peak_idx - impulse_pos
        algo_ms = delay_frames * 1000.0 / sr

        p50 = float(np.percentile(infer_samples, 50)) if infer_samples else 0.0
        p95 = float(np.percentile(infer_samples, 95)) if infer_samples else 0.0
        mdx_p50 = float(np.percentile(mdx_samples, 50)) if mdx_samples else 0.0
        sc_p50 = float(np.percentile(scnet_samples, 50)) if scnet_samples else 0.0
        hop_ms = hop * 1000.0 / sr

        # Est E2E = hop_ms + lookahead/STFT delay + GPU P95 + 15ms WASAPI I/O
        e2e_est = telem.e2e_latency_ms_est

        print(f"=== RUST NATIVE BENCHMARK [{MODE_NAMES.get(hybrid_mode, hybrid_mode)}] ===")
        print(f"  Active EP         : {EP_NAMES.get(telem.ep_active, telem.ep_active)} (dml_dev={dml_dev})")
        print(f"  Processed Hops    : {telem.processed_hops} / {total_hops} (hop={hop} = {hop_ms:.1f} ms) | Overruns={telem.input_overruns}")
        print(f"  Total GPU T_inf   : P50={p50:.2f} ms | P95={p95:.2f} ms  (Duty={100.0 * p50 / hop_ms:.1f}% of hop)")
        if hybrid_mode > 0:
            print(f"    Breakdown       : MDX-HQ3 P50={mdx_p50:.2f} ms | Band-SCNet P50={sc_p50:.2f} ms")
        print(f"  Impulse Delay     : {delay_frames} samples ({algo_ms:.2f} ms measured) | Engine E2E Est={e2e_est:.2f} ms")
        print(f"  Peak Impulse Amp  : in=0.9000 -> out={out[peak_idx, 0]:.4f}")
    finally:
        lib.live_engine_destroy(handle)


if __name__ == "__main__":
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dll",
        type=str,
        default=os.path.join(repo_root, "native_core", "target", "release", "vexaldsp_ffi.dll"),
    )
    ap.add_argument(
        "--model",
        type=str,
        default=os.path.join(repo_root, "assets", "models", "live_stems", "band_scnet_causal_fp16.onnx"),
    )
    ap.add_argument(
        "--mdx-model",
        type=str,
        default=os.path.join(repo_root, "assets", "models", "live_stems", "mdx_hq3_t32_fp16.onnx"),
    )
    ap.add_argument("--hybrid-mode", type=int, default=0, help="0=Ultra-Low SCNet, 1=2-Stem HQ Fast, 2=4-Stem Hybrid HQ")
    ap.add_argument("--ep", type=int, default=1, help="0=Auto, 1=DirectML, 2=CUDA, 3=CPU")
    ap.add_argument("--dml-dev", type=int, default=0, help="DirectML adapter index (0=RTX 4060, 1=Intel UHD)")
    ap.add_argument("--sr", type=int, default=44100)
    ap.add_argument("--hops", type=int, default=80)
    args = ap.parse_args()
    run_benchmark(
        args.dll,
        args.model,
        args.mdx_model,
        args.hybrid_mode,
        args.ep,
        args.dml_dev,
        args.sr,
        args.hops,
    )

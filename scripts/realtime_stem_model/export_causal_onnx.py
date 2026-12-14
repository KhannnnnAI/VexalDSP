"""
Export Causal Stateful Band-SCNet to ONNX (FP32, FP16 for DirectML/CUDA, INT8 for CPU)
and verify numerical parity over multi-frame streaming sequences.

Usage:
  python export_causal_onnx.py [--checkpoint C:\Datasets\checkpoints_causal\best.pt] [--out-dir assets/models/live_stems]
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
import onnx
import onnxruntime as ort
import onnxsim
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

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from band_scnet_causal import BandSCNetCausal, BandSCNetCausalOnnxWrapper, F_BINS_DEFAULT


def export_all(
    out_dir: str,
    checkpoint: str | None = None,
    hidden: int = 64,
    num_blocks: int = 4,
    gru_hidden: int = 128,
    verify_frames: int = 64,
) -> None:
    os.makedirs(out_dir, exist_ok=True)

    sd = None
    if checkpoint and os.path.isfile(checkpoint):
        ckpt = torch.load(checkpoint, map_location="cpu")
        if isinstance(ckpt, dict) and "config" in ckpt:
            cfg = ckpt["config"]
            hidden = int(cfg.get("hidden", hidden))
            num_blocks = int(cfg.get("num_blocks", num_blocks))
            gru_hidden = int(cfg.get("gru_hidden", gru_hidden))
            print(f"Auto-detected architecture from checkpoint: hidden={hidden}, num_blocks={num_blocks}, gru_hidden={gru_hidden}")
        sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt

    model = BandSCNetCausal(hidden=hidden, num_blocks=num_blocks, gru_hidden=gru_hidden).eval()
    if sd is not None:
        model.load_state_dict(sd, strict=True)
        print(f"Loaded checkpoint: {checkpoint}")
    else:
        print("No checkpoint provided -> exporting architecture with initialized weights (for latency/pipeline verification).")

    print(f"Model parameters: {model.count_parameters() / 1e6:.2f}M")

    wrapper = BandSCNetCausalOnnxWrapper(model).eval()
    dummy_spec = torch.randn(1, 4, F_BINS_DEFAULT, 1, dtype=torch.float32)
    init_states = model.init_streaming_states(batch=1)

    in_names = ["input_spec"] + [f"state_in_{i}" for i in range(len(init_states))]
    out_names = ["output_masks"] + [f"state_out_{i}" for i in range(len(init_states))]

    fp32_path = os.path.join(out_dir, "band_scnet_causal_fp32.onnx")
    fp16_path = os.path.join(out_dir, "band_scnet_causal_fp16.onnx")
    int8_path = os.path.join(out_dir, "band_scnet_causal_int8.onnx")

    print(f"Exporting FP32 ONNX (opset 17) -> {fp32_path}")
    torch.onnx.export(
        wrapper,
        (dummy_spec, *init_states),
        fp32_path,
        opset_version=17,
        do_constant_folding=True,
        input_names=in_names,
        output_names=out_names,
    )

    m_onnx = onnx.load(fp32_path)
    onnx.checker.check_model(m_onnx)
    m_simp, ok = onnxsim.simplify(m_onnx)
    if ok:
        onnx.save(m_simp, fp32_path)
        print("Simplified FP32 ONNX graph cleanly.")
    else:
        m_simp = m_onnx
        print("Warning: onnxsim returned ok=False, keeping unsimplified graph.")

    # Convert to FP16 keeping I/O tensors in FP32 so Rust host boundary remains zero-conversion f32!
    print(f"Converting to FP16 (DirectML/CUDA) -> {fp16_path}")
    m_fp16 = float16.convert_float_to_float16(
        m_simp,
        keep_io_types=True,
        min_positive_val=1e-6,
        max_finite_val=65500.0,
    )
    onnx.save(m_fp16, fp16_path)

    # Dynamic INT8 quantization for mid-range CPU (< 35% load)
    print(f"Quantizing to INT8 (CPU) -> {int8_path}")
    quantize_dynamic(
        model_input=fp32_path,
        model_output=int8_path,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )

    for p in (fp32_path, fp16_path, int8_path):
        print(f"  {os.path.basename(p)}: {os.path.getsize(p) / (1024 * 1024):.2f} MB")

    # Multi-frame batch-vs-streaming causality parity verification in PyTorch
    print(f"Verifying PyTorch batch vs streaming causality parity over {verify_frames} frames...")
    torch.manual_seed(123)
    seq = torch.randn(1, 4, F_BINS_DEFAULT, verify_frames, dtype=torch.float32)

    with torch.no_grad():
        pt_batch = model(seq).numpy()
        pt_states = model.init_streaming_states(batch=1)
        pt_outputs = []
        for t in range(verify_frames):
            out = model.forward_step(seq[:, :, :, t : t + 1], *pt_states)
            pt_outputs.append(out[0].numpy())
            pt_states = list(out[1:])
    pt_all = np.concatenate(pt_outputs, axis=-1)
    causal_diff = float(np.max(np.abs(pt_batch - pt_all)))
    print(f"  [PyTorch Batch vs Streaming] max_abs_diff={causal_diff:.3e}")
    assert causal_diff < 1e-4, f"Causality leak detected: {causal_diff}"
    print("ONNX EXPORT COMPLETE! (Run measure_impulse_latency.py to verify DirectML/CPU on ONNX Runtime 1.24.4)")


if __name__ == "__main__":
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, default=None)
    ap.add_argument(
        "--out-dir",
        type=str,
        default=os.path.join(repo_root, "assets", "models", "live_stems"),
    )
    ap.add_argument("--hidden", type=int, default=80)
    ap.add_argument("--num-blocks", type=int, default=6)
    ap.add_argument("--gru-hidden", type=int, default=192)
    ap.add_argument("--verify-frames", type=int, default=64)
    args = ap.parse_args()

    export_all(
        out_dir=args.out_dir,
        checkpoint=args.checkpoint,
        hidden=args.hidden,
        num_blocks=args.num_blocks,
        gru_hidden=args.gru_hidden,
        verify_frames=args.verify_frames,
    )

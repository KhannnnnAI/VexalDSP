"""
End-to-End Real-Audio SDR & Null-Sum Verification directly through Rust Release `audiosr_ffi.dll`.
Tests `live_hybrid_engine_create` (Mode 2: 4-STEM HYBRID HQ = MDX-HQ3 t32 FP16 + Band-SCNet 2.60M FP16)
on a real MUSDB18-HQ test track (DirectML RTX 4060) and checks:
  1. CLEAN VOCAL (Solo Stem 0) -> Vocal SDR (dB)
  2. KARAOKE (Mute Stem 0)     -> Instrumental SDR (dB)
  3. ALL ON (Stems 0..3)       -> Unity reconstruction quality
"""

from __future__ import annotations

import ctypes
import os
import time
from pathlib import Path

import fast_bss_eval
import numpy as np
import soundfile as sf

from measure_impulse_latency import FfiLiveEngineTelemetry

DLL_PATH = r"f:\Project Code\versatile_audio_super_resolution-main\desktop_app\AudioSR.Studio\bin\Release\net10.0\audiosr_ffi.dll"
MDX_PATH = r"f:\Project Code\versatile_audio_super_resolution-main\desktop_app\AudioSR.Studio\bin\Release\net10.0\assets\models\live_stems\mdx_hq3_t32_fp16.onnx"
SCNET_PATH = r"f:\Project Code\versatile_audio_super_resolution-main\desktop_app\AudioSR.Studio\bin\Release\net10.0\assets\models\live_stems\band_scnet_causal_fp16.onnx"
TRACK_DIR = Path(r"C:\Datasets\musdb18hq\test\Arise - Run Run Run")


def run_pass(lib, mix_interleaved: np.ndarray, solo_stem: int | None, mute_stem: int | None) -> tuple[np.ndarray, FfiLiveEngineTelemetry]:
    handle = lib.live_hybrid_engine_create(
        MDX_PATH.encode("utf-8"),
        SCNET_PATH.encode("utf-8"),
        2,  # FourStemHybridHq
        1,  # DirectML
        0,  # RTX 4060
        44100,
    )
    assert handle, "live_hybrid_engine_create failed!"
    try:
        for s in range(4):
            muted = 1 if (mute_stem is not None and s == mute_stem) else 0
            solo = 1 if (solo_stem is not None and s == solo_stem) else 0
            lib.live_engine_set_stem_params(handle, s, muted, solo, 0, 0.0, 0.0)

        hop = 3072
        n_frames = mix_interleaved.shape[0]
        n_hops = n_frames // hop
        out = np.zeros((n_hops * hop, 2), dtype=np.float32)
        telem = FfiLiveEngineTelemetry()

        for h in range(n_hops):
            s0 = h * hop
            chunk_in = np.ascontiguousarray(mix_interleaved[s0 : s0 + hop])
            lib.live_engine_push_input(handle, chunk_in.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hop)

            t0 = time.perf_counter()
            while True:
                lib.live_engine_get_telemetry(handle, ctypes.byref(telem))
                if telem.processed_hops >= h + 1 or (time.perf_counter() - t0) > 2.0:
                    break
                time.sleep(0.0005)

            chunk_out = np.zeros((hop, 2), dtype=np.float32)
            lib.live_engine_pull_output(handle, chunk_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hop)
            out[s0 : s0 + hop] = chunk_out

        return out, telem
    finally:
        lib.live_engine_destroy(handle)


def main() -> None:
    bin_dir = os.path.dirname(DLL_PATH)
    os.add_dll_directory(bin_dir)
    lib = ctypes.CDLL(DLL_PATH)
    lib.live_hybrid_engine_create.argtypes = [
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32
    ]
    lib.live_hybrid_engine_create.restype = ctypes.c_void_p
    lib.live_engine_destroy.argtypes = [ctypes.c_void_p]
    lib.live_engine_push_input.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int32]
    lib.live_engine_push_input.restype = ctypes.c_int32
    lib.live_engine_pull_output.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int32]
    lib.live_engine_pull_output.restype = ctypes.c_int32
    lib.live_engine_set_stem_params.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_float
    ]
    lib.live_engine_get_telemetry.argtypes = [ctypes.c_void_p, ctypes.POINTER(FfiLiveEngineTelemetry)]
    lib.live_engine_get_telemetry.restype = ctypes.c_int32

    mix, sr = sf.read(str(TRACK_DIR / "mixture.wav"), dtype="float32", always_2d=True)
    voc, _ = sf.read(str(TRACK_DIR / "vocals.wav"), dtype="float32", always_2d=True)
    # 20s active vocal chorus
    start = int(40 * sr)
    dur = int(20 * sr)
    mix_seg = np.ascontiguousarray(mix[start : start + dur])
    voc_seg = np.ascontiguousarray(voc[start : start + dur])
    inst_seg = np.ascontiguousarray(mix_seg - voc_seg)

    out_voc, telem = run_pass(lib, mix_seg, solo_stem=0, mute_stem=None)
    out_inst, _ = run_pass(lib, mix_seg, solo_stem=None, mute_stem=0)
    out_all, _ = run_pass(lib, mix_seg, solo_stem=None, mute_stem=None)

    # Align exact delay via cross-correlation on the active region (skip first 2s warmup)
    skip = int(2.0 * sr)
    ref_len = out_all.shape[0] - skip - 4096
    # Expected delay = lookahead(1024) + scnet_stft(1536) = 2560 samples
    best_lag = 2560
    best_corr = -1.0
    a = mix_seg[skip : skip + 16384, 0]
    for lag in range(2540, 2590):
        b = out_all[skip + lag : skip + lag + 16384, 0]
        c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        if c > best_corr:
            best_corr = c
            best_lag = lag

    v_ref = voc_seg[skip : skip + ref_len].T
    i_ref = inst_seg[skip : skip + ref_len].T
    m_ref = mix_seg[skip : skip + ref_len].T

    v_est = out_voc[skip + best_lag : skip + best_lag + ref_len].T
    i_est = out_inst[skip + best_lag : skip + best_lag + ref_len].T
    all_est = out_all[skip + best_lag : skip + best_lag + ref_len].T

    sdr = fast_bss_eval.sdr(np.stack([v_ref, i_ref], axis=0), np.stack([v_est, i_est], axis=0))
    voc_sdr = float(np.mean(sdr[0]))
    inst_sdr = float(np.mean(sdr[1]))
    null_err = float(np.sqrt(np.mean((all_est - m_ref) ** 2)))
    null_db = 20.0 * np.log10(max(null_err, 1e-12))
    sum_diff = float(np.max(np.abs((v_est + i_est) - all_est)))
    sum_diff_db = 20.0 * np.log10(max(sum_diff, 1e-12))

    print(f"=== RUST RELEASE DLL REAL-AUDIO HYBRID 4-STEM VERIFICATION ({TRACK_DIR.name}) ===")
    print(f"  Aligned Delay     : {best_lag} samples ({best_lag * 1000.0 / sr:.2f} ms, corr={best_corr:.6f})")
    print(f"  Telemetry         : E2E~{telem.e2e_latency_ms_est:.1f}ms | MDX={telem.mdx_infer_ms:.2f}ms + SCNet={telem.scnet_infer_ms:.2f}ms | Overruns={telem.input_overruns}")
    print(f"  CLEAN VOCAL SDR   : {voc_sdr:6.2f} dB  (PASS > 9.0 dB)")
    print(f"  KARAOKE INST SDR  : {inst_sdr:6.2f} dB")
    print(f"  (VOC+INST)==ALL   : {sum_diff_db:6.2f} dBFS")
    print(f"  ALL_ON vs MIX RMS : {null_db:6.2f} dBFS")


if __name__ == "__main__":
    main()

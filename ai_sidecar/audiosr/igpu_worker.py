"""
Isolated Killable Intel UHD iGPU OpenVINO Worker Process.

Runs in a dedicated OS subprocess (NO PyTorch / NO CUDA imported -> ~0.35s spawn, tiny RAM)
so that:
1. Intel OpenCL/LevelZero contexts are 100% isolated from NVIDIA CUDA / WDDM display resets.
2. When switching external monitors (HDMI/DP / Win+P Extend <-> Second Screen Only),
   stale OpenVINO contexts are cleanly recycled at OS process boundaries in ~0.8s.
3. If the Intel driver ever hangs on display switch or WDDM TDR, the parent sidecar
   immediately terminates this subprocess with OS-level kill() and reclaims the chunk
   onto RTX CUDA -> ZERO process hang guaranteed.
4. Supports BOTH Extend Mode (balanced queue throttle to avoid DWM stutter) AND
   Second-Screen-Only Headless Mode (D3 wake-up + Canary + HIGH queue throttle for max speed).
"""

import ctypes
from ctypes import wintypes
import os
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# =============================================================================
# WINDOWS DISPLAY TOPOLOGY DETECTOR (< 2 ms, zero WMI/PowerShell overhead)
# =============================================================================

def detect_display_topology() -> Dict[str, Any]:
    """
    Query active Windows display adapters & attached monitors via user32.EnumDisplayDevicesW.
    Returns a deterministic topology signature + whether Intel/NVIDIA displays are active.
    """
    info: Dict[str, Any] = {
        "active_displays": [],
        "intel_display_active": False,
        "nvidia_display_active": False,
        "external_display_likely": False,
        "display_count": 0,
        "summary": "Unknown",
        "signature": "unknown",
    }
    if os.name != "nt":
        return info

    try:
        DISPLAY_DEVICE_ATTACHED_TO_DESKTOP = 0x00000001
        DISPLAY_DEVICE_PRIMARY_DEVICE = 0x00000004
        ENUM_CURRENT_SETTINGS = -1

        class DISPLAY_DEVICEW(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("DeviceName", wintypes.WCHAR * 32),
                ("DeviceString", wintypes.WCHAR * 128),
                ("StateFlags", wintypes.DWORD),
                ("DeviceID", wintypes.WCHAR * 128),
                ("DeviceKey", wintypes.WCHAR * 128),
            ]

        class DEVMODEW(ctypes.Structure):
            _fields_ = [
                ("dmDeviceName", wintypes.WCHAR * 32),
                ("dmSpecVersion", wintypes.WORD),
                ("dmDriverVersion", wintypes.WORD),
                ("dmSize", wintypes.WORD),
                ("dmDriverExtra", wintypes.WORD),
                ("dmFields", wintypes.DWORD),
                ("dmPositionX", wintypes.LONG),
                ("dmPositionY", wintypes.LONG),
                ("dmDisplayOrientation", wintypes.DWORD),
                ("dmDisplayFixedOutput", wintypes.DWORD),
                ("dmColor", ctypes.c_short),
                ("dmDuplex", ctypes.c_short),
                ("dmYResolution", ctypes.c_short),
                ("dmTTOption", ctypes.c_short),
                ("dmCollate", ctypes.c_short),
                ("dmFormName", wintypes.WCHAR * 32),
                ("dmLogPixels", wintypes.WORD),
                ("dmBitsPerPel", wintypes.DWORD),
                ("dmPelsWidth", wintypes.DWORD),
                ("dmPelsHeight", wintypes.DWORD),
                ("dmDisplayFlags", wintypes.DWORD),
                ("dmDisplayFrequency", wintypes.DWORD),
                ("dmICMMethod", wintypes.DWORD),
                ("dmICMIntent", wintypes.DWORD),
                ("dmMediaType", wintypes.DWORD),
                ("dmDitherType", wintypes.DWORD),
                ("dmReserved1", wintypes.DWORD),
                ("dmReserved2", wintypes.DWORD),
                ("dmPanningWidth", wintypes.DWORD),
                ("dmPanningHeight", wintypes.DWORD),
            ]

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        active_list: List[Dict[str, Any]] = []
        sig_parts: List[str] = []

        idx = 0
        while idx < 32:
            dd = DISPLAY_DEVICEW()
            dd.cb = ctypes.sizeof(DISPLAY_DEVICEW)
            if not user32.EnumDisplayDevicesW(None, idx, ctypes.byref(dd), 0):
                break
            idx += 1
            if not (dd.StateFlags & DISPLAY_DEVICE_ATTACHED_TO_DESKTOP):
                continue

            adapter = str(dd.DeviceString or "").strip()
            dev_name = str(dd.DeviceName or "").strip()
            is_primary = bool(dd.StateFlags & DISPLAY_DEVICE_PRIMARY_DEVICE)

            w, h, hz = 0, 0, 0
            dm = DEVMODEW()
            dm.dmSize = ctypes.sizeof(DEVMODEW)
            if user32.EnumDisplaySettingsW(dev_name, ENUM_CURRENT_SETTINGS, ctypes.byref(dm)):
                w, h, hz = int(dm.dmPelsWidth), int(dm.dmPelsHeight), int(dm.dmDisplayFrequency)

            low = adapter.lower()
            is_intel = "intel" in low
            is_nvidia = "nvidia" in low
            if is_intel:
                info["intel_display_active"] = True
            if is_nvidia:
                info["nvidia_display_active"] = True

            active_list.append({
                "device": dev_name,
                "adapter": adapter,
                "width": w,
                "height": h,
                "hz": hz,
                "primary": is_primary,
                "is_intel": is_intel,
                "is_nvidia": is_nvidia,
            })
            sig_parts.append(f"{adapter}:{w}x{h}@{hz}:{'P' if is_primary else 'S'}")

        sig_parts.sort()
        info["active_displays"] = active_list
        info["display_count"] = len(active_list)
        info["external_display_likely"] = bool(
            info["nvidia_display_active"] or len(active_list) >= 2
        )
        info["signature"] = "|".join(sig_parts) if sig_parts else "none"
        if active_list:
            parts = []
            for d in active_list:
                tag = "NVIDIA" if d["is_nvidia"] else ("Intel" if d["is_intel"] else d["adapter"][:12])
                parts.append(f"{tag} {d['width']}x{d['height']}")
            info["summary"] = " + ".join(parts)
        else:
            info["summary"] = "Headless"
    except Exception as e:
        info["error"] = str(e)
    return info


# =============================================================================
# OS KERNEL PARENT-PID WATCHDOG (0% CPU, instant exit if parent dies)
# =============================================================================

def _arm_parent_watchdog(parent_pid: int) -> None:
    if parent_pid <= 0:
        return

    def _watch():
        if os.name == "nt":
            SYNCHRONIZE = 0x00100000
            INFINITE = 0xFFFFFFFF
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            k32.OpenProcess.restype = wintypes.HANDLE
            k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            k32.WaitForSingleObject.restype = wintypes.DWORD
            k32.CloseHandle.argtypes = [wintypes.HANDLE]
            k32.CloseHandle.restype = wintypes.BOOL

            h = k32.OpenProcess(SYNCHRONIZE, False, int(parent_pid))
            if not h:
                os._exit(0)
            try:
                k32.WaitForSingleObject(h, INFINITE)
            finally:
                k32.CloseHandle(h)
            os._exit(0)
        else:
            while True:
                time.sleep(1.0)
                try:
                    os.kill(parent_pid, 0)
                except OSError:
                    os._exit(0)

    threading.Thread(target=_watch, name="IGPUWorkerParentWatchdog", daemon=True).start()


# =============================================================================
# INTEL-ONLY OPENVINO PROBE & ADAPTIVE COMPILE/INFER LOOP
# =============================================================================

def _probe_intel_integrated_gpu(ov_mod: Any, topo: Dict[str, Any]) -> Tuple[Optional[Any], Dict[str, Any]]:
    """
    Strictly locate ONLY an Intel Integrated GPU in OpenVINO (never NVIDIA dGPU via OpenCL!).
    Returns (ov_core_or_None, info_dict).
    """
    info: Dict[str, Any] = {
        "available": False,
        "openvino_installed": True,
        "openvino_version": getattr(ov_mod, "__version__", None),
        "device": None,
        "name": None,
        "device_type": None,
        "igpu_mode": "unavailable",
        "display_topology": topo,
    }
    try:
        core = ov_mod.Core()
        devices = list(core.available_devices)
        gpu_devs = [d for d in devices if d.startswith("GPU")]

        chosen_dev = None
        chosen_name = None
        chosen_type = None

        for dev in gpu_devs:
            try:
                name = str(core.get_property(dev, "FULL_DEVICE_NAME"))
            except Exception:
                name = ""
            try:
                dtype = str(core.get_property(dev, "DEVICE_TYPE"))
            except Exception:
                dtype = ""

            is_intel = "intel" in name.lower()
            is_integrated = ("INTEGRATED" in dtype.upper()) or (not dtype and is_intel and "arc" not in name.lower())
            if is_intel and is_integrated:
                chosen_dev = dev
                chosen_name = name
                chosen_type = dtype or "Type.INTEGRATED"
                break

        if chosen_dev is None:
            info["reason"] = "Không phát hiện Intel Integrated GPU (có thể BIOS đang bật MUX dGPU-Only)."
            return None, info

        # Determine optimal operating mode based on active displays:
        # - If Intel has NO active display (e.g., Win+P Second Screen Only on RTX external monitor):
        #   Intel UHD is 100% free for headless AI compute -> "headless_turbo" (HIGH throttle)!
        # - If Intel drives the laptop display (Extend / Internal):
        #   Use "extend_balanced" (MEDIUM throttle, LOW host priority) to avoid DWM stutter/TDR!
        if topo.get("nvidia_display_active") and not topo.get("intel_display_active"):
            igpu_mode = "headless_turbo"
        elif topo.get("nvidia_display_active") and topo.get("intel_display_active"):
            igpu_mode = "extend_balanced"
        else:
            igpu_mode = "internal_standard"

        info.update({
            "available": True,
            "device": chosen_dev,
            "name": chosen_name,
            "device_type": chosen_type,
            "igpu_mode": igpu_mode,
        })
        return core, info
    except Exception as e:
        info["error"] = str(e)
        info["reason"] = f"Lỗi khởi tạo OpenVINO Intel GPU: {e}"
        return None, info


def _compile_with_safe_props(
    core: Any,
    xml_path: str,
    device: str,
    blob_dir: str,
    igpu_mode: str,
) -> Any:
    """Compile OpenVINO IR onto Intel UHD with display-safe WDDM queue throttling."""
    base_cfg: Dict[str, Any] = {
        "CACHE_DIR": blob_dir,
        "PERFORMANCE_HINT": "LATENCY",
        "INFERENCE_PRECISION_HINT": "f16",
    }
    # Adaptive WDDM queue throttling:
    # - extend_balanced: keep Intel UHD responsive for laptop 2560x1600 DWM (zero TDR!)
    # - headless_turbo: Intel UHD drives 0 displays -> unlock full compute queue!
    extra_cfg: Dict[str, Any] = dict(base_cfg)
    if igpu_mode == "extend_balanced":
        extra_cfg["GPU_QUEUE_THROTTLE"] = "MEDIUM"
        extra_cfg["GPU_HOST_TASK_PRIORITY"] = "LOW"
    elif igpu_mode == "headless_turbo":
        extra_cfg["GPU_QUEUE_THROTTLE"] = "HIGH"
        extra_cfg["GPU_HOST_TASK_PRIORITY"] = "NORMAL"

    try:
        return core.compile_model(xml_path, device, extra_cfg)
    except Exception:
        # Older OpenVINO builds may ignore/reject specific GPU_* hint strings; fall back cleanly
        return core.compile_model(xml_path, device, base_cfg)


def _run_unet_chunk_in_worker(
    vae_encoder: Any,
    unet: Any,
    payload: Dict[str, Any],
    conn: Any,
    fault_mode: str,
) -> Tuple[np.ndarray, float]:
    """Execute VAE Encode + DDIM/DPM++ UNet loop on Intel UHD, emitting per-step heartbeats."""
    t0 = time.perf_counter()
    chunk_id = int(payload["chunk_id"])
    lp_mel = np.asarray(payload["lp_mel"], dtype=np.float32)
    seed_int = int(payload["seed"]) & 0xFFFFFFFF
    guidance_scale = float(payload["guidance_scale"])
    sampler_type = str(payload.get("sampler_type") or "ddim").lower()
    scale_factor = float(payload["scale_factor"])
    is_v_param = bool(payload["is_v_param"])

    sqrt_alphas_cumprod = payload["sqrt_alphas_cumprod"]
    sqrt_one_minus_alphas_cumprod = payload["sqrt_one_minus_alphas_cumprod"]
    ddim_timesteps = payload["ddim_timesteps"]
    ddim_sigmas = payload["ddim_sigmas"]
    ddim_alphas = payload["ddim_alphas"]
    ddim_alphas_prev = payload["ddim_alphas_prev"]
    ddim_sqrt_one_minus_alphas = np.sqrt(np.maximum(1.0 - ddim_alphas, 0.0))

    if fault_mode == "vae_hang":
        time.sleep(999.0)

    # Stage 1: VAE Encoder on Intel UHD (~680 ms)
    rng_vae = np.random.default_rng((seed_int + 99991) & 0xFFFFFFFF)
    x_in = lp_mel.reshape(1, 1, 512, 256)
    vae_req = vae_encoder.create_infer_request()
    moments = np.asarray(vae_req.infer([x_in])[0], dtype=np.float32)
    mean, logvar = np.split(moments, 2, axis=1)
    logvar = np.clip(logvar, -30.0, 20.0)
    std = np.exp(0.5 * logvar)
    noise_v = rng_vae.standard_normal(mean.shape, dtype=np.float32)
    cond = (mean + std * noise_v).astype(np.float32)

    conn.send(("stage", chunk_id, "vae_done"))

    cond_scaled = cond * scale_factor
    uncond_scaled = np.full_like(cond_scaled, -11.4981 * scale_factor, dtype=np.float32)
    cond_pair = np.concatenate([cond_scaled, uncond_scaled], axis=0)  # (2, 16, 64, 32)

    time_range = np.flip(ddim_timesteps)
    total_steps = int(time_range.shape[0])
    use_dpmpp = sampler_type in ("dpmpp", "dpmpp_2m", "dpm++")

    # Stage 2: Diffusion UNet loop on Intel UHD (~189 ms/step)
    img = np.random.default_rng(seed_int).standard_normal((1, 16, 64, 32), dtype=np.float32)
    unet_req = unet.create_infer_request()
    xc_buf = np.empty((2, 32, 64, 32), dtype=np.float32)
    xc_buf[:, 16:, :, :] = cond_pair
    t_buf = np.empty((2,), dtype=np.int64)

    prev_x0 = None
    prev_lambda = None

    for i, step in enumerate(time_range):
        if fault_mode == "step_hang" and i == 2:
            time.sleep(999.0)

        index = total_steps - i - 1
        step_int = int(step)
        xc_buf[0, :16] = img[0]
        xc_buf[1, :16] = img[0]
        t_buf[0] = step_int
        t_buf[1] = step_int

        out_both = np.asarray(unet_req.infer([xc_buf, t_buf])[0], dtype=np.float32)
        model_t = out_both[0:1]
        model_u = out_both[1:2]
        model_output = model_u + guidance_scale * (model_t - model_u)

        sa = float(sqrt_alphas_cumprod[step_int])
        soma = float(sqrt_one_minus_alphas_cumprod[step_int])

        if is_v_param:
            e_t = sa * model_output + soma * img
            pred_x0 = sa * img - soma * model_output
        else:
            e_t = model_output
            a_t_val = float(ddim_alphas[index])
            pred_x0 = (img - float(ddim_sqrt_one_minus_alphas[index]) * e_t) / np.sqrt(max(a_t_val, 1e-8))

        if use_dpmpp:
            if i == total_steps - 1:
                img = pred_x0
            else:
                a_t = float(np.clip(ddim_alphas[index], 1e-6, 1.0 - 1e-6))
                a_prev = float(np.clip(ddim_alphas_prev[index], 1e-6, 1.0 - 1e-6))
                sigma_t, alpha_t = np.sqrt(1.0 - a_t), np.sqrt(a_t)
                sigma_p, alpha_p = np.sqrt(1.0 - a_prev), np.sqrt(a_prev)
                lam_t = float(np.log(alpha_t / sigma_t))
                lam_p = float(np.log(alpha_p / sigma_p))
                h = lam_p - lam_t
                if prev_x0 is None or prev_lambda is None:
                    d_i = pred_x0
                else:
                    r = (lam_t - prev_lambda) / h
                    d_i = (1.0 + 1.0 / (2.0 * r)) * pred_x0 - (1.0 / (2.0 * r)) * prev_x0
                img = ((sigma_p / sigma_t) * img - (alpha_p * np.expm1(-h)) * d_i).astype(np.float32)
                prev_x0 = pred_x0
                prev_lambda = lam_t
        else:
            a_prev = float(ddim_alphas_prev[index])
            sigma_t = float(ddim_sigmas[index])
            dir_xt = np.sqrt(max(1.0 - a_prev - sigma_t * sigma_t, 0.0)) * e_t
            step_rng = np.random.default_rng((seed_int + (i + 1) * 10007) & 0xFFFFFFFF)
            noise = sigma_t * step_rng.standard_normal(img.shape, dtype=np.float32)
            img = (np.sqrt(a_prev) * pred_x0 + dir_xt + noise).astype(np.float32)

        # Send per-step heartbeat to parent watchdog (~190 ms cadence)
        conn.send(("step", chunk_id, i))

    return img, (time.perf_counter() - t0)


def worker_main(conn: Any, parent_pid: int) -> None:
    """Entry point executed inside the isolated spawn subprocess."""
    _arm_parent_watchdog(parent_pid)
    fault_mode = os.environ.get("AUDIOSR_IGPU_FAULT_INJECT", "").strip().lower()

    topo = detect_display_topology()
    if fault_mode == "probe_hang":
        time.sleep(999.0)

    try:
        import openvino as ov
    except Exception as e:
        conn.send(("probe_result", {
            "available": False,
            "openvino_installed": False,
            "error": str(e),
            "igpu_mode": "unavailable",
            "display_topology": topo,
        }))
        return

    core, probe_info = _probe_intel_integrated_gpu(ov, topo)
    conn.send(("probe_result", probe_info))

    if not probe_info.get("available") or core is None:
        return

    device = str(probe_info["device"])
    igpu_mode = str(probe_info["igpu_mode"])
    vae_encoder = None
    unet = None

    while True:
        try:
            if not conn.poll(timeout=0.5):
                continue
            msg = conn.recv()
        except (EOFError, OSError, KeyboardInterrupt):
            break

        if not isinstance(msg, tuple) or len(msg) < 1:
            continue

        cmd = msg[0]
        if cmd == "shutdown":
            break

        if cmd == "ping":
            cur_topo = detect_display_topology()
            conn.send(("pong", {"topology": cur_topo, "ready": bool(vae_encoder is not None and unet is not None)}))
            continue

        if cmd == "init":
            cfg = msg[1]
            enc_xml = str(cfg["enc_xml"])
            unet_xml = str(cfg["unet_xml"])
            blob_dir = str(cfg["blob_dir"])
            if fault_mode == "compile_hang":
                time.sleep(999.0)
            try:
                t0 = time.perf_counter()
                # Headless D3 Wake-up Retry (up to 2 attempts if Intel UHD was asleep in Second-Screen-Only mode)
                last_err: Optional[Exception] = None
                for attempt in range(2):
                    try:
                        vae_encoder = _compile_with_safe_props(core, enc_xml, device, blob_dir, igpu_mode)
                        unet = _compile_with_safe_props(core, unet_xml, device, blob_dir, igpu_mode)
                        # Liveness Canary Infer: wakes Intel UHD from D3 & proves OpenCL/LevelZero works!
                        t_can = time.perf_counter()
                        can_req = vae_encoder.create_infer_request()
                        _ = can_req.infer([np.zeros((1, 1, 512, 256), dtype=np.float32)])[0]
                        canary_sec = time.perf_counter() - t_can
                        compile_sec = time.perf_counter() - t0
                        conn.send(("init_ok", {
                            "compile_sec": round(compile_sec, 3),
                            "canary_sec": round(canary_sec, 3),
                            "device": device,
                            "name": probe_info.get("name"),
                            "igpu_mode": igpu_mode,
                            "attempt": attempt + 1,
                        }))
                        last_err = None
                        break
                    except Exception as e:
                        last_err = e
                        vae_encoder = None
                        unet = None
                        if attempt == 0:
                            time.sleep(0.35)
                if last_err is not None:
                    conn.send(("init_err", str(last_err)))
            except Exception as e:
                conn.send(("init_err", str(e)))
            continue

        if cmd == "run_chunk":
            payload = msg[1]
            cid = int(payload["chunk_id"])
            if vae_encoder is None or unet is None:
                conn.send(("chunk_err", cid, "iGPU graphs not initialized"))
                continue
            try:
                lat_np, dt_c = _run_unet_chunk_in_worker(vae_encoder, unet, payload, conn, fault_mode)
                conn.send(("chunk_ok", cid, lat_np, dt_c))
            except Exception as e:
                conn.send(("chunk_err", cid, str(e)))
            continue

    os._exit(0)


if __name__ == "__main__":
    import argparse
    from multiprocessing.connection import Client

    parser = argparse.ArgumentParser(description="Isolated OpenVINO Intel iGPU Worker")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--authkey", type=str, required=True)
    parser.add_argument("--parent-pid", type=int, default=0)
    args = parser.parse_args()

    _arm_parent_watchdog(args.parent_pid)
    try:
        conn = Client(("127.0.0.1", args.port), authkey=bytes.fromhex(args.authkey))
    except Exception:
        os._exit(1)
    worker_main(conn, args.parent_pid)


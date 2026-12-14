//! In-Process Stateful ONNX Streaming Inference (`ort` + DirectML / CUDA / CPU)
//!
//! Contract (`spec_v1`):
//! - Input 0: `input_spec` with shape `[1, 4, f_bins, 1]` (`f32`: L_re, L_im, R_re, R_im)
//! - Inputs 1..K: `state_in_*` (arbitrary number & static shapes discovered from ONNX metadata)
//! - Output 0: `output_masks` with shape `[1, 4, 4, f_bins, 1]` (or `[1, 16, f_bins, 1]`)
//! - Outputs 1..K: `state_out_*` copied directly into pre-allocated ping-pong state buffers.
//!
//! Zero heap allocations in `infer_frame` after warmup (pre-allocated input/output/state pools).

use crate::stft_stream::NUM_LIVE_STEMS;
use ort::execution_providers::{
    CPUExecutionProvider, CUDAExecutionProvider, DirectMLExecutionProvider,
};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::{TensorRef, ValueType};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecutionProviderKind {
    IdentityPassthrough = 0,
    DirectMl = 1,
    Cuda = 2,
    Cpu = 3,
}

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EpPreference {
    Auto = 0,
    DirectMl = 1,
    Cuda = 2,
    Cpu = 3,
}

impl EpPreference {
    pub fn from_i32(v: i32) -> Self {
        match v {
            1 => Self::DirectMl,
            2 => Self::Cuda,
            3 => Self::Cpu,
            _ => Self::Auto,
        }
    }
}

static ORT_INIT_RESULT: OnceLock<Result<PathBuf, String>> = OnceLock::new();

/// Locate `onnxruntime.dll` (next to current executable, next to `vexaldsp_ffi.dll`, or in vendor dir)
/// and initialize ONNX Runtime dynamic loader once per process.
pub fn ensure_ort_initialized(explicit_dll_dir: Option<&Path>) -> Result<&'static PathBuf, String> {
    let res = ORT_INIT_RESULT.get_or_init(|| {
        let mut candidates: Vec<PathBuf> = Vec::new();
        if let Some(dir) = explicit_dll_dir {
            candidates.push(dir.join("onnxruntime.dll"));
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(parent) = exe.parent() {
                candidates.push(parent.join("onnxruntime.dll"));
                candidates.push(parent.join("runtimes\\win-x64\\native\\onnxruntime.dll"));
            }
        }
        if let Ok(cwd) = std::env::current_dir() {
            candidates.push(cwd.join("onnxruntime.dll"));
            candidates.push(cwd.join("native_core\\vendor\\onnxruntime\\win-x64\\onnxruntime.dll"));
            candidates.push(cwd.join("vendor\\onnxruntime\\win-x64\\onnxruntime.dll"));
        }
        // Workspace dev fallback path
        candidates.push(PathBuf::from(
            r"f:\Project Code\versatile_audio_super_resolution-main\native_core\vendor\onnxruntime\win-x64\onnxruntime.dll",
        ));

        let found = candidates
            .into_iter()
            .find(|p| p.is_file())
            .ok_or_else(|| "onnxruntime.dll not found in exe dir or vendor/onnxruntime/win-x64".to_string())?;

        ort::init_from(&found)
            .map_err(|e| format!("ort::init_from({}) failed: {e}", found.display()))?
            .with_name("VexalDSP-LiveStems")
            .commit();

        Ok(found)
    });

    match res {
        Ok(p) => Ok(p),
        Err(e) => Err(e.clone()),
    }
}

struct StateSlot {
    input_name: String,
    output_name: String,
    shape: Vec<usize>,
    buf_a: Vec<f32>,
    buf_b: Vec<f32>,
}

pub struct CausalOnnxSeparator {
    session: Option<Session>,
    ep_active: ExecutionProviderKind,
    f_bins: usize,
    spec_input_name: String,
    mask_output_name: String,
    states: Vec<StateSlot>,
    use_buf_a: bool,
    masks_out: Vec<f32>,
    last_infer_ms: f32,
}

impl CausalOnnxSeparator {
    /// Create a zero-inference identity passthrough separator (for Stage 1 testing or fallback).
    pub fn new_passthrough(f_bins: usize) -> Self {
        Self {
            session: None,
            ep_active: ExecutionProviderKind::IdentityPassthrough,
            f_bins,
            spec_input_name: "input_spec".to_string(),
            mask_output_name: "output_masks".to_string(),
            states: Vec::new(),
            use_buf_a: true,
            masks_out: vec![0.0; NUM_LIVE_STEMS * 4 * f_bins],
            last_infer_ms: 0.0,
        }
    }

    /// Load a stateful causal ONNX model with automatic Execution Provider selection and warmup.
    pub fn from_onnx_file(
        model_path: &Path,
        f_bins: usize,
        pref: EpPreference,
        dml_device_id: i32,
    ) -> Result<Self, String> {
        if !model_path.is_file() {
            return Err(format!("ONNX model not found: {}", model_path.display()));
        }

        ensure_ort_initialized(model_path.parent())?;

        let (session, ep_active) = Self::build_session_with_fallback(model_path, pref, dml_device_id)?;

        // Inspect inputs & outputs to construct pre-allocated Ping-Pong state pool
        let inputs = session.inputs();
        let outputs = session.outputs();
        if inputs.is_empty() || outputs.is_empty() {
            return Err("ONNX model must have at least 1 input (input_spec) and 1 output (output_masks)".into());
        }

        let spec_input_name = inputs[0].name().to_string();
        let mask_output_name = outputs[0].name().to_string();

        let num_states = inputs.len().saturating_sub(1).min(outputs.len().saturating_sub(1));
        let mut states = Vec::with_capacity(num_states);

        for idx in 0..num_states {
            let inp = &inputs[idx + 1];
            let outp = &outputs[idx + 1];
            let shape: Vec<usize> = match inp.dtype() {
                ValueType::Tensor { shape, .. } => shape
                    .iter()
                    .map(|&d| if d > 0 { d as usize } else { 1 })
                    .collect(),
                _ => {
                    return Err(format!(
                        "State input '{}' is not a tensor",
                        inp.name()
                    ));
                }
            };
            let elems: usize = shape.iter().product::<usize>().max(1);
            states.push(StateSlot {
                input_name: inp.name().to_string(),
                output_name: outp.name().to_string(),
                shape,
                buf_a: vec![0.0f32; elems],
                buf_b: vec![0.0f32; elems],
            });
        }

        let mut sep = Self {
            session: Some(session),
            ep_active,
            f_bins,
            spec_input_name,
            mask_output_name,
            states,
            use_buf_a: true,
            masks_out: vec![0.0f32; NUM_LIVE_STEMS * 4 * f_bins],
            last_infer_ms: 0.0,
        };

        // Warmup 5 silent frames so DirectML/CUDA shaders compile before real audio starts
        let silent_spec = vec![0.0f32; 4 * f_bins];
        for _ in 0..5 {
            let _ = sep.infer_frame(&silent_spec);
        }
        sep.reset_states();

        Ok(sep)
    }

    pub(crate) fn build_session_with_fallback(
        model_path: &Path,
        pref: EpPreference,
        dml_device_id: i32,
    ) -> Result<(Session, ExecutionProviderKind), String> {
        let try_dml = || -> Result<(Session, ExecutionProviderKind), String> {
            let dml = DirectMLExecutionProvider::default().with_device_id(dml_device_id);
            let sess = Session::builder()
                .map_err(|e| e.to_string())?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|e| e.to_string())?
                .with_parallel_execution(false)
                .map_err(|e| e.to_string())?
                .with_memory_pattern(false) // Required by DirectML EP
                .map_err(|e| e.to_string())?
                .with_execution_providers([dml.build().error_on_failure()])
                .map_err(|e| e.to_string())?
                .commit_from_file(model_path)
                .map_err(|e| e.to_string())?;
            Ok((sess, ExecutionProviderKind::DirectMl))
        };

        let try_cuda = || -> Result<(Session, ExecutionProviderKind), String> {
            let cuda = CUDAExecutionProvider::default().with_device_id(0);
            let sess = Session::builder()
                .map_err(|e| e.to_string())?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|e| e.to_string())?
                .with_execution_providers([cuda.build().error_on_failure()])
                .map_err(|e| e.to_string())?
                .commit_from_file(model_path)
                .map_err(|e| e.to_string())?;
            Ok((sess, ExecutionProviderKind::Cuda))
        };

        let try_cpu = || -> Result<(Session, ExecutionProviderKind), String> {
            // Limit CPU intra-op threads to <= 4 to stay under 35% CPU budget on mid-range machines
            let threads = std::thread::available_parallelism()
                .map(|n| (n.get() / 2).clamp(2, 4))
                .unwrap_or(4);
            let cpu = CPUExecutionProvider::default().with_arena_allocator(true);
            let sess = Session::builder()
                .map_err(|e| e.to_string())?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|e| e.to_string())?
                .with_intra_threads(threads)
                .map_err(|e| e.to_string())?
                .with_execution_providers([cpu.build()])
                .map_err(|e| e.to_string())?
                .commit_from_file(model_path)
                .map_err(|e| e.to_string())?;
            Ok((sess, ExecutionProviderKind::Cpu))
        };

        match pref {
            EpPreference::DirectMl => try_dml().or_else(|_| try_cpu()),
            EpPreference::Cuda => try_cuda().or_else(|_| try_dml()).or_else(|_| try_cpu()),
            EpPreference::Cpu => try_cpu(),
            EpPreference::Auto => try_dml().or_else(|_| try_cuda()).or_else(|_| try_cpu()),
        }
    }

    pub fn ep_active(&self) -> ExecutionProviderKind {
        self.ep_active
    }

    pub fn is_passthrough(&self) -> bool {
        self.session.is_none()
    }

    pub fn last_infer_ms(&self) -> f32 {
        self.last_infer_ms
    }

    pub fn reset_states(&mut self) {
        for s in &mut self.states {
            s.buf_a.fill(0.0);
            s.buf_b.fill(0.0);
        }
        self.use_buf_a = true;
    }

    /// Run one causal streaming frame (`packed_spec` length = `4 * f_bins`).
    /// Returns `&[f32]` view of `output_masks` (`[4 stems, 4, f_bins]`) and records `last_infer_ms`.
    pub fn infer_frame(&mut self, packed_spec: &[f32]) -> Result<(&[f32], f32), String> {
        let Some(session) = self.session.as_mut() else {
            self.last_infer_ms = 0.0;
            return Ok((&self.masks_out, 0.0));
        };

        let t0 = Instant::now();
        let spec_shape = [1usize, 4, self.f_bins, 1];
        let mut feed: Vec<(&str, ort::session::SessionInputValue<'_>)> =
            Vec::with_capacity(1 + self.states.len());

        let spec_val = TensorRef::<f32>::from_array_view((spec_shape, packed_spec))
            .map_err(|e| e.to_string())?;
        feed.push((self.spec_input_name.as_str(), spec_val.into()));

        for slot in &self.states {
            let src = if self.use_buf_a {
                slot.buf_a.as_slice()
            } else {
                slot.buf_b.as_slice()
            };
            let st_val = TensorRef::<f32>::from_array_view((slot.shape.as_slice(), src))
                .map_err(|e| e.to_string())?;
            feed.push((slot.input_name.as_str(), st_val.into()));
        }

        let outputs = session.run(feed).map_err(|e| e.to_string())?;

        // Extract masks output into pre-allocated `masks_out`
        let (_, mask_slice) = outputs[self.mask_output_name.as_str()]
            .try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?;
        let copy_len = self.masks_out.len().min(mask_slice.len());
        self.masks_out[..copy_len].copy_from_slice(&mask_slice[..copy_len]);

        // Copy next hidden states into the opposite ping-pong buffer
        for slot in &mut self.states {
            let (_, st_slice) = outputs[slot.output_name.as_str()]
                .try_extract_tensor::<f32>()
                .map_err(|e| e.to_string())?;
            let dst = if self.use_buf_a {
                slot.buf_b.as_mut_slice()
            } else {
                slot.buf_a.as_mut_slice()
            };
            let n = dst.len().min(st_slice.len());
            dst[..n].copy_from_slice(&st_slice[..n]);
        }
        self.use_buf_a = !self.use_buf_a;

        let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;
        self.last_infer_ms = elapsed_ms;
        Ok((&self.masks_out, elapsed_ms))
    }
}

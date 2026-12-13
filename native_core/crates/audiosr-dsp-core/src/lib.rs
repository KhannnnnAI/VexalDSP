//! AudioSR Studio Unified Rust DSP Core
//! Single Source of Truth shared between:
//! - Python AI Backend (`audiosr_native.pyd` via PyO3)
//! - C# Avalonia Desktop UI (`audiosr_ffi.dll` via C-ABI `[LibraryImport]`)

pub mod analyzer_rt;
pub mod club_stage_sim;
pub mod ebur128;
pub mod filters;
pub mod fusion;
pub mod inspector;
pub mod live_preview;
pub mod mastering;
pub mod stem_mixer;
pub mod waveform;

/// Report build & CPU SIMD capabilities for telemetry displays.
pub fn engine_capabilities() -> String {
    #[allow(unused_mut)]
    let mut features = Vec::new();
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            features.push("AVX2");
        }
        if std::is_x86_feature_detected!("fma") {
            features.push("FMA");
        }
        if std::is_x86_feature_detected!("avx512f") {
            features.push("AVX-512");
        }
    }
    let simd = if features.is_empty() {
        "Scalar".to_string()
    } else {
        features.join("+")
    };
    format!(
        "AudioSR Rust Core v{} ({} | {} threads)",
        env!("CARGO_PKG_VERSION"),
        simd,
        rayon::current_num_threads()
    )
}

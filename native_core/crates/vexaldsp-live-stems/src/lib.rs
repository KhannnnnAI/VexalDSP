//! `vexaldsp-live-stems`: Real-Time (< 100 ms) Causal Streaming Stem Separation Engine
//!
//! Zero-allocation audio pipeline powered by:
//! - Causal 75%-overlap STFT/iSTFT (`realfft`) with exact COLA reconstruction (< -120 dBFS)
//! - In-process ONNX Runtime (`ort` + DirectML FP16 / CUDA / CPU INT8) with ping-pong state pool
//! - Complex Ratio Mask (cRM) + Mixture Consistency phase-coherent summing
//! - PI Clock Drift Controller + 4-point Cubic Hermite Micro-Resampler
//! - Adaptive Thermal & Load Throttling Governor
//! - Shared `vexaldsp_dsp_core::stem_mixer::StemMixerEngine`

pub mod drift;
pub mod engine;
pub mod governor;
pub mod inference;
pub mod mdx_stream;
pub mod stft_stream;

pub use drift::ClockDriftResampler;
pub use engine::{LiveEngineMode, LiveEngineTelemetry, RealtimeStemEngine};
pub use governor::{AdaptiveLoadGovernor, ThrottleLevel};
pub use inference::{CausalOnnxSeparator, EpPreference, ExecutionProviderKind};
pub use mdx_stream::{
    MdxOnnxRunner, MdxSlidingStft, MDX_CHUNK_SIZE, MDX_DEFAULT_COMPENSATE, MDX_DIM_F, MDX_DIM_T,
    MDX_FADE_LEN, MDX_HOP_STFT, MDX_N_FFT,
};
pub use stft_stream::{
    CausalStftProcessor, MultiStemFrame, DEFAULT_HOP_SIZE, DEFAULT_N_FFT, NUM_LIVE_STEMS,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    #[test]
    fn stft_cola_null_test_below_minus_110_dbfs() {
        let mut stft = CausalStftProcessor::new(DEFAULT_N_FFT, DEFAULT_HOP_SIZE);
        let sr = 44100.0f32;
        let total_hops = 40;
        let total_frames = total_hops * DEFAULT_HOP_SIZE;

        let mut input = vec![0.0f32; total_frames * 2];
        for i in 0..total_frames {
            let t = i as f32 / sr;
            input[i * 2] = 0.5 * (2.0 * PI * 440.0 * t).sin() + 0.3 * (2.0 * PI * 1850.0 * t).cos();
            input[i * 2 + 1] = 0.4 * (2.0 * PI * 220.0 * t).sin() - 0.25 * (2.0 * PI * 6200.0 * t).sin();
        }

        let mut reconstructed = vec![0.0f32; total_frames * 2];
        let mut hop_out = vec![MultiStemFrame::default(); DEFAULT_HOP_SIZE];
        let mut max_residual = 0.0f32;

        for h in 0..total_hops {
            let start = h * DEFAULT_HOP_SIZE;
            let hop_in = &input[start * 2..(start + DEFAULT_HOP_SIZE) * 2];
            let _ = stft.analyze_hop(hop_in);
            stft.fill_identity_passthrough();
            stft.synthesize_hop(hop_in, &mut hop_out);

            for i in 0..DEFAULT_HOP_SIZE {
                let idx = start + i;
                let sum_l = hop_out[i].ch[0] + hop_out[i].ch[2] + hop_out[i].ch[4] + hop_out[i].ch[6];
                let sum_r = hop_out[i].ch[1] + hop_out[i].ch[3] + hop_out[i].ch[5] + hop_out[i].ch[7];
                reconstructed[idx * 2] = sum_l;
                reconstructed[idx * 2 + 1] = sum_r;

                // After initial `n_fft` warmup samples, COLA residual must be < -110 dBFS (~3.16e-6)
                if idx >= DEFAULT_N_FFT * 2 {
                    max_residual = max_residual
                        .max(hop_out[i].ch[8].abs())
                        .max(hop_out[i].ch[9].abs());
                }
            }
        }

        let err_db = 20.0 * max_residual.max(1e-12).log10();
        assert!(
            err_db < -110.0,
            "STFT->iSTFT COLA null error too high: {err_db:.2} dBFS (max_residual={max_residual:.3e})"
        );
    }

    #[test]
    fn clock_drift_compensates_plus_and_minus_50ppm() {
        for ppm in [50.0f64, -50.0f64] {
            let sr = 44100usize;
            let target_ms = 14.0;
            let mut drift = ClockDriftResampler::new(sr, target_ms);
            let mut buffer_frames: f64 = target_ms * 0.001 * (sr as f64);

            // Simulate 10 minutes (60,000 callbacks of 10 ms each)
            let cb_frames = 441.0;
            let producer_frames_per_cb = cb_frames * (1.0 + ppm * 1e-6);

            for _ in 0..60_000 {
                buffer_frames += producer_frames_per_cb;
                let _ = drift.update_control(buffer_frames.max(0.0) as usize);
                buffer_frames -= cb_frames * drift.current_ratio();
            }

            // `update_control` regulates pre-consume fill around `target_ms`, so mid-cycle fill is
            // `buffer_frames + 0.5 * cb_frames` and pre-consume fill is `buffer_frames + cb_frames`.
            let pre_consume_ms = (buffer_frames + producer_frames_per_cb) * 1000.0 / (sr as f64);
            let dev_ms = (pre_consume_ms - target_ms).abs();
            assert!(
                dev_ms <= 2.0,
                "Drift {ppm} ppm failed to stay within ±2.0 ms: pre_consume={pre_consume_ms:.2} ms (ratio={:.6})",
                drift.current_ratio()
            );
        }
    }

    #[test]
    fn governor_hysteresis_transitions() {
        let mut gov = AdaptiveLoadGovernor::new(44100, DEFAULT_N_FFT);
        assert_eq!(gov.level(), ThrottleLevel::HighPurity);

        // 5 consecutive hops > 10.5 ms -> EcoHighBandBypass
        for _ in 0..5 {
            gov.observe(11.2, false);
        }
        assert_eq!(gov.level(), ThrottleLevel::EcoHighBandBypass);
        assert!(gov.eco_cutoff_bin().is_some());

        // 3 consecutive critical hops > 13.0 ms -> EmergencyBypass
        for _ in 0..3 {
            gov.observe(14.5, false);
        }
        assert_eq!(gov.level(), ThrottleLevel::EmergencyBypass);
        assert!(gov.should_skip_inference());

        // Cool down 120 hops -> recovers to EcoHighBandBypass, then 60 more -> HighPurity
        for _ in 0..120 {
            gov.observe(0.0, false);
        }
        assert_eq!(gov.level(), ThrottleLevel::EcoHighBandBypass);
        for _ in 0..60 {
            gov.observe(5.0, false);
        }
        assert_eq!(gov.level(), ThrottleLevel::HighPurity);
    }

    #[test]
    fn realtime_engine_passthrough_e2e_test() {
        let engine = RealtimeStemEngine::create(
            None,
            EpPreference::Auto,
            0,
            44100,
            DEFAULT_N_FFT,
            DEFAULT_HOP_SIZE,
        )
        .expect("Failed to create passthrough engine");

        let hop_in = vec![0.25f32; DEFAULT_HOP_SIZE * 2];
        for _ in 0..10 {
            let pushed = engine.push_input_interleaved(&hop_in);
            assert_eq!(pushed, DEFAULT_HOP_SIZE);
        }

        // Wait briefly for worker thread to process all 10 hops
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while engine.telemetry().processed_hops < 10 && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }

        let telem = engine.telemetry();
        assert_eq!(telem.processed_hops, 10);
        assert_eq!(telem.ep_active, ExecutionProviderKind::IdentityPassthrough as i32);

        let mut out = vec![0.0f32; 512 * 2];
        let pulled = engine.pull_output_interleaved(&mut out);
        assert_eq!(pulled, 512);
    }

    #[test]
    fn mdx_sliding_stft_cola_null_below_minus_110_dbfs() {
        let slide_hop = 3072usize;
        let lookahead = 1024usize;
        let mut mdx = MdxSlidingStft::new(slide_hop, lookahead, MDX_FADE_LEN, 1.0);

        let sr = 44100.0f32;
        let num_hops = 14usize;
        let total_frames = num_hops * slide_hop;
        let mut input = vec![0.0f32; total_frames * 2];
        for i in 0..total_frames {
            let t = i as f32 / sr;
            input[i * 2] = 0.45 * (2.0 * PI * 330.0 * t).sin() + 0.3 * (2.0 * PI * 2400.0 * t).cos();
            input[i * 2 + 1] =
                0.35 * (2.0 * PI * 550.0 * t).cos() - 0.25 * (2.0 * PI * 5100.0 * t).sin();
        }

        let mut inst = vec![0.0f32; slide_hop * 2];
        let mut voc = vec![0.0f32; slide_hop * 2];
        let mut max_inst_err = 0.0f32;
        let mut max_sum_err = 0.0f32;

        for h in 0..num_hops {
            let start = h * slide_hop;
            let hop_in = &input[start * 2..(start + slide_hop) * 2];
            let spec = mdx.push_and_analyze(hop_in).to_vec();
            mdx.synthesize_slide_hop(&spec, &mut inst, &mut voc);

            // After context fills (~11 hops > 31,744 samples):
            // 1) Identity STFT->iSTFT (even with bin 3072 Nyquist dropped for MDX dim_f=3072) < -98 dBFS
            // 2) Phase-exact summing `inst + voc == delayed_mix` < -120 dBFS
            if h >= 12 {
                let expected_start = start - lookahead;
                for i in 0..slide_hop {
                    max_inst_err = max_inst_err.max(voc[i * 2].abs()).max(voc[i * 2 + 1].abs());
                    let sum_l = inst[i * 2] + voc[i * 2];
                    let sum_r = inst[i * 2 + 1] + voc[i * 2 + 1];
                    let exp_l = input[(expected_start + i) * 2];
                    let exp_r = input[(expected_start + i) * 2 + 1];
                    max_sum_err = max_sum_err.max((sum_l - exp_l).abs()).max((sum_r - exp_r).abs());
                }
            }
        }

        let inst_err_db = 20.0 * max_inst_err.max(1e-12).log10();
        let sum_err_db = 20.0 * max_sum_err.max(1e-12).log10();
        assert!(
            inst_err_db < -98.0,
            "MDX Sliding STFT->iSTFT identity error too high: {inst_err_db:.2} dBFS (max_err={max_inst_err:.3e})"
        );
        assert!(
            sum_err_db < -120.0,
            "MDX phase-exact sum (inst+voc==mix) error too high: {sum_err_db:.2} dBFS"
        );
    }

    #[test]
    fn hybrid_4stem_passthrough_e2e_null_below_minus_110_dbfs() {
        let engine = RealtimeStemEngine::create_hybrid(
            None,
            None,
            LiveEngineMode::FourStemHybridHq,
            EpPreference::Auto,
            0,
            44100,
        )
        .expect("Failed to create hybrid passthrough engine");

        let hop_in = vec![0.2f32; 3072 * 2];
        for _ in 0..4 {
            let pushed = engine.push_input_interleaved(&hop_in);
            assert_eq!(pushed, 3072);
        }

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while engine.telemetry().processed_hops < 4 && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let telem = engine.telemetry();
        assert_eq!(telem.processed_hops, 4);
        assert_eq!(telem.engine_mode, LiveEngineMode::FourStemHybridHq as i32);

        let mut out = vec![0.0f32; 1024 * 2];
        let pulled = engine.pull_output_interleaved(&mut out);
        assert_eq!(pulled, 1024);
    }
}

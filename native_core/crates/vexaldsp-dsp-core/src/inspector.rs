//! Native Audio Decoder (Symphonia), Studio-Grade SIMD Resampler (Rubato),
//! True Spectral Ceiling Welch PSD Detector, and Fast Overlap-Add Reconstruction.

use crate::mastering::measure_spectral_ceiling_hz;
use rayon::prelude::*;
use rubato::{
    Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};
use std::fs::File;
use std::path::Path;
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{DecoderOptions, CODEC_TYPE_NULL};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

#[derive(Clone, Debug)]
pub struct DecodedStereoAudio {
    pub left: Vec<f32>,
    pub right: Vec<f32>,
    pub sample_rate: usize,
    pub original_channels: usize,
    pub bits_per_sample: usize,
    pub duration_sec: f64,
}

/// Fast native decoding for WAV, FLAC, MP3, AAC/M4A, OGG/Vorbis, AIFF using Symphonia (no Python/librosa overhead).
pub fn decode_audio_file(path: &Path) -> Result<DecodedStereoAudio, String> {
    let file = File::open(path).map_err(|e| format!("Cannot open {}: {}", path.display(), e))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }

    let probed = symphonia::default::get_probe()
        .format(&hint, mss, &FormatOptions::default(), &MetadataOptions::default())
        .map_err(|e| format!("Symphonia probe failed: {}", e))?;

    let mut format = probed.format;
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .ok_or_else(|| "No supported audio track found".to_string())?;

    let track_id = track.id;
    let sr = track.codec_params.sample_rate.unwrap_or(48000) as usize;
    let orig_ch = track.codec_params.channels.map(|c| c.count()).unwrap_or(2);
    let bps = track.codec_params.bits_per_sample.unwrap_or(16) as usize;
    let est_frames = track.codec_params.n_frames.unwrap_or(0) as usize;

    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| format!("Symphonia decoder init failed: {}", e))?;

    let mut left = Vec::with_capacity(est_frames);
    let mut right = Vec::with_capacity(est_frames);
    let mut sample_buf: Option<SampleBuffer<f32>> = None;

    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymphoniaError::IoError(ref e))
                if e.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(_) => break,
        };
        if packet.track_id() != track_id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(decoded) => {
                let spec = *decoded.spec();
                let ch_count = spec.channels.count().max(1);
                let frames = decoded.frames();
                if sample_buf.is_none() || sample_buf.as_ref().unwrap().capacity() < decoded.capacity() * ch_count {
                    sample_buf = Some(SampleBuffer::<f32>::new(decoded.capacity() as u64, spec));
                }
                let buf = sample_buf.as_mut().unwrap();
                buf.copy_interleaved_ref(decoded);
                let samples = buf.samples();

                if ch_count == 1 {
                    for &s in &samples[..frames] {
                        left.push(s);
                        right.push(s);
                    }
                } else {
                    for f in 0..frames {
                        let base = f * ch_count;
                        left.push(samples[base]);
                        right.push(samples[base + 1]);
                    }
                }
            }
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(_) => break,
        }
    }

    let duration_sec = (left.len() as f64) / (sr.max(1) as f64);
    Ok(DecodedStereoAudio {
        left,
        right,
        sample_rate: sr,
        original_channels: orig_ch,
        bits_per_sample: bps,
        duration_sec,
    })
}

/// Studio-quality SIMD Sinc Resampler (`rubato`) for f64 stereo audio (e.g. 48 kHz <-> 44.1 kHz).
pub fn resample_stereo_f64(
    left: &[f64],
    right: &[f64],
    src_sr: usize,
    dst_sr: usize,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let n = left.len().min(right.len());
    if n == 0 || src_sr == dst_sr {
        return Ok((left[..n].to_vec(), right[..n].to_vec()));
    }
    let ratio = (dst_sr as f64) / (src_sr as f64);
    let params = SincInterpolationParameters {
        sinc_len: 128,
        f_cutoff: 0.95,
        interpolation: SincInterpolationType::Cubic,
        oversampling_factor: 256,
        window: WindowFunction::BlackmanHarris2,
    };
    let chunk_size = 4096usize;
    let mut resampler = SincFixedIn::<f64>::new(ratio, 1.05, params, chunk_size, 2)
        .map_err(|e| format!("Rubato init error: {}", e))?;

    let expected_out = ((n as f64) * ratio).round() as usize;
    let mut out_l = Vec::with_capacity(expected_out + chunk_size);
    let mut out_r = Vec::with_capacity(expected_out + chunk_size);

    let mut pos = 0usize;
    while pos + chunk_size <= n {
        let waves = vec![&left[pos..pos + chunk_size], &right[pos..pos + chunk_size]];
        let res = resampler
            .process(&waves, None)
            .map_err(|e| format!("Rubato process error: {}", e))?;
        out_l.extend_from_slice(&res[0]);
        out_r.extend_from_slice(&res[1]);
        pos += chunk_size;
    }

    if pos < n {
        let mut rem_l = vec![0.0_f64; chunk_size];
        let mut rem_r = vec![0.0_f64; chunk_size];
        let rem = n - pos;
        rem_l[..rem].copy_from_slice(&left[pos..n]);
        rem_r[..rem].copy_from_slice(&right[pos..n]);
        let waves = vec![rem_l.as_slice(), rem_r.as_slice()];
        let res = resampler
            .process(&waves, None)
            .map_err(|e| format!("Rubato tail error: {}", e))?;
        out_l.extend_from_slice(&res[0]);
        out_r.extend_from_slice(&res[1]);
    }

    // Account for sinc delay & trim to exact expected output length
    let delay = resampler.output_delay();
    if out_l.len() > delay {
        out_l.drain(..delay);
        out_r.drain(..delay);
    }
    out_l.truncate(expected_out);
    out_r.truncate(expected_out);
    Ok((out_l, out_r))
}

/// Fast native spectral ceiling detection from file (replaces slow `soundfile` + `scipy.signal.welch` in `audio_inspector.py`).
pub fn detect_spectral_ceiling_from_file(path: &Path) -> Result<(f64, usize, usize, usize, f64), String> {
    let dec = decode_audio_file(path)?;
    let n = dec.left.len();
    let mono: Vec<f64> = (0..n)
        .into_par_iter()
        .map(|i| 0.5 * (dec.left[i] as f64 + dec.right[i] as f64))
        .collect();
    let ceiling_hz = measure_spectral_ceiling_hz(&mono, dec.sample_rate, 60);
    Ok((
        ceiling_hz,
        dec.sample_rate,
        dec.original_channels,
        dec.bits_per_sample,
        dec.duration_sec,
    ))
}

/// Fast Linear Overlap-Add Chunk Reconstructor (accelerates `inference.py` & `app.py` channel stitching).
pub fn overlap_add_chunks_f32(
    chunks: &[&[f32]],
    orig_lengths: &[usize],
    output_chunk_samples: usize,
    output_overlap_samples: usize,
) -> Vec<f32> {
    let n_chunks = chunks.len();
    if n_chunks == 0 {
        return Vec::new();
    }
    let enable_overlap = output_overlap_samples > 0;
    let hop = if enable_overlap {
        output_chunk_samples.saturating_sub(output_overlap_samples).max(1)
    } else {
        output_chunk_samples.max(1)
    };
    let total_len = n_chunks * output_chunk_samples
        - (n_chunks - 1) * (if enable_overlap { output_overlap_samples } else { 0 });
    let mut out = vec![0.0_f32; total_len];

    for (i, &chunk) in chunks.iter().enumerate() {
        let keep = orig_lengths.get(i).copied().unwrap_or(chunk.len()).min(chunk.len());
        let start = i * hop;
        let ov = output_overlap_samples.min(keep);
        let inv_ov = if ov > 1 { 1.0 / ((ov - 1) as f32) } else { 1.0 };

        for k in 0..keep {
            let mut val = chunk[k];
            if enable_overlap && ov > 1 {
                if i > 0 && k < ov {
                    val *= (k as f32) * inv_ov;
                }
                if i + 1 < n_chunks && k >= keep - ov {
                    let tail_k = k - (keep - ov);
                    val *= 1.0 - (tail_k as f32) * inv_ov;
                }
            }
            if start + k < total_len {
                out[start + k] += val;
            }
        }
    }
    out
}

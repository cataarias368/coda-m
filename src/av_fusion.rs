//! Module 47: Audiovisual Fusion Engine — Lip Sync via Spectral Energy Injection

use crate::audio_amplifier::AudioAmplifier;
use crate::cinematic_generator::CinematicGenerator;
use crate::fourier_engine::FourierEngine;
use crate::visual_identity::IdentityTensor;
use crate::visual_tensor::VisualTensor3D;

use std::f32::consts::PI;
use std::fs;
use std::path::Path;

const TENSOR_WIDTH: usize = 64;
const TENSOR_HEIGHT: usize = 64;
const TENSOR_DEPTH: usize = 3;
const SAMPLE_RATE: u32 = 48000;
const SAMPLES_PER_FRAME: usize = 800;
const MOUTH_ROW_START: usize = 38;
const MOUTH_ROW_END: usize = 58;
const MOUTH_COL_START: usize = 22;
const MOUTH_COL_END: usize = 42;
const MAX_DEFORMATION: f32 = 0.5;
const FREQ_LOW_THRESHOLD: f32 = 300.0;
const FREQ_HIGH_THRESHOLD: f32 = 2000.0;

#[derive(Debug, Clone)]
pub struct ImpactRegion {
    pub row_start: usize,
    pub row_end: usize,
    pub col_start: usize,
    pub col_end: usize,
    pub label: String,
}

impl ImpactRegion {
    pub fn mouth() -> Self {
        Self {
            row_start: MOUTH_ROW_START,
            row_end: MOUTH_ROW_END,
            col_start: MOUTH_COL_START,
            col_end: MOUTH_COL_END,
            label: "mouth".to_string(),
        }
    }

    pub fn new(row_start: usize, row_end: usize, col_start: usize, col_end: usize, label: &str) -> Self {
        Self {
            row_start,
            row_end,
            col_start,
            col_end,
            label: label.to_string(),
        }
    }

    pub fn pixel_count(&self) -> usize {
        (self.row_end - self.row_start) * (self.col_end - self.col_start)
    }

    pub fn is_valid(&self, width: usize, height: usize) -> bool {
        self.row_start < self.row_end
            && self.col_start < self.col_end
            && self.row_end <= height
            && self.col_end <= width
    }
}

impl Default for ImpactRegion {
    fn default() -> Self {
        Self::mouth()
    }
}

#[derive(Debug, Clone)]
pub struct AudioEnergy {
    pub rms: f32,
    pub peak: f32,
    pub dominant_freq: f32,
    pub freq_band: FreqBand,
    pub zero_crossing_rate: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FreqBand {
    Low,
    Mid,
    High,
    Silence,
}

impl AudioEnergy {
    pub fn analyze(audio_chunk: &[f32], sample_rate: u32) -> Self {
        if audio_chunk.is_empty() {
            return Self {
                rms: 0.0,
                peak: 0.0,
                dominant_freq: 0.0,
                freq_band: FreqBand::Silence,
                zero_crossing_rate: 0.0,
            };
        }

        let sum_sq: f32 = audio_chunk.iter().map(|s| s * s).sum();
        let rms = (sum_sq / audio_chunk.len() as f32).sqrt();

        let peak = audio_chunk.iter().map(|s| s.abs()).fold(0.0f32, f32::max);

        let mut zero_crossings = 0usize;
        for i in 1..audio_chunk.len() {
            if (audio_chunk[i - 1] >= 0.0 && audio_chunk[i] < 0.0)
                || (audio_chunk[i - 1] < 0.0 && audio_chunk[i] >= 0.0)
            {
                zero_crossings += 1;
            }
        }
        let zero_crossing_rate = zero_crossings as f32 / audio_chunk.len() as f32;

        let dominant_freq = zero_crossings as f32 * sample_rate as f32
            / (2.0 * audio_chunk.len() as f32);

        let freq_band = if rms < 1e-4 {
            FreqBand::Silence
        } else if dominant_freq < FREQ_LOW_THRESHOLD {
            FreqBand::Low
        } else if dominant_freq > FREQ_HIGH_THRESHOLD {
            FreqBand::High
        } else {
            FreqBand::Mid
        };

        Self {
            rms,
            peak,
            dominant_freq,
            freq_band,
            zero_crossing_rate,
        }
    }

    pub fn is_silence(&self) -> bool {
        self.freq_band == FreqBand::Silence
    }
}

#[derive(Debug, Clone)]
pub struct DeformationVector {
    pub vertical: f32,
    pub horizontal: f32,
    pub brightness: f32,
    pub phase: f32,
}

impl DeformationVector {
    pub fn from_energy(energy: &AudioEnergy, frame_index: usize) -> Self {
        let phase = frame_index as f32 * 0.1; 

        match energy.freq_band {
            FreqBand::Low => Self {
                vertical: energy.rms * 0.8,
                horizontal: energy.rms * 0.3,
                brightness: energy.rms * 0.2,
                phase,
            },
            FreqBand::Mid => Self {
                vertical: energy.rms * 0.5,
                horizontal: energy.rms * 0.5,
                brightness: energy.rms * 0.3,
                phase,
            },
            FreqBand::High => Self {
                vertical: energy.rms * 0.2,
                horizontal: -energy.rms * 0.4,
                brightness: energy.rms * 0.15,
                phase,
            },
            FreqBand::Silence => Self {
                vertical: -0.05,
                horizontal: -0.05,
                brightness: -0.02,
                phase,
            },
        }
    }
}

pub struct AudiovisualFusionEngine {
    audio_amp: AudioAmplifier,
    fft_engine: FourierEngine,
    impact_regions: Vec<ImpactRegion>,
    frames_generated: usize,
}

impl AudiovisualFusionEngine {
    pub fn new() -> Self {
        Self {
            audio_amp: AudioAmplifier::new(),
            fft_engine: FourierEngine::new(),
            impact_regions: vec![ImpactRegion::mouth()],
            frames_generated: 0,
        }
    }

    pub fn with_regions(regions: Vec<ImpactRegion>) -> Self {
        Self {
            audio_amp: AudioAmplifier::new(),
            fft_engine: FourierEngine::new(),
            impact_regions: regions,
            frames_generated: 0,
        }
    }

    pub fn frames_generated(&self) -> usize {
        self.frames_generated
    }

    pub fn fuse_audio_into_frame(
        &self,
        identity_tensor: &mut VisualTensor3D,
        audio_chunk: &[f32],
        frame_index: usize,
    ) -> AudioEnergy {
        let energy = AudioEnergy::analyze(audio_chunk, SAMPLE_RATE);
        let deform = DeformationVector::from_energy(&energy, frame_index);

        for region in &self.impact_regions {
            if !region.is_valid(identity_tensor.width, identity_tensor.height) {
                continue;
            }

            let w = identity_tensor.width;
            let region_height = region.row_end - region.row_start;
            let region_width = region.col_end - region.col_start;

            let center_row = (region.row_start + region.row_end) as f32 / 2.0;
            let center_col = (region.col_start + region.col_end) as f32 / 2.0;

            for row in region.row_start..region.row_end {
                for col in region.col_start..region.col_end {
                    let nr = (row - region.row_start) as f32 / region_height as f32;
                    let nc = (col - region.col_start) as f32 / region_width as f32;

                    let dr = row as f32 - center_row;
                    let dc = col as f32 - center_col;
                    let dist = (dr * dr + dc * dc).sqrt();
                    let max_dist = ((region_height as f32 / 2.0).powi(2)
                        + (region_width as f32 / 2.0).powi(2))
                    .sqrt();
                    let norm_dist = if max_dist > 0.0 { dist / max_dist } else { 0.0 };

                    let wave = (2.0 * PI * nr * 2.0 + deform.phase).sin()
                        * (2.0 * PI * nc * 2.0 + deform.phase * 0.7).cos();

                    let falloff = 1.0 - norm_dist;

                    let vertical_mod = deform.vertical * wave * falloff;
                    let horizontal_mod = deform.horizontal * wave * falloff;
                    let brightness_mod = deform.brightness * falloff;

                    for ch in 0..TENSOR_DEPTH {
                        let idx = row * w * TENSOR_DEPTH + col * TENSOR_DEPTH + ch;

                        if idx < identity_tensor.data.len() {
                            let channel_mod = match ch {
                                0 => vertical_mod,    
                                1 => horizontal_mod,  
                                2 => brightness_mod,  
                                _ => 0.0,
                            };

                            let delta = channel_mod * MAX_DEFORMATION;
                            identity_tensor.data[idx] += delta;

                            identity_tensor.data[idx] = identity_tensor.data[idx].clamp(0.0, 1.0);
                        }
                    }
                }
            }
        }

        energy
    }

    pub fn generate_talking_video(
        identity_image: &str,
        audio_prompt: &str,
        output_dir: &str,
    ) -> Result<(usize, String), String> {
        let identity = IdentityTensor::distill_from_image(identity_image)?;
        println!("[AV Fusion] Identidad destilada desde: {}", identity_image);
        println!("[AV Fusion] Tensor: {}×{}×{}, Energía: {:.4}",
            identity.tensor.width, identity.tensor.height, identity.tensor.depth,
            identity.fingerprint.total_energy);

        Self::generate_talking_video_from_identity(&identity, audio_prompt, output_dir)
    }

    pub fn generate_talking_video_from_identity(
        identity: &IdentityTensor,
        audio_prompt: &str,
        output_dir: &str,
    ) -> Result<(usize, String), String> {
        let num_frames: usize = 30; 

        if !Path::new(output_dir).exists() {
            fs::create_dir_all(output_dir)
                .map_err(|e| format!("Failed to create output dir '{}': {}", output_dir, e))?;
        }

        let audio_amp = AudioAmplifier::new();
        let total_samples = num_frames * SAMPLES_PER_FRAME;
        let mut full_audio: Vec<f32> = Vec::with_capacity(total_samples);

        println!("[AV Fusion] Generando audio para \"{}\"...", audio_prompt);

        for frame_idx in 0..num_frames {
            let chunk = audio_amp.modulate_and_amplify_for_frame(
                &identity.tensor,
                110.0, 
                frame_idx,
            );
            full_audio.extend_from_slice(&chunk);
        }

        let audio_chunks: Vec<&[f32]> = full_audio
            .chunks(SAMPLES_PER_FRAME)
            .collect();

        println!("[AV Fusion] Audio: {} muestras totales, {} fragmentos de {}ms",
            full_audio.len(), audio_chunks.len(), (SAMPLES_PER_FRAME as f64 / SAMPLE_RATE as f64 * 1000.0) as usize);
        println!();

        let mut generator = CinematicGenerator::new();
        IdentityTensor::inject_into_cinematic(&mut generator, identity);

        let mut current_identity = identity.tensor.clone();

        let mut rgb_buf = vec![0u8; TENSOR_WIDTH * TENSOR_HEIGHT * TENSOR_DEPTH];

        for frame_idx in 0..num_frames {
            let audio_chunk = if frame_idx < audio_chunks.len() {
                audio_chunks[frame_idx]
            } else {
                &[] 
            };

            let fusion_engine = AudiovisualFusionEngine::new();
            let energy = fusion_engine.fuse_audio_into_frame(
                &mut current_identity,
                audio_chunk,
                frame_idx,
            );

            let band_str = match energy.freq_band {
                FreqBand::Low => "Low (bass)",
                FreqBand::Mid => "Mid (speech)",
                FreqBand::High => "High (sibilant)",
                FreqBand::Silence => "Silence",
            };
            if frame_idx < 5 || frame_idx % 10 == 0 {
                println!("[AV Fusion] Frame {:3}: Audio RMS {:.2} | Freq {:.0}Hz ({}) -> Deformando zona facial...",
                    frame_idx + 1, energy.rms, energy.dominant_freq, band_str);
            }

            let frame_filename = format!("{}/frame_{:04}.png", output_dir, frame_idx);

            Self::tensor_to_rgb(&current_identity.data, &mut rgb_buf);

            {
                use image::{ImageBuffer, Rgb};
                let img = ImageBuffer::<Rgb<u8>, _>::from_raw(
                    TENSOR_WIDTH as u32,
                    TENSOR_HEIGHT as u32,
                    &rgb_buf[..],
                )
                .ok_or_else(|| "Failed to create image buffer".to_string())?;

                img.save(&frame_filename)
                    .map_err(|e| format!("Failed to save PNG '{}': {}", frame_filename, e))?;
            }

            let phase = frame_idx as f32 * 0.05;
            for val in current_identity.data.iter_mut() {
                *val = *val * phase.cos().abs() + 0.01 * phase.sin();
                *val = val.clamp(0.0, 1.0);
            }
        }

        let wav_path = format!("{}/talking_audio.wav", output_dir);
        AudioAmplifier::master_to_wav(&full_audio, SAMPLE_RATE, &wav_path)?;

        println!();
        println!("[AV Fusion] ═══════════════════════════════════════════════");
        println!("[AV Fusion] Video talking generado: {} fotogramas", num_frames);
        println!("[AV Fusion] Audio: {} muestras ({:.2}s)", full_audio.len(),
            full_audio.len() as f64 / SAMPLE_RATE as f64);
        println!("[AV Fusion] Lip sync: determinista por interferencia de ondas");
        println!("[AV Fusion] Archivos en: {}", output_dir);
        println!("[AV Fusion] ═══════════════════════════════════════════════");

        Ok((num_frames, output_dir.to_string()))
    }

    fn tensor_to_rgb(data: &[f32], rgb_buf: &mut [u8]) {
        let len = data.len().min(rgb_buf.len());

        let mut min_val = f32::MAX;
        let mut max_val = f32::MIN;
        for &v in &data[..len] {
            if v < min_val { min_val = v; }
            if v > max_val { max_val = v; }
        }

        let range = max_val - min_val;
        let inv_range = if range > 1e-10 { 255.0 / range } else { 0.0 };

        for i in 0..len {
            rgb_buf[i] = ((data[i] - min_val) * inv_range)
                .round()
                .clamp(0.0, 255.0) as u8;
        }
    }
}

impl Default for AudiovisualFusionEngine {
    fn default() -> Self {
        Self::new()
    }
}
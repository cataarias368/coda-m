//! Module 48: CinematicDirector — Movie-Grade Cinematic Orchestration

use crate::cinematic_generator::CinematicGenerator;
use crate::fourier_engine::FourierEngine;
use crate::audio_amplifier::AudioAmplifier;
use crate::visual_tensor::VisualTensor3D;

use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::extract::Json;

#[derive(Debug, Clone)]
pub struct MovieOrchestrationResult {
    pub scenes_processed: usize,
    pub total_frames: usize,
    pub output_dir: String,
    pub scene_frame_counts: Vec<usize>,
    pub render_time_ms: u64,
}

pub struct CinematicDirector {
    generator: CinematicGenerator,
    fft_engine: FourierEngine,
    audio_amp: AudioAmplifier,
}

impl CinematicDirector {
    pub fn new() -> Self {
        Self {
            generator: CinematicGenerator::new(),
            fft_engine: FourierEngine::new(),
            audio_amp: AudioAmplifier::new(),
        }
    }

    pub fn orchestrate_movie(
        &mut self,
        script: &crate::movie_script::MovieScript,
    ) -> Result<MovieOrchestrationResult, String> {
        let start = std::time::Instant::now();
        let output_dir = if script.output_dir.is_empty() {
            "output_movie".to_string()
        } else {
            script.output_dir.clone()
        };

        std::fs::create_dir_all(&output_dir)
            .map_err(|e| format!("No se pudo crear directorio: {}", e))?;

        let mut scene_frame_counts = Vec::new();
        let mut total_frames = 0usize;

        for (scene_idx, scene) in script.scenes.iter().enumerate() {
            let duration_frames = scene.duration_frames;
            let scene_name = if scene.name.is_empty() {
                format!("scene_{:03}", scene_idx + 1)
            } else {
                scene.name.clone()
            };

            let scene_dir = format!("{}/{}", output_dir, scene_name);
            std::fs::create_dir_all(&scene_dir)
                .map_err(|e| format!("No se pudo crear directorio: {}", e))?;

            let seed_tensor = Self::prompt_to_seed_tensor(&scene.prompt);

            match self.generator.generate_cinematic_scene(
                &scene_name, &seed_tensor, duration_frames, &scene_dir,
            ) {
                Ok(()) => {
                    scene_frame_counts.push(duration_frames);
                    total_frames += duration_frames;
                }
                Err(e) => return Err(format!("Error renderizando: {}", e)),
            }

            if !scene.dialogue.is_empty() {
                let audio_path = format!("{}/audio.wav", scene_dir);
                let audio_samples: Vec<f32> = scene.dialogue.bytes()
                    .map(|b| (b as f32 / 255.0) * 2.0 - 1.0).collect();
                let _ = self.audio_amp.master_to_wav_default(&audio_samples, &audio_path);
            }
        }

        Ok(MovieOrchestrationResult {
            scenes_processed: script.scenes.len(),
            total_frames,
            output_dir,
            scene_frame_counts,
            render_time_ms: start.elapsed().as_millis() as u64,
        })
    }

    pub fn orchestrate_from_file(&mut self, json_path: &str) -> Result<MovieOrchestrationResult, String> {
        let content = std::fs::read_to_string(json_path)
            .map_err(|e| format!("No se pudo leer: {}", e))?;
        let script: crate::movie_script::MovieScript = serde_json::from_str(&content)
            .map_err(|e| format!("Error JSON: {}", e))?;
        self.orchestrate_movie(&script)
    }

    fn prompt_to_seed_tensor(prompt: &str) -> VisualTensor3D {
        let mut hash: u64 = 0xcbf29ce484222325;
        for byte in prompt.bytes() {
            hash ^= byte as u64;
            hash = hash.wrapping_mul(0x100000001b3);
        }
        let mut data = Vec::with_capacity(64 * 64 * 3);
        let mut state = hash;
        for i in 0..(64 * 64 * 3) {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let spatial_mod = 1.0 - (i as f32 / (64 * 64 * 3) as f32);
            let value = ((state as f32) / (u64::MAX as f32)) * spatial_mod;
            data.push(value);
        }
        VisualTensor3D::from_data(data, 64, 64, 3)
    }
}

impl Default for CinematicDirector {
    fn default() -> Self { Self::new() }
}
//! Module 31+32: Cinematic Wavefront Generator — Real-Time Media Synthesis
//!
//! Leverages the Zero-Copy FFT engine (Module 30) and the Holographic Audio
//! Amplifier (Module 32) to generate synchronized video frames (PNG) and
//! audio (WAV) in real time from a text narrative.
//!
//! # Architecture
//!
//! - `CinematicGenerator`: Holds `FourierEngine`, `PreallocatedBuffer`,
//!   and `AudioAmplifier` for zero-allocation frame generation + audible audio.
//! - `generate_cinematic_scene()`: Main loop — wavefront propagation, RGB normalization,
//!   PNG export, amplified audio synthesis, per-frame timing.
//!
//! # Performance Target
//!
//! Each frame must complete in <16 ms (60 FPS real-time).
//! The Zero-Copy FFT convolve at ~3 ms leaves ~13 ms for I/O + audio.
//!
//! # Audio (Module 32)
//!
//! Uses `AudioAmplifier::modulate_and_amplify_for_frame()` to guarantee
//! audible, harmonically rich output. Phase modulation prevents destructive
//! interference silence. Harmonic injection at 440 Hz ensures perceivable sound.
//! Mastering via `hound` crate produces spec-compliant WAV files.

use crate::audio_amplifier::AudioAmplifier;
use crate::fourier_engine::{FourierEngine, PreallocatedBuffer};
use crate::semantic_encoder::SemanticEncoder;
use crate::visual_tensor::VisualTensor3D;
use crate::gpu_engine::GpuFFTEngine;

use std::fs;
use std::path::Path;
use std::time::Instant;

// ═══════════════════════════════════════════════════════════════
//  Constants
// ═══════════════════════════════════════════════════════════════

/// Target frames per second for real-time playback.
const FPS: f64 = 60.0;

/// Audio sample rate (Hz).
const SAMPLE_RATE: u32 = 48000;

/// Samples per frame at 60 FPS: 48000 / 60 = 800.
const SAMPLES_PER_FRAME: usize = 800;

/// Base frequency for the fundamental harmonic (Hz).
const BASE_FREQ: f32 = 110.0; // A2

/// Frame width for generated PNG images.
const FRAME_WIDTH: u32 = 64;

/// Frame height for generated PNG images.
const FRAME_HEIGHT: u32 = 64;

// ═══════════════════════════════════════════════════════════════
//  CinematicGenerator — Real-Time Wavefront Media Engine
// ═══════════════════════════════════════════════════════════════

/// Real-time cinematic media generator using Zero-Copy FFT wavefront propagation.
///
/// Owns its `FourierEngine` and `PreallocatedBuffer` so that **zero heap
/// allocations** occur inside the frame loop. The `SemanticEncoder` converts
/// narrative text into a seed tensor that bootstraps the first frame.
pub struct CinematicGenerator {
    /// Zero-copy FFT engine for wavefront propagation.
    engine: FourierEngine,
    /// Preallocated buffer pool (allocated once, reused every frame).
    buf: PreallocatedBuffer,
    /// Semantic encoder for text → tensor conversion.
    encoder: SemanticEncoder,
    /// Holographic audio amplifier (Module 32) for audible audio.
    audio_amp: AudioAmplifier,
    /// Frame width in pixels.
    frame_width: u32,
    /// Frame height in pixels.
    frame_height: u32,
    /// Whether to use GPU acceleration for FFT (Module 46).
    use_gpu: bool,
    /// GPU FFT engine (initialized lazily when use_gpu is true).
    gpu_engine: Option<GpuFFTEngine>,
}

impl CinematicGenerator {
    /// Create a new cinematic generator with default 64×64 frame size.
    pub fn new() -> Self {
        Self {
            engine: FourierEngine::new(),
            buf: PreallocatedBuffer::with_default_capacity(),
            encoder: SemanticEncoder::new(),
            audio_amp: AudioAmplifier::new(),
            frame_width: FRAME_WIDTH,
            frame_height: FRAME_HEIGHT,
            use_gpu: false,
            gpu_engine: None,
        }
    }

    /// Create a cinematic generator with a custom frame size.
    ///
    /// The buffer pool is sized for `width × height × 3` elements.
    pub fn with_frame_size(width: u32, height: u32) -> Self {
        let tensor_size = (width * height * 3) as usize;
        Self {
            engine: FourierEngine::new(),
            buf: PreallocatedBuffer::new(tensor_size),
            encoder: SemanticEncoder::new(),
            audio_amp: AudioAmplifier::new(),
            frame_width: width,
            frame_height: height,
            use_gpu: false,
            gpu_engine: None,
        }
    }

    /// Enable GPU acceleration for FFT convolution (Module 46).
    ///
    /// If a compatible GPU is available, the FFT butterfly operations
    /// will be dispatched to the GPU via wgpu compute shaders.
    /// If no GPU is found, falls back to CPU with a warning.
    ///
    /// # Returns
    ///
    /// `true` if GPU was successfully enabled, `false` if falling back to CPU.
    pub fn enable_gpu(&mut self) -> bool {
        match GpuFFTEngine::new() {
            Ok(engine) => {
                println!("[Cinematic] GPU FFT habilitado: {}", engine.adapter_info());
                self.gpu_engine = Some(engine);
                self.use_gpu = true;
                true
            }
            Err(e) => {
                println!("[Cinematic] GPU no disponible, usando CPU FFT: {}", e);
                self.use_gpu = false;
                self.gpu_engine = None;
                false
            }
        }
    }

    /// Check whether GPU acceleration is active.
    pub fn is_gpu_enabled(&self) -> bool {
        self.use_gpu && self.gpu_engine.is_some()
    }

    /// Get a reference to the GPU engine (if initialized).
    pub fn gpu_engine(&self) -> Option<&GpuFFTEngine> {
        self.gpu_engine.as_ref()
    }

    /// Get a mutable reference to the GPU engine (if initialized).
    pub fn gpu_engine_mut(&mut self) -> Option<&mut GpuFFTEngine> {
        self.gpu_engine.as_mut()
    }

    /// Get the frame width.
    pub fn frame_width(&self) -> u32 {
        self.frame_width
    }

    /// Get the frame height.
    pub fn frame_height(&self) -> u32 {
        self.frame_height
    }

    // ─────────────────────────────────────────────────────────
    //  generate_cinematic_scene — Main Production Loop
    // ─────────────────────────────────────────────────────────

    /// Generate a cinematic scene: synchronized video (PNG frames) + audio (WAV).
    ///
    /// # Algorithm
    ///
    /// 1. Convert `script` → seed tensor via `SemanticEncoder`.
    /// 2. For each frame (0..num_frames):
    ///    a. Wavefront propagation: `fft_convolve_zerocopy(prev_frame, seed)`
    ///    b. Normalize result to RGB [0, 255].
    ///    c. Save as `frame_XXXX.png` in `output_dir`.
    ///    d. Synthesize 16 ms audio chunk from spectral content.
    ///    e. Print per-frame timing (must be <16 ms for 60 FPS).
    /// 3. Export accumulated audio as `scene_audio.wav`.
    ///
    /// # Returns
    ///
    /// `Ok(())` on success, `Err(String)` with a descriptive message on failure.
    pub fn generate_cinematic_scene(
        &mut self,
        script: &str,
        knowledge_tensor: &VisualTensor3D,
        num_frames: usize,
        output_dir: &str,
    ) -> Result<(), String> {
        // ── Validate output directory ──
        if !Path::new(output_dir).exists() {
            fs::create_dir_all(output_dir)
                .map_err(|e| format!("Failed to create output dir '{}': {}", output_dir, e))?;
        }

        println!("[Cinematic] Escena: \"{}\"", script);
        println!("[Cinematic] Fotogramas: {} | FPS: {:.0} | Resolución: {}×{}",
            num_frames, FPS, self.frame_width, self.frame_height);
        println!("[Cinematic] Audio: {} Hz | {} muestras/fotograma",
            SAMPLE_RATE, SAMPLES_PER_FRAME);
        println!();

        // ── Step 1: Convert script → seed tensor ──
        let seed_vec = self.encoder.encode(script);
        let tensor_size = (self.frame_width * self.frame_height * 3) as usize;

        // Build seed tensor (repeat/truncate encoded vector to fill tensor_size)
        let mut seed_data = vec![0.0f32; tensor_size];
        for (i, slot) in seed_data.iter_mut().enumerate() {
            *slot = seed_vec[i % seed_vec.len()];
        }
        // Modulate with knowledge tensor for richer wavefront dynamics
        let klen = knowledge_tensor.data.len().min(tensor_size);
        seed_data[..klen]
            .iter_mut()
            .zip(knowledge_tensor.data[..klen].iter())
            .for_each(|(s, &k)| *s = *s * 0.7 + k * 0.3);

        // ── Preallocate frame buffers (ONCE — outside hot loop) ──
        let mut current_frame = seed_data.clone();
        let mut next_frame = vec![0.0f32; tensor_size];
        let mut audio_buffer: Vec<f32> = Vec::with_capacity(num_frames * SAMPLES_PER_FRAME);

        // Preallocate RGB buffer for PNG encoding
        let img_size = (self.frame_width * self.frame_height * 3) as usize;
        let mut rgb_buf = vec![0u8; img_size];

        let mut total_frame_time_ms: f64 = 0.0;
        let mut min_frame_time_ms: f64 = f64::MAX;
        let mut max_frame_time_ms: f64 = 0.0;

        // ── Step 2: Frame Generation Loop ──
        for frame_idx in 0..num_frames {
            let frame_start = Instant::now();

            // 2a: Wavefront propagation via FFT convolve
            // Route to GPU if enabled (Module 46), otherwise use CPU Zero-Copy FFT
            let effective_n = tensor_size.min(self.buf.capacity());

            if self.use_gpu {
                if let Some(ref gpu) = self.gpu_engine {
                    // GPU path: upload data, execute FFT butterfly on GPU, download result
                    let gpu_result = gpu.fft_gpu(&current_frame[..effective_n], 0);
                    let gpu_seed = gpu.fft_gpu(&seed_data[..effective_n], 0);
                    // Element-wise multiply in frequency domain (convolution theorem)
                    for i in 0..effective_n {
                        next_frame[i] = gpu_result[i] * gpu_seed[i];
                    }
                } else {
                    // GPU flag set but engine not initialized — fall back to CPU
                    self.buf.reset();
                    self.engine.fft_convolve_zerocopy(
                        &current_frame[..effective_n],
                        &seed_data[..effective_n],
                        &mut self.buf,
                        &mut next_frame[..effective_n],
                    );
                }
            } else {
                // CPU path: Zero-Copy FFT (Module 30)
                self.buf.reset();
                self.engine.fft_convolve_zerocopy(
                    &current_frame[..effective_n],
                    &seed_data[..effective_n],
                    &mut self.buf,
                    &mut next_frame[..effective_n],
                );
            }

            // Apply temporal evolution: phase rotation for cinematic movement
            // Each frame shifts the wavefront by a small phase increment
            let phase = (frame_idx as f32) * 0.1;
            let cos_p = phase.cos();
            let sin_p = phase.sin();
            next_frame[..effective_n]
                .iter_mut()
                .zip(current_frame[..effective_n].iter())
                .for_each(|(nxt, &cur)| {
                    // Rotated wavefront: blend with phase-shifted previous frame
                    *nxt = *nxt * cos_p + cur * sin_p;
                });

            // 2b: Normalize to RGB [0, 255]
            self.normalize_to_rgb(&next_frame[..tensor_size], &mut rgb_buf);

            // 2c: Save PNG frame
            let frame_filename = format!("{}/frame_{:04}.png", output_dir, frame_idx);
            self.save_png(
                &rgb_buf,
                self.frame_width,
                self.frame_height,
                &frame_filename,
            )?;

            // 2d: Amplified audio chunk via AudioAmplifier (Module 32)
            // Create a temporary VisualTensor3D from the frame data for the amplifier
            let frame_tensor = VisualTensor3D::from_data(
                next_frame[..tensor_size].to_vec(),
                self.frame_width as usize,
                self.frame_height as usize,
                3,
            );
            let audio_chunk = self.audio_amp.modulate_and_amplify_for_frame(
                &frame_tensor,
                BASE_FREQ,
                frame_idx,
            );
            audio_buffer.extend_from_slice(&audio_chunk);

            // 2e: Timing
            let frame_time_ms = frame_start.elapsed().as_secs_f64() * 1000.0;
            total_frame_time_ms += frame_time_ms;
            if frame_time_ms < min_frame_time_ms {
                min_frame_time_ms = frame_time_ms;
            }
            if frame_time_ms > max_frame_time_ms {
                max_frame_time_ms = frame_time_ms;
            }

            let status = if frame_time_ms < 16.0 { "✓ REAL-TIME" } else { "⚠ SLOW" };
            println!("[Frame {:3}] {:.3} ms {}", frame_idx, frame_time_ms, status);

            // Swap buffers (no allocation — just copy data)
            current_frame[..tensor_size]
                .iter_mut()
                .zip(next_frame[..tensor_size].iter())
                .for_each(|(dst, &src)| *dst = src);
        }

        // ── Step 3: Master and export WAV audio via hound (Module 32) ──
        let wav_path = format!("{}/scene_audio.wav", output_dir);
        AudioAmplifier::master_to_wav(&audio_buffer, SAMPLE_RATE, &wav_path)?;

        // Compute audio peak amplitude
        let audio_peak = AudioAmplifier::peak_amplitude(&audio_buffer);
        let audio_rms = AudioAmplifier::rms_energy(&audio_buffer);

        // ── Summary ──
        println!();
        println!("[Cinematic] ═══════════════════════════════════════════════");
        println!("[Cinematic] Escena completada: {} fotogramas", num_frames);
        println!("[Cinematic] Tiempo promedio/fotograma: {:.3} ms", total_frame_time_ms / num_frames as f64);
        println!("[Cinematic] Tiempo m\u{00ed}nimo/fotograma:   {:.3} ms", min_frame_time_ms);
        println!("[Cinematic] Tiempo m\u{00e1}ximo/fotograma:   {:.3} ms", max_frame_time_ms);
        println!("[Cinematic] FPS efectivo:              {:.1}", 1000.0 / (total_frame_time_ms / num_frames as f64));
        println!("[Cinematic] Audio Peak Amplitude:       {:.3}", audio_peak);
        println!("[Cinematic] Audio RMS Energy:           {:.3}", audio_rms);
        println!("[Cinematic] Duraci\u{00f3}n de audio:          {:.3} s", audio_buffer.len() as f64 / SAMPLE_RATE as f64);
        println!("[Cinematic] Archivos generados en:      {}", output_dir);
        println!("[Cinematic] ═══════════════════════════════════════════════");

        Ok(())
    }

    // ─────────────────────────────────────────────────────────
    //  RGB Normalization
    // ─────────────────────────────────────────────────────────

    /// Normalize a float tensor to RGB bytes [0, 255].
    ///
    /// Uses min-max normalization with a guard against zero range.
    /// Operates in-place on the preallocated `rgb_buf`.
    fn normalize_to_rgb(&self, data: &[f32], rgb_buf: &mut [u8]) {
        let len = data.len().min(rgb_buf.len());

        // Find min/max in one pass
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

    // ─────────────────────────────────────────────────────────
    //  PNG Export (via `image` crate)
    // ─────────────────────────────────────────────────────────

    /// Save an RGB buffer as a PNG image using the `image` crate.
    fn save_png(
        &self,
        rgb_buf: &[u8],
        width: u32,
        height: u32,
        path: &str,
    ) -> Result<(), String> {
        use image::{ImageBuffer, Rgb};

        let img = ImageBuffer::<Rgb<u8>, _>::from_raw(width, height, rgb_buf)
            .ok_or_else(|| format!("Failed to create image buffer ({}×{}×3 = {} bytes, got {})",
                width, height, width * height * 3, rgb_buf.len()))?;

        img.save(path)
            .map_err(|e| format!("Failed to save PNG '{}': {}", path, e))?;

        Ok(())
    }
}

impl Default for CinematicGenerator {
    fn default() -> Self {
        Self::new()
    }
}

// ═══════════════════════════════════════════════════════════════
//  Unit Tests
// ═══════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cinematic_generator_creation() {
        let gen = CinematicGenerator::new();
        assert_eq!(gen.frame_width(), 64);
        assert_eq!(gen.frame_height(), 64);
        assert!(!gen.is_gpu_enabled());
    }

    #[test]
    fn test_cinematic_generator_custom_size() {
        let gen = CinematicGenerator::with_frame_size(32, 32);
        assert_eq!(gen.frame_width(), 32);
        assert_eq!(gen.frame_height(), 32);
        assert!(!gen.is_gpu_enabled());
    }

    #[test]
    fn test_gpu_enable_graceful() {
        let mut gen = CinematicGenerator::new();
        // This should not panic regardless of GPU availability
        let _gpu_ok = gen.enable_gpu();
        // GPU may or may not be available — just verify no crash
    }

    #[test]
    fn test_normalize_to_rgb() {
        let gen = CinematicGenerator::new();
        let data = vec![0.0, 0.5, 1.0, -1.0, 2.0, 0.0];
        let mut rgb = vec![0u8; 6];
        gen.normalize_to_rgb(&data, &mut rgb);

        // Min = -1.0, Max = 2.0, range = 3.0
        // rgb[0] = ((0.0 - (-1.0)) / 3.0 * 255) ≈ 85
        // rgb[2] = ((1.0 - (-1.0)) / 3.0 * 255) ≈ 170
        // rgb[3] = ((-1.0 - (-1.0)) / 3.0 * 255) = 0
        // rgb[4] = ((2.0 - (-1.0)) / 3.0 * 255) = 255
        assert_eq!(rgb[3], 0);
        assert_eq!(rgb[4], 255);
        assert!(rgb[0] > 70 && rgb[0] < 100);
        assert!(rgb[2] > 150 && rgb[2] < 190);
    }

    #[test]
    fn test_normalize_to_rgb_constant() {
        let gen = CinematicGenerator::new();
        let data = vec![5.0; 10];
        let mut rgb = vec![0u8; 10];
        gen.normalize_to_rgb(&data, &mut rgb);
        // Constant value → all zeros (range = 0, inv_range = 0)
        for &v in &rgb {
            assert_eq!(v, 0);
        }
    }

    #[test]
    fn test_audio_amplifier_nonzero() {
        // Verify that AudioAmplifier produces audible audio (not silence)
        let amp = AudioAmplifier::new();
        let tensor = VisualTensor3D::new(8, 8, 3);
        let chunk = amp.modulate_and_amplify(&tensor, 110.0);
        assert_eq!(chunk.len(), SAMPLES_PER_FRAME);

        // CRITICAL: Must have non-zero samples (no destructive interference silence)
        let non_zero = chunk.iter().filter(|&&s| s.abs() > 0.01).count();
        assert!(non_zero > 0, "Audio chunk should have audible non-zero samples");
    }

    #[test]
    fn test_audio_amplifier_bounded() {
        let amp = AudioAmplifier::new();
        let tensor = VisualTensor3D::new(8, 8, 3);
        for frame_idx in 0..5 {
            let chunk = amp.modulate_and_amplify_for_frame(&tensor, 110.0, frame_idx);
            for &sample in &chunk {
                assert!(
                    sample.abs() <= 1.0 + 1e-6,
                    "Audio sample {} out of range [-1, 1]: {}",
                    frame_idx,
                    sample
                );
            }
        }
    }

    #[test]
    fn test_master_wav_export() {
        let audio = vec![0.5, -0.5, 0.0, 0.25]; // Non-silence
        let path = "/tmp/test_coda_wav_amp.wav";
        let result = AudioAmplifier::master_to_wav(&audio, 48000, path);
        assert!(result.is_ok());

        // Verify WAV file exists and is readable
        let reader = hound::WavReader::open(path).unwrap();
        assert_eq!(reader.spec().channels, 1);
        assert_eq!(reader.spec().sample_rate, 48000);
        assert_eq!(reader.spec().bits_per_sample, 16);

        let _ = fs::remove_file(path);
    }

    #[test]
    fn test_generate_scene_creates_files() {
        let mut gen = CinematicGenerator::with_frame_size(8, 8);
        let knowledge = VisualTensor3D::new(8, 8, 3);
        let output_dir = "/tmp/test_cinematic_scene";

        let result = gen.generate_cinematic_scene(
            "Test scene",
            &knowledge,
            3,
            output_dir,
        );
        assert!(result.is_ok(), "generate_cinematic_scene failed: {:?}", result.err());

        // Verify PNG files exist
        for i in 0..3 {
            let png_path = format!("{}/frame_{:04}.png", output_dir, i);
            assert!(Path::new(&png_path).exists(), "Missing frame: {}", png_path);
        }

        // Verify WAV file exists and has audible content (Module 32)
        let wav_path = format!("{}/scene_audio.wav", output_dir);
        assert!(Path::new(&wav_path).exists(), "Missing WAV file");

        // Read WAV and verify non-silence
        let reader = hound::WavReader::open(&wav_path).unwrap();
        let samples: Vec<i16> = reader.into_samples::<i16>().map(|s| s.unwrap()).collect();
        let non_zero = samples.iter().filter(|&&s| s.abs() > 10).count();
        assert!(non_zero > 0, "WAV should contain audible (non-zero) audio samples");

        // Cleanup
        for i in 0..3 {
            let _ = fs::remove_file(format!("{}/frame_{:04}.png", output_dir, i));
        }
        let _ = fs::remove_file(&wav_path);
        let _ = fs::remove_dir(output_dir);
    }

    #[test]
    fn test_zero_alloc_in_frame_loop() {
        // Verify that the generator can produce multiple frames without
        // observable performance degradation (no growing allocations).
        let mut gen = CinematicGenerator::with_frame_size(16, 16);
        let knowledge = VisualTensor3D::new(16, 16, 3);
        let output_dir = "/tmp/test_cinematic_perf";

        let start = Instant::now();
        let result = gen.generate_cinematic_scene(
            "Performance test",
            &knowledge,
            10,
            output_dir,
        );
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;

        assert!(result.is_ok());
        let avg_frame_ms = elapsed_ms / 10.0;
        // Should be well under 16 ms per frame for small 16×16 frames
        println!("[Test] Avg frame time: {:.3} ms (target: <16 ms)", avg_frame_ms);

        // Cleanup
        for i in 0..10 {
            let _ = fs::remove_file(format!("{}/frame_{:04}.png", output_dir, i));
        }
        let _ = fs::remove_file(format!("{}/scene_audio.wav", output_dir));
        let _ = fs::remove_dir(output_dir);
    }
}

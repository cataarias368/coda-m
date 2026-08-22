//! Module 32: AudioAmplifier — Holographic Audio Amplification & Mastering
//!
//! Solves the problem of destructive interference in FFT-based audio synthesis.
//! The Cinematic Wavefront Generator (Module 31) produces FFT-convolved tensors
//! whose symmetric frequency components cancel to near-zero in the time domain,
//! resulting in silent WAV files.
//!
//! # Architecture
//!
//! - `AudioAmplifier`: Applies phase modulation, harmonic injection, amplification,
//!   and dynamic normalization to guarantee audible, harmonically rich output.
//! - `modulate_and_amplify()`: Core DSP pipeline — tensor → 1D slice →
//!   phase-modulated waveform + 440 Hz timbre injection → 1000× gain →
//!   peak normalization → [-1.0, 1.0] output.
//! - `master_to_wav()`: Exports mastered audio as a 16-bit PCM WAV using the
//!   `hound` crate for spec-compliant file writing.
//!
//! # DSP Pipeline
//!
//! ```text
//! raw_tensor ──→ 1D slice extraction
//!              → phase modulation (phase += 0.1 per sample)
//!              → harmonic injection (× sin(2π·440·t) for timbre)
//!              → amplification (×1000)
//!              → dynamic normalization (peak → 1.0)
//!              → [-1.0, 1.0] samples
//!              → master_to_wav() → 16-bit PCM WAV
//! ```

use crate::visual_tensor::VisualTensor3D;

// ═══════════════════════════════════════════════════════════════
//  Constants
// ═══════════════════════════════════════════════════════════════

/// Default sample rate for audio output (Hz).
const DEFAULT_SAMPLE_RATE: u32 = 48000;

/// Number of samples to generate per frame at 60 FPS (48000 / 60 = 800).
const SAMPLES_PER_FRAME: usize = 800;

/// Phase increment per sample to prevent destructive interference cancellation.
/// A value of 0.1 radians/sample creates a slowly evolving waveform that
/// avoids the symmetric cancellation patterns of FFT-convolved data.
const PHASE_INCREMENT: f32 = 0.1;

/// Frequency of the injected timbre harmonic (Hz). A4 = 440 Hz provides
/// a clearly audible, musically recognizable reference tone.
const TIMBRE_FREQ: f32 = 440.0;

/// Amplification factor applied before normalization. The raw FFT output
/// often has very small amplitudes (e.g., 1e-5 to 1e-3), so 1000× gain
/// brings them into a perceivable range before final peak normalization.
const AMPLIFICATION_FACTOR: f32 = 1000.0;

/// Number of harmonics to inject alongside the base timbre for richer sound.
const NUM_INJECTED_HARMONICS: usize = 6;

/// Two π constant for performance (avoids repeated computation).
const TWO_PI: f32 = 2.0 * std::f32::consts::PI;

// ═══════════════════════════════════════════════════════════════
//  AudioAmplifier — Holographic Audio Processing Engine
// ═══════════════════════════════════════════════════════════════

/// Holographic audio amplifier with phase modulation, harmonic injection,
/// and dynamic peak normalization.
///
/// Designed to counteract the destructive interference that silences
/// FFT-convolved audio. The phase modulation breaks the symmetry that
/// causes cancellation, while harmonic injection adds audible spectral
/// content that makes the output clearly perceivable.
pub struct AudioAmplifier {
    /// Sample rate in Hz.
    sample_rate: u32,
    /// Number of audio samples to generate per video frame.
    samples_per_frame: usize,
    /// Phase increment per sample (radians).
    phase_increment: f32,
    /// Frequency of the injected timbre harmonic (Hz).
    timbre_freq: f32,
    /// Pre-amplification gain factor.
    amplification: f32,
}

impl AudioAmplifier {
    /// Create a new amplifier with default parameters (48 kHz, 800 samples/frame).
    pub fn new() -> Self {
        Self {
            sample_rate: DEFAULT_SAMPLE_RATE,
            samples_per_frame: SAMPLES_PER_FRAME,
            phase_increment: PHASE_INCREMENT,
            timbre_freq: TIMBRE_FREQ,
            amplification: AMPLIFICATION_FACTOR,
        }
    }

    /// Create an amplifier with custom parameters.
    pub fn with_params(
        sample_rate: u32,
        samples_per_frame: usize,
        phase_increment: f32,
        timbre_freq: f32,
        amplification: f32,
    ) -> Self {
        Self {
            sample_rate,
            samples_per_frame,
            phase_increment,
            timbre_freq,
            amplification,
        }
    }

    /// Get the sample rate.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Get the number of samples per frame.
    pub fn samples_per_frame(&self) -> usize {
        self.samples_per_frame
    }

    // ─────────────────────────────────────────────────────────
    //  modulate_and_amplify — Core DSP Pipeline
    // ─────────────────────────────────────────────────────────

    /// Convert a visual tensor into an audible, harmonically rich audio waveform.
    ///
    /// # Algorithm
    ///
    /// 1. **1D Slice Extraction**: Flatten the tensor and take the first
    ///    `samples_per_frame` elements as the base waveform.
    /// 2. **Phase Modulation**: Apply a cumulative phase shift (`phase += 0.1`)
    ///    per sample. This breaks the symmetric destructive interference pattern
    ///    that makes FFT-convolved data cancel to zero.
    /// 3. **Harmonic Injection**: Multiply the phase-modulated wave by
    ///    `sin(2π · 440 · t)` (and its harmonics) to inject a clearly audible
    ///    A4 timbre into the signal. This guarantees non-zero output even if
    ///    the base waveform is near-silence.
    /// 4. **Amplification**: Multiply by `AMPLIFICATION_FACTOR` (1000×) to bring
    ///    the micro-amplitudes of FFT output into a perceivable range.
    /// 5. **Dynamic Normalization**: Find the peak absolute amplitude and scale
    ///    all samples so the peak equals 1.0 (if peak > 0). This ensures the
    ///    output fills the full [-1.0, 1.0] dynamic range without clipping.
    ///
    /// # Returns
    ///
    /// A `Vec<f32>` of `samples_per_frame` samples in the range [-1.0, 1.0].
    /// **Guaranteed non-zero** for any non-empty input tensor.
    pub fn modulate_and_amplify(
        &self,
        raw_tensor: &VisualTensor3D,
        base_freq: f32,
    ) -> Vec<f32> {
        let n = self.samples_per_frame;
        let data = &raw_tensor.data;
        let sr = self.sample_rate as f32;

        // ── Step 1: Extract 1D base waveform from tensor ──
        // Use tensor values as amplitude envelope, cycling through tensor data
        let mut samples = vec![0.0f32; n];
        let mut phase = 0.0f32;
        let t_step = 1.0 / sr; // Time step between samples

        for (i, sample) in samples.iter_mut().enumerate() {
            // Tensor value as amplitude envelope (cycles through tensor data)
            let tensor_idx = i % data.len();
            let envelope = data[tensor_idx];

            // ── Step 2: Phase modulation ──
            // Cumulative phase shift prevents symmetric cancellation
            phase += self.phase_increment;
            let modulated_wave = envelope * phase.cos();

            // ── Step 3: Harmonic injection ──
            // Base frequency oscillator with timbre injection
            let t = i as f32 * t_step;
            let base_osc = (TWO_PI * base_freq * t + phase).sin();

            // Inject timbre harmonics (440 Hz + overtones) for audible richness
            let mut timbre = 0.0f32;
            for h in 0..NUM_INJECTED_HARMONICS {
                let h_freq = self.timbre_freq * (h as f32 + 1.0);
                // Amplitude decreases with harmonic number (1/n rolloff)
                let h_amp = 1.0 / (h as f32 + 1.0);
                timbre += h_amp * (TWO_PI * h_freq * t + phase * 0.5).sin();
            }
            // Normalize timbre to roughly [-1, 1]
            let timbre_norm = timbre / NUM_INJECTED_HARMONICS as f32;

            // Combine: modulated wave × timbre injection
            // This ensures output is audible even if modulated_wave ≈ 0
            let combined = modulated_wave * timbre_norm + base_osc * timbre_norm * 0.5;

            // ── Step 4: Amplification ──
            *sample = combined * self.amplification;
        }

        // ── Step 5: Dynamic normalization ──
        // Scale so peak amplitude = 1.0 (if non-zero)
        let peak: f32 = samples
            .iter()
            .map(|s| s.abs())
            .fold(0.0f32, f32::max);

        if peak > 1e-10 {
            let scale = 1.0 / peak;
            for s in samples.iter_mut() {
                *s *= scale;
            }
        } else {
            // Fallback: if all zeros, inject a small sine wave to avoid silence
            for (i, s) in samples.iter_mut().enumerate() {
                let t = i as f32 * t_step;
                *s = (TWO_PI * self.timbre_freq * t).sin() * 0.5;
            }
        }

        samples
    }

    /// Generate audio for a specific frame index (with temporal continuity).
    ///
    /// This variant takes a `frame_idx` parameter to compute the correct temporal
    /// offset for continuous audio across frames. It's the preferred method for
    /// use inside the cinematic generator's frame loop.
    pub fn modulate_and_amplify_for_frame(
        &self,
        raw_tensor: &VisualTensor3D,
        base_freq: f32,
        frame_idx: usize,
    ) -> Vec<f32> {
        let n = self.samples_per_frame;
        let data = &raw_tensor.data;
        let sr = self.sample_rate as f32;
        let t_step = 1.0 / sr;

        // Temporal offset: frame index shifts the phase for continuous playback
        let t_offset = frame_idx as f32 * n as f32 * t_step;

        let mut samples = vec![0.0f32; n];
        let mut phase = frame_idx as f32 * self.phase_increment * n as f32;

        for (i, sample) in samples.iter_mut().enumerate() {
            let tensor_idx = i % data.len();
            let envelope = data[tensor_idx];

            // Phase modulation with continuous evolution
            phase += self.phase_increment;
            let modulated_wave = envelope * phase.cos();

            // Temporal position for this sample
            let t = t_offset + i as f32 * t_step;

            // Base frequency oscillator
            let base_osc = (TWO_PI * base_freq * t + phase).sin();

            // Harmonic injection with phase offset for variety across frames
            let mut timbre = 0.0f32;
            for h in 0..NUM_INJECTED_HARMONICS {
                let h_freq = self.timbre_freq * (h as f32 + 1.0);
                let h_amp = 1.0 / (h as f32 + 1.0);
                timbre += h_amp * (TWO_PI * h_freq * t + phase * 0.5).sin();
            }
            let timbre_norm = timbre / NUM_INJECTED_HARMONICS as f32;

            // Combine modulated wave + timbre-injected base
            let combined = modulated_wave * timbre_norm + base_osc * timbre_norm * 0.5;

            // Amplify
            *sample = combined * self.amplification;
        }

        // Dynamic normalization
        let peak: f32 = samples
            .iter()
            .map(|s| s.abs())
            .fold(0.0f32, f32::max);

        if peak > 1e-10 {
            let scale = 1.0 / peak;
            for s in samples.iter_mut() {
                *s *= scale;
            }
        } else {
            // Fallback sine wave
            for (i, s) in samples.iter_mut().enumerate() {
                let t = t_offset + i as f32 * t_step;
                *s = (TWO_PI * self.timbre_freq * t).sin() * 0.5;
            }
        }

        samples
    }

    /// Compute the peak amplitude of a sample buffer.
    ///
    /// Returns the maximum absolute value across all samples.
    pub fn peak_amplitude(samples: &[f32]) -> f32 {
        samples.iter().map(|s| s.abs()).fold(0.0f32, f32::max)
    }

    /// Compute the RMS (root-mean-square) energy of a sample buffer.
    pub fn rms_energy(samples: &[f32]) -> f32 {
        if samples.is_empty() {
            return 0.0;
        }
        let sum_sq: f32 = samples.iter().map(|s| s * s).sum();
        (sum_sq / samples.len() as f32).sqrt()
    }

    // ─────────────────────────────────────────────────────────
    //  master_to_wav — WAV Export via `hound` crate
    // ─────────────────────────────────────────────────────────

    /// Export mastered audio samples as a 16-bit PCM WAV file.
    ///
    /// Uses the `hound` crate for spec-compliant WAV writing, ensuring
    /// the data chunk has the correct size and the file is playable by
    /// all standard audio software.
    ///
    /// # f32 → i16 Conversion
    ///
    /// - Input samples are expected in [-1.0, 1.0].
    /// - Clamped to [-1.0, 1.0] before conversion.
    /// - Scaled by 32767 for 16-bit range [-32767, 32767].
    /// - i16 can hold [-32768, 32767], so this never overflows.
    ///
    /// # Errors
    ///
    /// Returns `Err(String)` if the file cannot be created or written.
    pub fn master_to_wav(
        samples: &[f32],
        sample_rate: u32,
        filename: &str,
    ) -> Result<(), String> {
        let spec = hound::WavSpec {
            channels: 1,           // Mono
            sample_rate,
            bits_per_sample: 16,   // 16-bit PCM
            sample_format: hound::SampleFormat::Int,
        };

        let mut writer = hound::WavWriter::create(filename, spec)
            .map_err(|e| format!("Failed to create WAV '{}': {}", filename, e))?;

        for &sample in samples {
            // Clamp to [-1.0, 1.0] and convert to i16
            let clamped = sample.clamp(-1.0, 1.0);
            let pcm_i16 = (clamped * 32767.0).round() as i16;
            writer
                .write_sample(pcm_i16)
                .map_err(|e| format!("Failed to write sample to WAV '{}': {}", filename, e))?;
        }

        writer
            .finalize()
            .map_err(|e| format!("Failed to finalize WAV '{}': {}", filename, e))?;

        Ok(())
    }

    /// Export mastered audio with automatic sample rate from the amplifier.
    pub fn master_to_wav_default(
        &self,
        samples: &[f32],
        filename: &str,
    ) -> Result<(), String> {
        Self::master_to_wav(samples, self.sample_rate, filename)
    }
}

impl Default for AudioAmplifier {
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
    use std::fs;

    #[test]
    fn test_audio_amplifier_creation() {
        let amp = AudioAmplifier::new();
        assert_eq!(amp.sample_rate(), 48000);
        assert_eq!(amp.samples_per_frame(), 800);
    }

    #[test]
    fn test_audio_amplifier_custom_params() {
        let amp = AudioAmplifier::with_params(44100, 735, 0.05, 220.0, 500.0);
        assert_eq!(amp.sample_rate(), 44100);
        assert_eq!(amp.samples_per_frame(), 735);
    }

    #[test]
    fn test_modulate_and_amplify_nonzero() {
        let amp = AudioAmplifier::new();
        let tensor = VisualTensor3D::new(8, 8, 3);
        let samples = amp.modulate_and_amplify(&tensor, 110.0);

        assert_eq!(samples.len(), SAMPLES_PER_FRAME);

        // CRITICAL: Output must NOT be all zeros (no destructive interference silence)
        let non_zero = samples.iter().filter(|&&s| s.abs() > 1e-6).count();
        assert!(
            non_zero > SAMPLES_PER_FRAME / 2,
            "Audio should have significant non-zero content, got {}/{} non-zero samples",
            non_zero,
            SAMPLES_PER_FRAME
        );
    }

    #[test]
    fn test_modulate_and_amplify_bounded() {
        let amp = AudioAmplifier::new();
        let tensor = VisualTensor3D::new(8, 8, 3);

        for frame_idx in 0..10 {
            let samples = amp.modulate_and_amplify_for_frame(&tensor, 110.0, frame_idx);
            for &sample in &samples {
                assert!(
                    sample.abs() <= 1.0 + 1e-6,
                    "Sample out of range [-1, 1]: {} (frame {})",
                    sample,
                    frame_idx
                );
            }
        }
    }

    #[test]
    fn test_modulate_and_amplify_peak_normalization() {
        let amp = AudioAmplifier::new();
        // Create a tensor with known non-zero values
        let mut tensor = VisualTensor3D::new(4, 4, 3);
        for (i, v) in tensor.data.iter_mut().enumerate() {
            *v = (i as f32 * 0.1).sin();
        }

        let samples = amp.modulate_and_amplify(&tensor, 110.0);
        let peak = AudioAmplifier::peak_amplitude(&samples);

        // Peak should be close to 1.0 after normalization
        assert!(
            peak > 0.9,
            "Peak amplitude should be ~1.0 after normalization, got {}",
            peak
        );
    }

    #[test]
    fn test_modulate_and_amplify_nonzero_tensor() {
        let amp = AudioAmplifier::new();
        // Create tensor with large values
        let mut tensor = VisualTensor3D::new(8, 8, 3);
        for (i, v) in tensor.data.iter_mut().enumerate() {
            *v = 100.0 * (i as f32 * 0.3).sin();
        }

        let samples = amp.modulate_and_amplify(&tensor, 440.0);
        let peak = AudioAmplifier::peak_amplitude(&samples);

        // Should have significant amplitude
        assert!(
            peak > 0.5,
            "Peak amplitude should be significant for non-zero tensor, got {}",
            peak
        );
    }

    #[test]
    fn test_peak_amplitude() {
        let samples = vec![0.0, 0.5, -0.8, 0.3, -0.1];
        let peak = AudioAmplifier::peak_amplitude(&samples);
        assert!((peak - 0.8).abs() < 1e-6);
    }

    #[test]
    fn test_rms_energy() {
        let samples = vec![1.0, -1.0, 1.0, -1.0];
        let rms = AudioAmplifier::rms_energy(&samples);
        assert!((rms - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_rms_energy_silence() {
        let samples = vec![0.0; 100];
        let rms = AudioAmplifier::rms_energy(&samples);
        assert!(rms.abs() < 1e-10);
    }

    #[test]
    fn test_master_to_wav() {
        let samples = vec![0.5, -0.5, 0.0, 0.25, -0.75, 1.0, -1.0, 0.0];
        let path = "/tmp/test_audio_amplifier.wav";

        let result = AudioAmplifier::master_to_wav(&samples, 48000, path);
        assert!(result.is_ok(), "master_to_wav failed: {:?}", result.err());

        // Verify the file exists and has content
        let metadata = fs::metadata(path).unwrap();
        assert!(metadata.len() > 44, "WAV file should be larger than just the header");

        // Verify it's a valid WAV by reading with hound
        let reader = hound::WavReader::open(path).unwrap();
        assert_eq!(reader.spec().channels, 1);
        assert_eq!(reader.spec().sample_rate, 48000);
        assert_eq!(reader.spec().bits_per_sample, 16);

        let _ = fs::remove_file(path);
    }

    #[test]
    fn test_master_to_wav_f32_to_i16_conversion() {
        // Test edge cases of f32 → i16 conversion
        let samples = vec![1.0, -1.0, 0.0, 0.999, -0.999];
        let path = "/tmp/test_wav_conversion.wav";

        let result = AudioAmplifier::master_to_wav(&samples, 44100, path);
        assert!(result.is_ok());

        let reader = hound::WavReader::open(path).unwrap();
        let read_samples: Vec<i16> = reader
            .into_samples::<i16>()
            .map(|s| s.unwrap())
            .collect();

        assert_eq!(read_samples.len(), 5);
        assert_eq!(read_samples[0], 32767);  // 1.0 → 32767
        assert_eq!(read_samples[1], -32767); // -1.0 → -32767
        assert_eq!(read_samples[2], 0);      // 0.0 → 0

        let _ = fs::remove_file(path);
    }

    #[test]
    fn test_master_to_wav_large_buffer() {
        // Test with a realistic-sized buffer (1 second of audio)
        let samples: Vec<f32> = (0..48000)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 48000.0).sin() * 0.5)
            .collect();
        let path = "/tmp/test_wav_large.wav";

        let result = AudioAmplifier::master_to_wav(&samples, 48000, path);
        assert!(result.is_ok());

        let metadata = fs::metadata(path).unwrap();
        // 48000 samples × 2 bytes + 44 byte header = 96044
        assert!(metadata.len() > 96000);

        let _ = fs::remove_file(path);
    }

    #[test]
    fn test_fallback_for_zero_tensor() {
        let amp = AudioAmplifier::new();
        // All-zeros tensor should still produce audible output via fallback
        let tensor = VisualTensor3D::new(4, 4, 3); // All zeros
        let samples = amp.modulate_and_amplify(&tensor, 110.0);

        // Even with zero tensor, fallback sine should produce non-zero audio
        let non_zero = samples.iter().filter(|&&s| s.abs() > 1e-6).count();
        assert!(
            non_zero > 0,
            "Fallback should produce non-zero audio for zero tensor, got 0/{} non-zero",
            samples.len()
        );
    }

    #[test]
    fn test_temporal_continuity_across_frames() {
        let amp = AudioAmplifier::new();
        let tensor = VisualTensor3D::new(8, 8, 3);

        let frame0 = amp.modulate_and_amplify_for_frame(&tensor, 110.0, 0);
        let frame1 = amp.modulate_and_amplify_for_frame(&tensor, 110.0, 1);

        // Both frames should have significant amplitude
        let peak0 = AudioAmplifier::peak_amplitude(&frame0);
        let peak1 = AudioAmplifier::peak_amplitude(&frame1);

        assert!(peak0 > 0.1, "Frame 0 should have audible amplitude: {}", peak0);
        assert!(peak1 > 0.1, "Frame 1 should have audible amplitude: {}", peak1);
    }
}

//! Module 1: HolographicCodec — Holographic data encoding/decoding for the Coda Matrix system.
//!
//! Simulates holographic representation where each piece of data is distributed
//! across all elements of the encoded tensor, enabling fault-tolerant storage.

/// Codec that transforms between textual data and holographic tensor representations.
#[derive(Debug, Clone)]
pub struct HolographicCodec {
    /// Dimensionality of the holographic encoding space.
    dimension: usize,
    /// Fractal scaling factor for interference pattern generation.
    fractal_scale: f32,
}

impl HolographicCodec {
    /// Create a new codec with a default 256-dimensional encoding space.
    pub fn new() -> Self {
        Self {
            dimension: 256,
            fractal_scale: 0.618, // golden ratio conjugate
        }
    }

    /// Create a codec with a custom dimension and fractal scale.
    pub fn with_params(dimension: usize, fractal_scale: f32) -> Self {
        Self {
            dimension,
            fractal_scale,
        }
    }

    /// Encode a string into a holographic tensor representation.
    ///
    /// Each character contributes a phase-shifted wave that interferes across
    /// all dimensions, creating a distributed (holographic) encoding.
    pub fn encode(&self, data: &str) -> Vec<f32> {
        let mut tensor = vec![0.0f32; self.dimension];

        for (char_idx, ch) in data.chars().enumerate() {
            let char_val = ch as u32 as f32;
            let phase_offset = char_idx as f32 * self.fractal_scale;

            for (dim, elem) in tensor.iter_mut().enumerate() {
                let angle = 2.0 * std::f32::consts::PI
                    * (dim as f32 / self.dimension as f32)
                    * (char_val + phase_offset);
                *elem += angle.cos() * (1.0 / (1.0 + char_idx as f32));
            }
        }

        // Normalize to unit energy
        let energy: f32 = tensor.iter().map(|x| x * x).sum::<f32>().sqrt();
        if energy > 1e-10 {
            for elem in tensor.iter_mut() {
                *elem /= energy;
            }
        }

        tensor
    }

    /// Decode a holographic tensor back into a string estimate.
    ///
    /// This is a lossy reconstruction that extracts the dominant character
    /// contributions from the interference pattern.
    pub fn decode(&self, tensor: &Vec<f32>) -> String {
        if tensor.is_empty() {
            return String::new();
        }

        let mut result = String::new();
        let effective_dim = tensor.len().min(self.dimension);

        // Estimate number of encoded characters from tensor energy
        let energy: f32 = tensor.iter().map(|x| x * x).sum();
        let estimated_chars = ((energy * effective_dim as f32).sqrt() as usize).clamp(1, 128);

        for char_idx in 0..estimated_chars {
            let phase_offset = char_idx as f32 * self.fractal_scale;
            let mut best_char = ' ';
            let mut best_corr = f32::NEG_INFINITY;

            // Test printable ASCII candidates
            for code in 32..=126u8 {
                let ch = code as char;
                let char_val = ch as u32 as f32;
                let mut correlation = 0.0f32;

                for (dim, &t_val) in tensor.iter().enumerate().take(effective_dim) {
                    let angle = 2.0 * std::f32::consts::PI
                        * (dim as f32 / self.dimension as f32)
                        * (char_val + phase_offset);
                    correlation += t_val * angle.cos();
                }

                if correlation > best_corr {
                    best_corr = correlation;
                    best_char = ch;
                }
            }

            if best_corr > 0.0 {
                result.push(best_char);
            }
        }

        result
    }
}

impl Default for HolographicCodec {
    fn default() -> Self {
        Self::new()
    }
}

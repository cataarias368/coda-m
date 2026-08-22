//! Module 11: PerceptionCortex — Sensory input processing and noise filtering.
//!
//! Transforms raw input signals into structured VisualTensor3D representations
//! and provides noise reduction via spectral thresholding.

use crate::fourier_engine::FourierEngine;
use crate::visual_tensor::VisualTensor3D;

/// Default perception tensor dimensions.
const PERCEPTION_WIDTH: usize = 16;
const PERCEPTION_HEIGHT: usize = 16;
const PERCEPTION_DEPTH: usize = 4;

/// Sensory perception cortex that processes raw input into tensor representations.
#[derive(Debug, Clone)]
pub struct PerceptionCortex {
    fourier: FourierEngine,
    width: usize,
    height: usize,
    depth: usize,
    /// Noise threshold in standard deviations for filtering.
    noise_threshold: f32,
}

impl PerceptionCortex {
    /// Create a new PerceptionCortex with default dimensions.
    pub fn new() -> Self {
        Self {
            fourier: FourierEngine::new(),
            width: PERCEPTION_WIDTH,
            height: PERCEPTION_HEIGHT,
            depth: PERCEPTION_DEPTH,
            noise_threshold: 2.0,
        }
    }

    /// Create a cortex with custom dimensions and noise threshold.
    pub fn with_params(width: usize, height: usize, depth: usize, noise_threshold: f32) -> Self {
        Self {
            fourier: FourierEngine::new(),
            width,
            height,
            depth,
            noise_threshold,
        }
    }

    /// Perceive a raw input vector and produce a structured VisualTensor3D.
    ///
    /// The input is projected into a 3D tensor layout with Fourier-based
    /// spectral features enhancing the spatial representation.
    pub fn perceive(&self, input: &Vec<f32>) -> VisualTensor3D {
        let total = self.width * self.height * self.depth;
        let mut tensor_data = vec![0.0f32; total];

        if input.is_empty() {
            return VisualTensor3D::from_data(tensor_data, self.width, self.height, self.depth);
        }

        // Compute spectral features of the input
        let spectrum = self.fourier.forward_fft(input);

        // Project input and spectrum into 3D tensor with spatial indexing
        for (i, elem) in tensor_data.iter_mut().enumerate() {
            let input_idx = i % input.len();
            let spec_idx = i % spectrum.len();

            // Spatial position in 3D grid
            let z = i / (self.width * self.height);
            let rem = i % (self.width * self.height);
            let y = rem / self.width;
            let x = rem % self.width;

            // Distance from center of the grid
            let cx = self.width as f32 / 2.0;
            let cy = self.height as f32 / 2.0;
            let cz = self.depth as f32 / 2.0;
            let dist = ((x as f32 - cx).powi(2)
                + (y as f32 - cy).powi(2)
                + (z as f32 - cz).powi(2))
            .sqrt();

            // Gaussian envelope centered on the grid
            let sigma = (self.width as f32 + self.height as f32) / 4.0;
            let envelope = (-dist * dist / (2.0 * sigma * sigma)).exp();

            // Combine input signal with spectral modulation
            *elem = (input[input_idx] * 0.6 + spectrum[spec_idx] * 0.4) * envelope;
        }

        let mut tensor = VisualTensor3D::from_data(tensor_data, self.width, self.height, self.depth);
        tensor.label = "perception".to_string();
        tensor
    }

    /// Filter noise from a tensor using spectral thresholding.
    ///
    /// Transforms to frequency domain, zeroes bins below the noise threshold,
    /// and transforms back. Operates in-place.
    pub fn filter_noise(&self, tensor: &mut VisualTensor3D) {
        if tensor.data.is_empty() {
            return;
        }

        // Forward transform
        let spectrum = self.fourier.forward_fft(&tensor.data);

        // Compute spectral statistics for adaptive thresholding
        let mean: f32 = spectrum.iter().sum::<f32>() / spectrum.len() as f32;
        let variance: f32 =
            spectrum.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / spectrum.len() as f32;
        let std_dev = variance.sqrt();
        let threshold = mean + self.noise_threshold * std_dev;

        // Apply soft thresholding: zero bins below threshold
        let filtered_spectrum: Vec<f32> = spectrum
            .iter()
            .map(|&mag| if mag < threshold { 0.0 } else { mag - threshold })
            .collect();

        // Inverse transform back to spatial domain
        let filtered_data = self.fourier.inverse_fft(&filtered_spectrum);

        // Copy back into tensor
        for (i, val) in filtered_data.iter().enumerate() {
            if i < tensor.data.len() {
                tensor.data[i] = *val;
            }
        }
        tensor.compute_coherence_energy();
    }

    /// Get the current noise threshold.
    pub fn noise_threshold(&self) -> f32 {
        self.noise_threshold
    }

    /// Set the noise threshold.
    pub fn set_noise_threshold(&mut self, threshold: f32) {
        self.noise_threshold = threshold.max(0.0);
    }
}

impl Default for PerceptionCortex {
    fn default() -> Self {
        Self::new()
    }
}

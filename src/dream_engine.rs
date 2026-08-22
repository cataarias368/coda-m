/// Module 15: DreamEngine
///
/// Implements a dream/consolidation cycle for the Coda Matrix Visual AI system.
/// The dream engine processes memories (visual tensors) during idle periods,
/// generating novel dream experiences and consolidating them into abstract
/// representations for long-term memory integration.

use crate::visual_tensor::VisualTensor3D;

/// A dream engine that processes visual memories through generative hallucination
/// and consolidation cycles.
///
/// The dream engine operates in two phases:
/// 1. **Dream**: Combines and transforms visual memories into novel dream experiences
/// 2. **Consolidate**: Compresses dream experiences into abstract feature vectors
///    suitable for long-term memory storage.
#[derive(Debug, Clone)]
pub struct DreamEngine {
    consolidation_strength: f32,
    dream_iterations: usize,
}

impl DreamEngine {
    /// Creates a new DreamEngine with default parameters.
    ///
    /// Default consolidation strength is 0.8 and dream iterations is 3.
    pub fn new() -> Self {
        Self {
            consolidation_strength: 0.8,
            dream_iterations: 3,
        }
    }

    /// Creates a new DreamEngine with custom parameters.
    pub fn with_params(consolidation_strength: f32, dream_iterations: usize) -> Self {
        Self {
            consolidation_strength: consolidation_strength.clamp(0.0, 1.0),
            dream_iterations,
        }
    }

    /// Generates a dream experience from a set of visual memories.
    ///
    /// The dream process involves:
    /// 1. Averaging all memory tensors to form a base dream state
    /// 2. Applying iterative transformations (non-linear mixing) to generate
    ///    novel visual content that blends elements from multiple memories
    /// 3. Adding subtle perturbations for creative exploration
    ///
    /// # Arguments
    /// * `memory` - A slice of visual tensor memories to dream upon
    ///
    /// # Returns
    /// A new VisualTensor3D representing the dream experience.
    /// Returns a zero tensor if the memory set is empty.
    pub fn dream(&self, memory: &Vec<VisualTensor3D>) -> VisualTensor3D {
        if memory.is_empty() {
            return VisualTensor3D::zero_sized(1, 1, 1);
        }

        // Phase 1: Average all memories to form the base dream
        let mut dream_tensor = memory[0].clone();
        for m in memory.iter().skip(1) {
            dream_tensor = dream_tensor.add(m);
        }
        dream_tensor = dream_tensor.scale(1.0 / memory.len() as f32);

        // Phase 2: Iterative dream refinement with non-linear mixing
        for _iteration in 0..self.dream_iterations {
            // Apply element-wise non-linear transformation (tanh-like)
            dream_tensor = dream_tensor.transform(|v| v.tanh() * 1.5);

            // Mix with random memory for creative blending
            let idx = (_iteration % memory.len()) as usize;
            let blended = dream_tensor.add(&memory[idx]);
            dream_tensor = blended.scale(0.5);
        }

        dream_tensor
    }

    /// Consolidates a dream tensor into a compact feature vector.
    ///
    /// The consolidation process extracts the most salient features from
    /// the dream experience, compressing them into a fixed-length vector
    /// suitable for storage in long-term memory.
    ///
    /// # Arguments
    /// * `dream_tensor` - The dream experience to consolidate
    ///
    /// # Returns
    /// A vector of f32 values representing the consolidated dream features.
    pub fn consolidate(&self, dream_tensor: &VisualTensor3D) -> Vec<f32> {
        // Extract global statistics as consolidation features
        let raw = dream_tensor.flatten();

        if raw.is_empty() {
            return Vec::new();
        }

        // Compute summary statistics
        let mean: f32 = raw.iter().sum::<f32>() / raw.len() as f32;
        let variance: f32 = raw.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / raw.len() as f32;
        let std_dev = variance.sqrt();
        let max_val = raw.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let min_val = raw.iter().cloned().fold(f32::INFINITY, f32::min);

        // Compute spectral energy approximation (binned sums)
        let bin_count = 8usize.min(raw.len());
        let bin_size = if bin_count > 0 { (raw.len() + bin_count - 1) / bin_count } else { raw.len() };
        let mut spectral_bins = Vec::with_capacity(bin_count);
        for bin_idx in 0..bin_count {
            let start = (bin_idx * bin_size).min(raw.len());
            let end = ((bin_idx + 1) * bin_size).min(raw.len());
            if start >= end { break; }
            let energy: f32 = raw[start..end].iter().map(|v| v * v).sum::<f32>().sqrt();
            spectral_bins.push(energy * self.consolidation_strength);
        }

        // Combine all features into consolidation vector
        let mut features = vec![
            mean * self.consolidation_strength,
            std_dev * self.consolidation_strength,
            (max_val - min_val) * self.consolidation_strength,
        ];
        features.extend(spectral_bins);

        features
    }
}

impl Default for DreamEngine {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dream_engine_creation() {
        let engine = DreamEngine::new();
        assert!((engine.consolidation_strength - 0.8).abs() < 1e-6);
    }

    #[test]
    fn test_consolidate_returns_features() {
        let engine = DreamEngine::new();
        let tensor = VisualTensor3D::from_vec(vec![1.0, 2.0, 3.0, 4.0], 2, 2, 1);
        let features = engine.consolidate(&tensor);
        assert!(!features.is_empty());
        // With 4 elements: bin_count = min(8,4) = 4, so 3 stats + 4 bins = 7
        assert_eq!(features.len(), 7);
    }
}

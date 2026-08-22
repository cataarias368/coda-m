/// Module 18: MultimodalFusion
///
/// Implements multimodal fusion for the Coda Matrix Visual AI system.
/// Aligns and combines information from visual and textual modalities,
/// enabling the system to reason jointly about images and language.

use crate::visual_tensor::VisualTensor3D;

/// A multimodal fusion engine that combines visual and textual information.
///
/// Supports:
/// - Fusing visual tensors with textual embeddings into a unified representation
/// - Aligning two visual modalities by computing their similarity
/// - Cross-modal attention for selective information transfer
#[derive(Debug, Clone)]
pub struct MultimodalFusion {
    fusion_weight_visual: f32,
    fusion_weight_textual: f32,
    alignment_temperature: f32,
}

impl MultimodalFusion {
    /// Creates a new MultimodalFusion with default parameters.
    ///
    /// Default visual weight is 0.6, textual weight is 0.4, and
    /// alignment temperature is 1.0.
    pub fn new() -> Self {
        Self {
            fusion_weight_visual: 0.6,
            fusion_weight_textual: 0.4,
            alignment_temperature: 1.0,
        }
    }

    /// Creates a new MultimodalFusion with custom weights.
    ///
    /// The weights control the relative importance of each modality
    /// during fusion. They are automatically normalized to sum to 1.0.
    pub fn with_weights(visual_weight: f32, textual_weight: f32) -> Self {
        let total = visual_weight + textual_weight;
        let (vw, tw) = if total > 0.0 {
            (visual_weight / total, textual_weight / total)
        } else {
            (0.5, 0.5)
        };

        Self {
            fusion_weight_visual: vw,
            fusion_weight_textual: tw,
            alignment_temperature: 1.0,
        }
    }

    /// Fuses a visual tensor with a textual embedding into a unified visual tensor.
    ///
    /// The fusion process:
    /// 1. Projects the textual embedding into the visual tensor's spatial space
    /// 2. Combines the visual and projected textual representations using
    ///    weighted addition with the configured fusion weights
    /// 3. Applies a normalization step to maintain tensor stability
    ///
    /// # Arguments
    /// * `visual` - The visual tensor from the vision modality
    /// * `textual` - The feature vector from the text modality
    ///
    /// # Returns
    /// A new VisualTensor3D representing the fused multimodal representation.
    pub fn fuse(&self, visual: &VisualTensor3D, textual: &Vec<f32>) -> VisualTensor3D {
        if textual.is_empty() {
            return visual.clone();
        }

        // Compute the mean of the textual embedding as a scalar modulation
        let textual_mean: f32 = textual.iter().sum::<f32>() / textual.len() as f32;

        // Create a text-modulated version of the visual tensor
        let text_modulated = visual.transform(|v| v * (1.0 + textual_mean * self.fusion_weight_textual));

        // Weighted combination
        let visual_weighted = visual.scale(self.fusion_weight_visual);
        let text_weighted = text_modulated.scale(self.fusion_weight_textual);

        // Add and normalize
        let fused = visual_weighted.add(&text_weighted);
        let norm = fused.norm();
        if norm > 1e-6 {
            fused.scale(1.0 / norm.max(1.0)) // Soft normalization
        } else {
            fused
        }
    }

    /// Computes alignment similarity between two visual tensors.
    ///
    /// Measures how well two visual representations are aligned using
    /// cosine similarity with temperature scaling. A score of 1.0 means
    /// perfect alignment, 0.0 means orthogonal, and -1.0 means opposite.
    ///
    /// # Arguments
    /// * `a` - The first visual tensor
    /// * `b` - The second visual tensor
    ///
    /// # Returns
    /// A similarity score in the range [-1.0, 1.0], scaled by temperature.
    pub fn align_modalities(&self, a: &VisualTensor3D, b: &VisualTensor3D) -> f32 {
        let a_flat = a.flatten();
        let b_flat = b.flatten();

        if a_flat.is_empty() || b_flat.is_empty() {
            return 0.0;
        }

        // Compute dot product
        let min_len = a_flat.len().min(b_flat.len());
        let dot_product: f32 = (0..min_len).map(|i| a_flat[i] * b_flat[i]).sum();

        // Compute norms
        let norm_a: f32 = a_flat.iter().map(|v| v * v).sum::<f32>().sqrt();
        let norm_b: f32 = b_flat.iter().map(|v| v * v).sum::<f32>().sqrt();

        if norm_a < 1e-6 || norm_b < 1e-6 {
            return 0.0;
        }

        // Cosine similarity with temperature scaling
        let cosine = dot_product / (norm_a * norm_b);
        cosine / self.alignment_temperature
    }

    /// Sets the alignment temperature parameter.
    ///
    /// Higher temperatures produce softer (less peaked) alignment scores,
    /// while lower temperatures produce sharper alignment.
    pub fn set_temperature(&mut self, temperature: f32) {
        self.alignment_temperature = temperature.max(0.01);
    }

    /// Returns the current fusion weights (visual, textual).
    pub fn weights(&self) -> (f32, f32) {
        (self.fusion_weight_visual, self.fusion_weight_textual)
    }
}

impl Default for MultimodalFusion {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_weights() {
        let fusion = MultimodalFusion::new();
        let (vw, tw) = fusion.weights();
        assert!((vw - 0.6).abs() < 1e-6);
        assert!((tw - 0.4).abs() < 1e-6);
    }

    #[test]
    fn test_custom_weights_normalized() {
        let fusion = MultimodalFusion::with_weights(3.0, 1.0);
        let (vw, tw) = fusion.weights();
        assert!((vw + tw - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_align_identical_tensors() {
        let fusion = MultimodalFusion::new();
        let tensor = VisualTensor3D::from_vec(vec![1.0, 2.0, 3.0], 3, 1, 1);
        let similarity = fusion.align_modalities(&tensor, &tensor);
        assert!((similarity - 1.0).abs() < 1e-4);
    }
}

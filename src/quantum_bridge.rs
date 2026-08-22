//! Module 7: QuantumBridge — Simulates quantum-inspired tensor entanglement and measurement.
//!
//! Provides operations that mimic quantum entanglement and wavefunction collapse
//! on classical tensor data, enabling correlated representations.

use crate::visual_tensor::VisualTensor3D;

/// Bridge that performs quantum-inspired operations on tensor pairs.
#[derive(Debug, Clone)]
pub struct QuantumBridge {
    /// Entanglement strength factor in [0, 1].
    entanglement_strength: f32,
    /// Measurement decoherence rate.
    decoherence_rate: f32,
}

impl QuantumBridge {
    /// Create a new QuantumBridge with default parameters.
    pub fn new() -> Self {
        Self {
            entanglement_strength: 0.707, // 1/sqrt(2)
            decoherence_rate: 0.01,
        }
    }

    /// Create a bridge with custom parameters.
    pub fn with_params(entanglement_strength: f32, decoherence_rate: f32) -> Self {
        Self {
            entanglement_strength: entanglement_strength.clamp(0.0, 1.0),
            decoherence_rate: decoherence_rate.max(0.0),
        }
    }

    /// Entangle two tensors into a single correlated tensor.
    ///
    /// The entangled tensor combines both inputs via a strength-weighted
    /// superposition with an interference term:
    ///   result[i] = α * a[i] + √(1-α²) * b[i] + interference
    pub fn entangle(&self, tensor_a: &VisualTensor3D, tensor_b: &VisualTensor3D) -> VisualTensor3D {
        assert_eq!(
            (tensor_a.width, tensor_a.height, tensor_a.depth),
            (tensor_b.width, tensor_b.height, tensor_b.depth),
            "entangle: tensor dimension mismatch"
        );

        let alpha = self.entanglement_strength;
        let beta = (1.0 - alpha * alpha).max(0.0).sqrt();

        let entangled_data: Vec<f32> = tensor_a
            .data
            .iter()
            .zip(tensor_b.data.iter())
            .enumerate()
            .map(|(i, (&a, &b))| {
                // Superposition
                let superposition = alpha * a + beta * b;
                // Interference term (cross-correlation)
                let interference =
                    alpha * beta * (a * b).sin() * (1.0 / (1.0 + i as f32).ln_1p().max(0.001));
                superposition + interference
            })
            .collect();

        let mut result =
            VisualTensor3D::from_data(entangled_data, tensor_a.width, tensor_a.height, tensor_a.depth);
        result.label = format!("entangled({},{})", tensor_a.label, tensor_b.label);
        result
    }

    /// Measure (collapse) a tensor to a single scalar observation.
    ///
    /// This simulates wavefunction collapse by computing the expectation
    /// value with decoherence noise applied.
    pub fn measure(&self, tensor: &VisualTensor3D) -> f32 {
        if tensor.data.is_empty() {
            return 0.0;
        }

        // Expectation value: weighted sum with quantum-inspired weighting
        let _n = tensor.data.len() as f32;
        let expectation: f32 = tensor
            .data
            .iter()
            .enumerate()
            .map(|(i, &val)| {
                // Born-rule inspired weighting: probability ∝ |ψ|²
                let prob_weight = (val * val) / (1.0 + i as f32 * self.decoherence_rate);
                val * prob_weight
            })
            .sum();

        // Normalize by partition function (total probability)
        let partition: f32 = tensor
            .data
            .iter()
            .enumerate()
            .map(|(i, &val)| (val * val) / (1.0 + i as f32 * self.decoherence_rate))
            .sum();

        if partition > 1e-10 {
            expectation / partition
        } else {
            0.0
        }
    }

    /// Compute the entanglement entropy between two tensors.
    pub fn entanglement_entropy(&self, tensor_a: &VisualTensor3D, tensor_b: &VisualTensor3D) -> f32 {
        let entangled = self.entangle(tensor_a, tensor_b);
        // Von Neumann-inspired entropy: -sum(p * ln(p)) where p = normalized |ψ|²
        let total_energy: f32 = entangled.data.iter().map(|x| x * x).sum();
        if total_energy < 1e-10 {
            return 0.0;
        }
        let mut entropy = 0.0f32;
        for &val in &entangled.data {
            let p = (val * val) / total_energy;
            if p > 1e-10 {
                entropy -= p * p.ln();
            }
        }
        entropy
    }

    /// Get the current entanglement strength.
    pub fn get_entanglement_strength(&self) -> f32 {
        self.entanglement_strength
    }
}

impl Default for QuantumBridge {
    fn default() -> Self {
        Self::new()
    }
}

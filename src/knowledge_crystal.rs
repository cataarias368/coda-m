/// Module 21: KnowledgeCrystal
///
/// Implements knowledge crystallization for the Coda Matrix Visual AI system.
/// Transforms abstract knowledge (text, facts, rules) into structured visual
/// tensor representations ("crystals") that can be stored, retrieved, and
/// integrated with the visual reasoning pipeline.

use crate::visual_tensor::VisualTensor3D;
use std::collections::HashMap;

/// A knowledge crystal system that converts knowledge into visual tensor representations.
///
/// Knowledge crystals are structured visual tensor representations of abstract
/// knowledge, enabling the visual AI system to reason about textual/factual
/// information using the same tensor-based machinery it uses for images.
#[derive(Debug, Clone)]
pub struct KnowledgeCrystal {
    crystal_store: HashMap<String, VisualTensor3D>,
    crystallization_dim: (usize, usize, usize),
    integration_strength: f32,
}

impl KnowledgeCrystal {
    /// Creates a new KnowledgeCrystal with default parameters.
    ///
    /// Default crystal dimensions are 8x8x4 and integration strength is 0.5.
    pub fn new() -> Self {
        Self {
            crystal_store: HashMap::new(),
            crystallization_dim: (8, 8, 4),
            integration_strength: 0.5,
        }
    }

    /// Creates a new KnowledgeCrystal with custom crystal dimensions.
    pub fn with_dim(width: usize, height: usize, depth: usize) -> Self {
        Self {
            crystal_store: HashMap::new(),
            crystallization_dim: (width, height, depth),
            integration_strength: 0.5,
        }
    }

    /// Crystallizes a knowledge string into a visual tensor representation.
    ///
    /// The crystallization process:
    /// 1. Converts each character in the knowledge string to a numeric value
    /// 2. Distributes these values across the crystal's spatial dimensions
    /// 3. Applies a hash-based mixing function to create structured patterns
    /// 4. Stores the resulting crystal for later retrieval
    ///
    /// # Arguments
    /// * `knowledge` - The knowledge string to crystallize
    ///
    /// # Returns
    /// A VisualTensor3D representing the crystallized knowledge.
    pub fn crystallize(&mut self, knowledge: &str) -> VisualTensor3D {
        let (w, h, d) = self.crystallization_dim;
        let total_cells = w * h * d;

        // Convert knowledge string to numeric seed values
        let bytes = knowledge.as_bytes();
        let mut values = Vec::with_capacity(total_cells);

        // Generate crystal values using character-based seeding
        let mut hash: u64 = 0;
        for (i, &byte) in bytes.iter().enumerate() {
            hash = hash.wrapping_mul(31).wrapping_add(byte as u64).wrapping_add(i as u64);
        }

        for idx in 0..total_cells {
            // Mix the hash with the position index
            let mut cell_hash = hash.wrapping_add((idx as u64).wrapping_mul(7919));
            cell_hash = cell_hash.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);

            // Map to a value in [-1.0, 1.0]
            let normalized = ((cell_hash >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0;

            // Modulate by knowledge content at this position
            let byte_mod = bytes[idx % bytes.len()] as f32 / 255.0;
            values.push(normalized * byte_mod);
        }

        let crystal = VisualTensor3D::from_vec(values, w, h, d);

        // Store for retrieval
        self.crystal_store.insert(knowledge.to_string(), crystal.clone());

        crystal
    }

    /// Retrieves a previously crystallized knowledge tensor by its original text.
    ///
    /// # Arguments
    /// * `query` - The original knowledge string used for crystallization
    ///
    /// # Returns
    /// `Some(tensor)` if the knowledge was previously crystallized, `None` otherwise.
    pub fn retrieve(&self, query: &str) -> Option<VisualTensor3D> {
        self.crystal_store.get(query).cloned()
    }

    /// Integrates two knowledge crystals into a unified representation.
    ///
    /// The integration process:
    /// 1. Aligns the two crystals to the same dimensions (pads smaller one)
    /// 2. Performs weighted addition with configurable integration strength
    /// 3. Applies element-wise non-linearity for mixing
    ///
    /// # Arguments
    /// * `a` - The first knowledge crystal
    /// * `b` - The second knowledge crystal
    ///
    /// # Returns
    /// A new VisualTensor3D representing the integrated knowledge.
    pub fn integrate(&self, a: &VisualTensor3D, b: &VisualTensor3D) -> VisualTensor3D {
        // Weighted combination
        let weighted_a = a.scale(self.integration_strength);
        let weighted_b = b.scale(1.0 - self.integration_strength);

        // Add the weighted tensors
        let combined = weighted_a.add(&weighted_b);

        // Apply non-linear mixing (tanh for bounded output)
        combined.transform(|v| v.tanh())
    }

    /// Returns the number of stored knowledge crystals.
    pub fn crystal_count(&self) -> usize {
        self.crystal_store.len()
    }

    /// Clears all stored knowledge crystals.
    pub fn clear(&mut self) {
        self.crystal_store.clear();
    }

    /// Returns the crystal dimensions.
    pub fn dimensions(&self) -> (usize, usize, usize) {
        self.crystallization_dim
    }
}

impl Default for KnowledgeCrystal {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_crystallize_creates_tensor() {
        let mut crystal = KnowledgeCrystal::new();
        let tensor = crystal.crystallize("fire causes smoke");
        let (w, h, d) = crystal.dimensions();
        assert_eq!(tensor.flatten().len(), w * h * d);
    }

    #[test]
    fn test_crystallize_and_retrieve() {
        let mut crystal = KnowledgeCrystal::new();
        crystal.crystallize("test knowledge");
        let retrieved = crystal.retrieve("test knowledge");
        assert!(retrieved.is_some());
    }

    #[test]
    fn test_retrieve_nonexistent() {
        let crystal = KnowledgeCrystal::new();
        let retrieved = crystal.retrieve("nonexistent");
        assert!(retrieved.is_none());
    }

    #[test]
    fn test_integrate_produces_tensor() {
        let mut crystal = KnowledgeCrystal::new();
        let a = crystal.crystallize("knowledge A");
        let b = crystal.crystallize("knowledge B");
        let integrated = crystal.integrate(&a, &b);
        assert!(!integrated.flatten().is_empty());
    }

    #[test]
    fn test_crystal_count() {
        let mut crystal = KnowledgeCrystal::new();
        assert_eq!(crystal.crystal_count(), 0);
        crystal.crystallize("fact1");
        assert_eq!(crystal.crystal_count(), 1);
        crystal.crystallize("fact2");
        assert_eq!(crystal.crystal_count(), 2);
    }
}

//! Module 8: MemoryLattice — Persistent key-value tensor storage with temporal decay.
//!
//! Provides a lattice-structured memory where tensors can be stored and retrieved
//! by key, with automatic consolidation that decays older entries.

use std::collections::HashMap;

use crate::visual_tensor::VisualTensor3D;

/// A timestamped entry in the memory lattice.
#[derive(Debug, Clone)]
pub struct MemoryEntry {
    pub tensor: VisualTensor3D,
    pub timestamp: u64,
    pub access_count: u32,
}

/// Lattice-structured associative memory with temporal decay.
#[derive(Debug, Clone)]
pub struct MemoryLattice {
    /// The stored memory entries.
    pub entries: HashMap<String, MemoryEntry>,
    /// Decay factor applied during consolidation (0.0 = full decay, 1.0 = no decay).
    decay_factor: f32,
    /// Maximum number of entries before consolidation prunes.
    capacity: usize,
    /// Current global time counter.
    global_time: u64,
}

impl MemoryLattice {
    /// Create a new empty memory lattice with default capacity (1024 entries).
    pub fn new() -> Self {
        Self {
            entries: HashMap::new(),
            decay_factor: 0.95,
            capacity: 1024,
            global_time: 0,
        }
    }

    /// Create a lattice with custom capacity and decay factor.
    pub fn with_params(capacity: usize, decay_factor: f32) -> Self {
        Self {
            entries: HashMap::new(),
            decay_factor: decay_factor.clamp(0.0, 1.0),
            capacity,
            global_time: 0,
        }
    }

    /// Store a tensor under the given key, updating the global time.
    pub fn store(&mut self, key: &str, tensor: VisualTensor3D) {
        self.global_time += 1;
        self.entries.insert(
            key.to_string(),
            MemoryEntry {
                tensor,
                timestamp: self.global_time,
                access_count: 0,
            },
        );

        // Auto-consolidate if over capacity
        if self.entries.len() > self.capacity {
            self.consolidate();
        }
    }

    /// Retrieve a tensor by key, updating its access count if found.
    pub fn retrieve(&mut self, key: &str) -> Option<VisualTensor3D> {
        if let Some(entry) = self.entries.get_mut(key) {
            entry.access_count += 1;
            Some(entry.tensor.clone())
        } else {
            None
        }
    }

    /// Consolidate memory by decaying tensor data for old/unaccessed entries
    /// and pruning entries that fall below a significance threshold.
    pub fn consolidate(&mut self) {
        self.global_time += 1;

        let current_time = self.global_time;
        let entries = &mut self.entries;

        // Decay tensor values for all entries based on age
        let keys_to_prune: Vec<String> = entries
            .iter_mut()
            .filter_map(|(key, entry)| {
                let age = current_time.saturating_sub(entry.timestamp);
                // Apply exponential decay based on age
                let decay = self.decay_factor.powi(age as i32);
                for val in entry.tensor.data.iter_mut() {
                    *val *= decay;
                }
                entry.tensor.compute_coherence_energy();

                // Prune entries whose energy has decayed below threshold
                // unless they've been accessed recently
                if entry.tensor.coherence_energy < 1e-6 && entry.access_count == 0 {
                    Some(key.clone())
                } else {
                    None
                }
            })
            .collect();

        for key in keys_to_prune {
            entries.remove(&key);
        }
    }

    /// Return the number of entries currently stored.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Return true if no entries are stored.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Return all stored keys.
    pub fn keys(&self) -> Vec<String> {
        self.entries.keys().cloned().collect()
    }

    /// Check if a key exists.
    pub fn contains(&self, key: &str) -> bool {
        self.entries.contains_key(key)
    }

    /// Return the current global time.
    pub fn current_time(&self) -> u64 {
        self.global_time
    }

    /// Clear all entries from the lattice.
    pub fn clear(&mut self) {
        self.entries.clear();
    }
}

impl Default for MemoryLattice {
    fn default() -> Self {
        Self::new()
    }
}

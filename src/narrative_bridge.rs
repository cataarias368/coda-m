//! Module 33: NarrativeBridge — LLM-Cinematic Narrative Integration
//!
//! Connects the brain (GPT-2 embeddings via RealLLMLoader) with the eyes
//! (CinematicGenerator). Converts a text prompt into a "Narrative Seed Tensor"
//! using the real GPT-2 vocabulary, and injects it into the Cinematic Generator
//! so that holographic frames reflect the semantic meaning of the prompt.
//!
//! # Architecture
//!
//! ```text
//! Prompt ──→ Deterministic Hash ──→ Token Index Selection
//!                                      ↓
//!                                  GPT-2 Weight Extraction
//!                                      ↓
//!                                  Weight Transmutation
//!                                      ↓
//!                              VisualTensor3D (64×64×3)  ←  "Narrative Seed"
//!                                      ↓
//!                              CinematicGenerator ──→ PNG + WAV
//! ```
//!
//! # Seed Tensor Construction
//!
//! 1. Each word in the prompt is hashed to select a token index from the
//!    GPT-2 vocabulary (modulo `n_tokens`).
//! 2. The real embedding row for each selected token is extracted.
//! 3. All extracted rows are concatenated and tiled to fill 64×64×3 = 12288
//!    elements, creating a coherent 3D volume.
//! 4. If the LLM loader is not loaded (no .npy file), a high-quality
//!    deterministic fallback based on `SemanticEncoder` is used.
//!
//! # Semantic Cinematic Generation
//!
//! `generate_semantic_cinematic()` is the main entry point. It:
//! 1. Builds the narrative seed tensor from the prompt.
//! 2. Passes it to `CinematicGenerator` in place of a generic tensor.
//! 3. The resulting video frames carry the semantic fingerprint of the prompt.

use crate::cinematic_generator::CinematicGenerator;
use crate::real_distillation::RealLLMLoader;
use crate::semantic_encoder::SemanticEncoder;
use crate::visual_tensor::VisualTensor3D;

use std::time::Instant;

// ═══════════════════════════════════════════════════════════════
//  Constants
// ═══════════════════════════════════════════════════════════════

/// Target seed tensor width (pixels / elements).
const SEED_WIDTH: usize = 64;

/// Target seed tensor height.
const SEED_HEIGHT: usize = 64;

/// Target seed tensor depth (RGB channels).
const SEED_DEPTH: usize = 3;

/// Total elements in the seed tensor (64 × 64 × 3 = 12288).
const SEED_VOLUME: usize = SEED_WIDTH * SEED_HEIGHT * SEED_DEPTH;

/// FNV-1a offset basis for 32-bit hash.
const FNV_OFFSET_BASIS: u32 = 2166136261;

/// FNV-1a prime for 32-bit hash.
const FNV_PRIME: u32 = 16777619;

// ═══════════════════════════════════════════════════════════════
//  NarrativeBridge — LLM → Cinematic Bridge
// ═══════════════════════════════════════════════════════════════

/// Bridge between the LLM brain (GPT-2 embeddings) and the Cinematic
/// Generator eyes (video + audio synthesis).
///
/// Converts a text prompt into a semantically meaningful seed tensor
/// that drives holographic frame generation, ensuring the visual output
/// reflects the meaning of the input text.
pub struct NarrativeBridge {
    /// Semantic encoder for fallback when no real LLM weights are loaded.
    encoder: SemanticEncoder,
}

impl NarrativeBridge {
    /// Create a new NarrativeBridge with default semantic encoder.
    pub fn new() -> Self {
        Self {
            encoder: SemanticEncoder::new(),
        }
    }

    // ─────────────────────────────────────────────────────────
    //  generate_seed_tensor_from_prompt — Core Transmutation
    // ─────────────────────────────────────────────────────────

    /// Convert a text prompt into a Narrative Seed Tensor using real GPT-2 weights.
    ///
    /// # Algorithm
    ///
    /// 1. **Token Index Selection**: Each word in the prompt is hashed (FNV-1a)
    ///    to produce a deterministic token index within the GPT-2 vocabulary.
    ///    This ensures the same prompt always produces the same seed tensor.
    /// 2. **Weight Extraction**: For each selected token index, the corresponding
    ///    row of the GPT-2 embedding matrix is extracted (a vector of `n_dims`
    ///    float weights). If the LLM loader is not loaded, a SemanticEncoder
    ///    fallback produces deterministic pseudo-embeddings.
    /// 3. **Transmutation to 3D**: The extracted weight vectors are concatenated
    ///    and tiled to fill a 64×64×3 = 12288 element volume. The tiling
    ///    strategy preserves local coherence by repeating the extracted weights
    ///    in a structured pattern rather than random filling.
    /// 4. **Semantic Modulation**: The tensor is modulated by a prompt-derived
    ///    frequency to add global structure that varies per prompt.
    ///
    /// # Returns
    ///
    /// A `VisualTensor3D(64, 64, 3)` containing the narrative seed, or an
    /// error string if the prompt is empty.
    ///
    /// # Determinism
    ///
    /// This function is **purely deterministic**: the same prompt and LLM loader
    /// state always produce the exact same seed tensor. No randomness is involved.
    pub fn generate_seed_tensor_from_prompt(
        &self,
        prompt: &str,
        llm_loader: &RealLLMLoader,
    ) -> Result<VisualTensor3D, String> {
        if prompt.trim().is_empty() {
            return Err("Prompt cannot be empty".to_string());
        }

        let start = Instant::now();

        // ── Step 1: Tokenize prompt and select token indices ──
        let words: Vec<&str> = prompt.split_whitespace().collect();
        let mut selected_token_ids: Vec<usize> = Vec::with_capacity(words.len());
        let mut selected_token_labels: Vec<String> = Vec::with_capacity(words.len());

        for word in &words {
            // Try direct vocabulary lookup first
            if let Some(token_id) = llm_loader.vocab_lookup(word) {
                selected_token_ids.push(token_id);
                selected_token_labels.push(format!("{}→{}", word, token_id));
            } else {
                // Fallback: deterministic hash to select a token index
                let hash = fnv1a_hash(word.as_bytes());
                let token_idx = if llm_loader.is_loaded() && llm_loader.n_tokens() > 0 {
                    (hash as usize) % llm_loader.n_tokens()
                } else {
                    // Without loaded embeddings, use hash modulo a reasonable vocab size
                    (hash as usize) % 5000
                };
                selected_token_ids.push(token_idx);

                // Try reverse lookup for a human-readable label
                if let Some(label) = llm_loader.vocab_reverse_lookup(token_idx) {
                    selected_token_labels.push(format!("{}→{}({})", word, token_idx, label));
                } else {
                    selected_token_labels.push(format!("{}→{}", word, token_idx));
                }
            }
        }

        // ── Step 2: Extract GPT-2 embedding weights for selected tokens ──
        let mut weight_pool: Vec<f32> = Vec::new();

        if llm_loader.is_loaded() && llm_loader.n_tokens() > 0 {
            // Extract real embedding rows
            for &token_id in &selected_token_ids {
                if let Some(row) = llm_loader.get_embedding_row(token_id) {
                    weight_pool.extend_from_slice(&row);
                }
            }

            // If we still don't have enough data, supplement with adjacent tokens
            if weight_pool.len() < SEED_VOLUME {
                for &base_id in &selected_token_ids {
                    for offset in 1..=3u64 {
                        let adj_id = base_id.wrapping_add(offset as usize);
                        if let Some(row) = llm_loader.get_embedding_row(adj_id % llm_loader.n_tokens()) {
                            weight_pool.extend_from_slice(&row);
                        }
                        if weight_pool.len() >= SEED_VOLUME * 2 {
                            break;
                        }
                    }
                    if weight_pool.len() >= SEED_VOLUME * 2 {
                        break;
                    }
                }
            }
        }

        // ── Fallback: SemanticEncoder-based pseudo-embeddings ──
        if weight_pool.is_empty() {
            for word in &words {
                let encoded = self.encoder.encode(word);
                // Normalize from [-1, 1] to [0, 1] for consistent tensor values
                for &v in &encoded {
                    weight_pool.push((v + 1.0) / 2.0);
                }
            }
            // If still insufficient, encode the full prompt
            if weight_pool.len() < 64 {
                let full_encoded = self.encoder.encode(prompt);
                for &v in &full_encoded {
                    weight_pool.push((v + 1.0) / 2.0);
                }
            }
        }

        // ── Step 3: Transmute 1D weights → 3D tensor (64×64×3) ──
        let mut seed_data = vec![0.0f32; SEED_VOLUME];

        if !weight_pool.is_empty() {
            // Tile the weight pool coherently across the 3D volume
            // Strategy: repeat the weight pool to fill the volume,
            // applying a position-dependent phase shift for spatial variation
            let pool_len = weight_pool.len();

            for (i, slot) in seed_data.iter_mut().enumerate() {
                // Base value: cycle through weight pool
                let base_val = weight_pool[i % pool_len];

                // Spatial modulation: add position-dependent variation
                // This creates a coherent 3D structure rather than flat repetition
                let x = (i % SEED_WIDTH) as f32 / SEED_WIDTH as f32;
                let y = ((i / SEED_WIDTH) % SEED_HEIGHT) as f32 / SEED_HEIGHT as f32;
                let z = (i / (SEED_WIDTH * SEED_HEIGHT)) as f32 / SEED_DEPTH as f32;

                // Prompt-derived frequency for global structure
                let prompt_hash = fnv1a_hash(prompt.as_bytes()) as f32;
                let freq_x = (prompt_hash * 0.001).sin() * 2.0 * std::f32::consts::PI;
                let freq_y = (prompt_hash * 0.002).cos() * 2.0 * std::f32::consts::PI;

                // Spatial phase modulation
                let spatial_mod = (freq_x * x + freq_y * y + z * std::f32::consts::PI).cos();

                // Combine base weight with spatial modulation
                *slot = base_val * (0.7 + 0.3 * spatial_mod);
            }
        }

        // ── Step 4: Create and label the seed tensor ──
        let mut seed_tensor = VisualTensor3D::from_data(
            seed_data,
            SEED_WIDTH,
            SEED_HEIGHT,
            SEED_DEPTH,
        );
        seed_tensor.label = format!("narrative_seed:{}", prompt.chars().take(40).collect::<String>());

        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;

        println!("[NarrativeBridge] Seed tensor generated in {:.3} ms", elapsed_ms);
        println!("[NarrativeBridge] Tokens seleccionados: {}", selected_token_labels.join(", "));
        println!("[NarrativeBridge] Pool de pesos: {} floats → {}×{}×{} tensor",
            weight_pool.len(), SEED_WIDTH, SEED_HEIGHT, SEED_DEPTH);
        println!("[NarrativeBridge] Coherencia energética: {:.4}", seed_tensor.coherence_energy);

        Ok(seed_tensor)
    }

    // ─────────────────────────────────────────────────────────
    //  generate_semantic_cinematic — End-to-End Generation
    // ─────────────────────────────────────────────────────────

    /// Generate a cinematic scene driven by the semantic meaning of a text prompt.
    ///
    /// This is the primary entry point for LLM-driven video generation. It:
    ///
    /// 1. Builds a Narrative Seed Tensor from the prompt using real GPT-2 weights.
    /// 2. Passes this seed tensor to the `CinematicGenerator` in place of a
    ///    generic knowledge tensor, ensuring frames carry the semantic fingerprint.
    /// 3. Reports the selected GPT-2 tokens and total generation time.
    ///
    /// # Arguments
    ///
    /// * `prompt` — The narrative text prompt (e.g., "Lluvia de luz sobre la ciudad holográfica").
    /// * `llm_loader` — The loaded GPT-2 RealLLMLoader (or unloaded for fallback).
    /// * `generator` — Mutable reference to the CinematicGenerator.
    /// * `num_frames` — Number of video frames to generate.
    ///
    /// # Returns
    ///
    /// `Ok(())` on success, `Err(String)` on failure.
    pub fn generate_semantic_cinematic(
        &self,
        prompt: &str,
        llm_loader: &RealLLMLoader,
        generator: &mut CinematicGenerator,
        num_frames: usize,
    ) -> Result<(), String> {
        let total_start = Instant::now();

        println!("[NarrativeBridge] ═══════════════════════════════════════════════");
        println!("[NarrativeBridge] Generación Cinemática Semántica");
        println!("[NarrativeBridge] Prompt: \"{}\"", prompt);
        println!("[NarrativeBridge] LLM: {}", llm_loader.status());
        println!("[NarrativeBridge] ═══════════════════════════════════════════════");
        println!();

        // ── Step 1: Generate narrative seed tensor from prompt ──
        let seed_tensor = self.generate_seed_tensor_from_prompt(prompt, llm_loader)?;

        println!();

        // ── Step 2: Run cinematic generation with the semantic seed ──
        // The seed tensor replaces the generic knowledge tensor,
        // so frames will carry the semantic fingerprint of the prompt.
        let output_dir = format!("output_narrative_{}", fnv1a_hash(prompt.as_bytes()));

        let result = generator.generate_cinematic_scene(
            prompt,
            &seed_tensor,
            num_frames,
            &output_dir,
        );

        let total_ms = total_start.elapsed().as_secs_f64() * 1000.0;

        match result {
            Ok(()) => {
                println!();
                println!("[NarrativeBridge] ═══════════════════════════════════════════════");
                println!("[NarrativeBridge] ✓ Generación semántica completada");
                println!("[NarrativeBridge] Tiempo total: {:.3} ms ({:.3} s)", total_ms, total_ms / 1000.0);
                println!("[NarrativeBridge] Directorio de salida: {}", output_dir);
                println!("[NarrativeBridge] ═══════════════════════════════════════════════");
                Ok(())
            }
            Err(e) => {
                println!("[NarrativeBridge] ✗ Error en generación cinematográfica: {}", e);
                Err(format!("Cinematic generation failed: {}", e))
            }
        }
    }

    // ─────────────────────────────────────────────────────────
    //  Accessors
    // ─────────────────────────────────────────────────────────

    /// Get the selected GPT-2 token IDs for a given prompt.
    ///
    /// Returns a vector of `(word, token_id)` pairs showing how each
    /// word in the prompt maps to a GPT-2 token index.
    pub fn get_prompt_token_mapping(
        &self,
        prompt: &str,
        llm_loader: &RealLLMLoader,
    ) -> Vec<(String, usize)> {
        let words: Vec<&str> = prompt.split_whitespace().collect();
        let mut mapping = Vec::with_capacity(words.len());

        for word in &words {
            if let Some(token_id) = llm_loader.vocab_lookup(word) {
                mapping.push((word.to_string(), token_id));
            } else {
                let hash = fnv1a_hash(word.as_bytes());
                let token_idx = if llm_loader.is_loaded() && llm_loader.n_tokens() > 0 {
                    (hash as usize) % llm_loader.n_tokens()
                } else {
                    (hash as usize) % 5000
                };
                mapping.push((word.to_string(), token_idx));
            }
        }

        mapping
    }
}

impl Default for NarrativeBridge {
    fn default() -> Self {
        Self::new()
    }
}

// ═══════════════════════════════════════════════════════════════
//  FNV-1a Hash — Deterministic Prompt Hashing
// ═══════════════════════════════════════════════════════════════

/// Compute a deterministic FNV-1a 32-bit hash of a byte slice.
///
/// FNV-1a is a simple, fast, non-cryptographic hash function with
/// excellent distribution properties. It is used here to deterministically
/// map prompt words to GPT-2 token indices, ensuring the same prompt
/// always produces the same seed tensor.
#[inline]
fn fnv1a_hash(data: &[u8]) -> u32 {
    let mut hash: u32 = FNV_OFFSET_BASIS;
    for &byte in data {
        hash ^= byte as u32;
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

// ═══════════════════════════════════════════════════════════════
//  Unit Tests
// ═══════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_narrative_bridge_creation() {
        let bridge = NarrativeBridge::new();
        // Should construct without error
        let _ = &bridge;
    }

    #[test]
    fn test_fnv1a_hash_deterministic() {
        // Same input must always produce the same hash
        let h1 = fnv1a_hash(b"hello");
        let h2 = fnv1a_hash(b"hello");
        assert_eq!(h1, h2, "FNV-1a hash must be deterministic");

        // Different inputs should produce different hashes (with high probability)
        let h3 = fnv1a_hash(b"world");
        assert_ne!(h1, h3, "Different inputs should hash differently");
    }

    #[test]
    fn test_fnv1a_hash_empty() {
        let h = fnv1a_hash(b"");
        assert_eq!(h, FNV_OFFSET_BASIS, "Empty input should return offset basis");
    }

    #[test]
    fn test_fnv1a_hash_distribution() {
        // Verify that similar strings hash to different values
        let h1 = fnv1a_hash(b"abc");
        let h2 = fnv1a_hash(b"abd");
        let h3 = fnv1a_hash(b"abce");
        assert_ne!(h1, h2);
        assert_ne!(h1, h3);
        assert_ne!(h2, h3);
    }

    #[test]
    fn test_seed_tensor_dimensions() {
        let bridge = NarrativeBridge::new();
        let loader = RealLLMLoader::new();
        let result = bridge.generate_seed_tensor_from_prompt("test prompt", &loader);

        assert!(result.is_ok(), "Should generate seed tensor for any prompt");
        let tensor = result.unwrap();
        assert_eq!(tensor.width, 64);
        assert_eq!(tensor.height, 64);
        assert_eq!(tensor.depth, 3);
        assert_eq!(tensor.data.len(), 64 * 64 * 3);
    }

    #[test]
    fn test_seed_tensor_deterministic() {
        let bridge = NarrativeBridge::new();
        let loader = RealLLMLoader::new();

        let tensor1 = bridge.generate_seed_tensor_from_prompt("deterministic test", &loader).unwrap();
        let tensor2 = bridge.generate_seed_tensor_from_prompt("deterministic test", &loader).unwrap();

        // Same prompt must produce identical seed tensor
        for (i, (&a, &b)) in tensor1.data.iter().zip(tensor2.data.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-6,
                "Seed tensor must be deterministic: mismatch at index {} ({} vs {})",
                i, a, b
            );
        }
    }

    #[test]
    fn test_seed_tensor_different_prompts() {
        let bridge = NarrativeBridge::new();
        let loader = RealLLMLoader::new();

        let tensor1 = bridge.generate_seed_tensor_from_prompt("ocean waves", &loader).unwrap();
        let tensor2 = bridge.generate_seed_tensor_from_prompt("mountain peaks", &loader).unwrap();

        // Different prompts should produce different tensors
        let diff_count = tensor1.data.iter()
            .zip(tensor2.data.iter())
            .filter(|(&a, &b)| (a - b).abs() > 1e-6)
            .count();

        assert!(
            diff_count > 0,
            "Different prompts must produce different seed tensors, got 0 differing elements"
        );
    }

    #[test]
    fn test_seed_tensor_empty_prompt_error() {
        let bridge = NarrativeBridge::new();
        let loader = RealLLMLoader::new();

        let result = bridge.generate_seed_tensor_from_prompt("", &loader);
        assert!(result.is_err(), "Empty prompt should return error");

        let result2 = bridge.generate_seed_tensor_from_prompt("   ", &loader);
        assert!(result2.is_err(), "Whitespace-only prompt should return error");
    }

    #[test]
    fn test_seed_tensor_label() {
        let bridge = NarrativeBridge::new();
        let loader = RealLLMLoader::new();

        let tensor = bridge.generate_seed_tensor_from_prompt("hello world", &loader).unwrap();
        assert!(
            tensor.label.starts_with("narrative_seed:"),
            "Label should start with 'narrative_seed:', got: {}",
            tensor.label
        );
    }

    #[test]
    fn test_seed_tensor_nonzero_energy() {
        let bridge = NarrativeBridge::new();
        let loader = RealLLMLoader::new();

        let tensor = bridge.generate_seed_tensor_from_prompt("non-trivial prompt text", &loader).unwrap();

        // The seed tensor should have non-zero coherence energy
        // (i.e., it shouldn't be all zeros)
        assert!(
            tensor.coherence_energy > 0.0,
            "Seed tensor should have non-zero coherence energy, got {}",
            tensor.coherence_energy
        );
    }

    #[test]
    fn test_get_prompt_token_mapping() {
        let bridge = NarrativeBridge::new();
        let loader = RealLLMLoader::new();

        let mapping = bridge.get_prompt_token_mapping("the and for", &loader);
        assert_eq!(mapping.len(), 3, "Should have 3 token mappings");

        // Each mapping should have a word and token ID
        for (word, token_id) in &mapping {
            assert!(!word.is_empty(), "Word should not be empty");
            // Token ID should be within reasonable range
            assert!(*token_id < 50257, "Token ID should be within GPT-2 vocab range");
        }
    }

    #[test]
    fn test_semantic_cinematic_generation() {
        let bridge = NarrativeBridge::new();
        let loader = RealLLMLoader::new();
        let mut generator = CinematicGenerator::with_frame_size(8, 8);

        let result = bridge.generate_semantic_cinematic(
            "test narrative",
            &loader,
            &mut generator,
            2,
        );

        assert!(result.is_ok(), "Semantic cinematic generation should succeed: {:?}", result.err());

        // Verify output directory was created
        let output_dir = format!("output_narrative_{}", fnv1a_hash(b"test narrative"));
        assert!(
            std::path::Path::new(&output_dir).exists(),
            "Output directory should exist"
        );

        // Verify PNG frames were generated
        for i in 0..2 {
            let png_path = format!("{}/frame_{:04}.png", output_dir, i);
            assert!(
                std::path::Path::new(&png_path).exists(),
                "Frame {} should exist at {}", i, png_path
            );
        }

        // Verify WAV was generated
        let wav_path = format!("{}/scene_audio.wav", output_dir);
        assert!(
            std::path::Path::new(&wav_path).exists(),
            "WAV file should exist"
        );

        // Cleanup
        for i in 0..2 {
            let _ = std::fs::remove_file(format!("{}/frame_{:04}.png", output_dir, i));
        }
        let _ = std::fs::remove_file(&wav_path);
        let _ = std::fs::remove_dir(&output_dir);
    }

    #[test]
    fn test_seed_tensor_with_real_loader_fallback() {
        // Test with an unloaded RealLLMLoader (no .npy file)
        // Should fall back to SemanticEncoder-based pseudo-embeddings
        let bridge = NarrativeBridge::new();
        let loader = RealLLMLoader::new();

        assert!(!loader.is_loaded(), "Loader should not be loaded without .npy file");

        let tensor = bridge.generate_seed_tensor_from_prompt(
            "Lluvia de luz sobre la ciudad holográfica",
            &loader,
        ).unwrap();

        assert_eq!(tensor.width, 64);
        assert_eq!(tensor.height, 64);
        assert_eq!(tensor.depth, 3);
        // Even without real weights, the tensor should have non-zero energy
        assert!(
            tensor.coherence_energy > 0.0,
            "Fallback seed tensor should have non-zero energy"
        );
    }

    #[test]
    fn test_spatial_modulation_varies_by_position() {
        // Verify that the spatial modulation creates different values
        // at different positions (not a flat tensor)
        let bridge = NarrativeBridge::new();
        let loader = RealLLMLoader::new();

        let tensor = bridge.generate_seed_tensor_from_prompt("modulation test", &loader).unwrap();

        // Count distinct values (within a small epsilon)
        let mut unique_count = 0;
        let epsilon = 1e-4f32;
        for i in 1..tensor.data.len() {
            if (tensor.data[i] - tensor.data[0]).abs() > epsilon {
                unique_count += 1;
            }
            if unique_count > 100 {
                break; // Enough evidence of variation
            }
        }

        assert!(
            unique_count > 10,
            "Seed tensor should have spatial variation, found only {} values differing from first",
            unique_count
        );
    }
}

//! Module 36: HolographicRAG — Holographic RAG Engine
//!
//! Implements Retrieval-Augmented Generation using spectral cross-compression.
//! Instead of loading all knowledge into RAM, this engine scans `.coda` files
//! on disk, reads only lightweight "spectral signatures" (8×8×3 sub-tensors)
//! to compute correlation scores with the prompt tensor, and loads ONLY the
//! winning chunk into RAM for inference.
//!
//! # Architecture
//!
//! ```text
//! User Prompt ──→ Prompt Tensor (64×64×3)
//!                      │
//!                      ▼
//!              ┌───────────────────┐
//!              │  Scan knowledge_  │
//!              │  base/*.coda      │
//!              │  (read only first │
//!              │   512 bytes each) │
//!              └─────────┬─────────┘
//!                        │
//!              ┌─────────▼─────────┐
//!              │  Dot Product:     │
//!              │  signature · prompt│
//!              │  → Score per chunk│
//!              └─────────┬─────────┘
//!                        │
//!              ┌─────────▼─────────┐
//!              │  Winner = max     │
//!              │  score chunk      │
//!              └─────────┬─────────┘
//!                        │
//!              ┌─────────▼─────────┐
//!              │  Load full winner │
//!              │  → VisualTensor3D │
//!              └─────────┬─────────┘
//!                        │
//!              ┌─────────▼─────────┐
//!              │  FFT Inference    │
//!              │  → Decoded result │
//!              └───────────────────┘
//! ```
//!
//! # Memory Discipline
//!
//! Only one full `.coda` chunk is ever in RAM at a time (the winner).
//! All other chunks are scanned via lightweight 8×8×3 signatures
//! (192 floats = 768 bytes), keeping RAM usage bounded regardless
//! of how many knowledge chunks exist on disk.
//!
//! # Error Handling
//!
//! Empty knowledge directories, corrupted `.coda` files, and I/O errors
//! are handled gracefully with `Result<_, String>` — **no panics**.

use crate::fourier_engine::FourierEngine;
use crate::mmap_vault::MemoryMappedVault;
use crate::visual_tensor::VisualTensor3D;

use std::fs;
use std::path::Path;

// ═══════════════════════════════════════════════════════════════
//  Constants
// ═══════════════════════════════════════════════════════════════

/// Width of the spectral signature sub-tensor.
const SIG_WIDTH: usize = 8;

/// Height of the spectral signature sub-tensor.
const SIG_HEIGHT: usize = 8;

/// Depth of the spectral signature sub-tensor.
const SIG_DEPTH: usize = 3;

/// Total number of floats in a spectral signature (8×8×3 = 192).
const SIG_VOLUME: usize = SIG_WIDTH * SIG_HEIGHT * SIG_DEPTH; // 192

/// Default dimensions for tensors in the RAG pipeline.
const DEFAULT_TENSOR_WIDTH: usize = 64;
const DEFAULT_TENSOR_HEIGHT: usize = 64;
const DEFAULT_TENSOR_DEPTH: usize = 3;

// ═══════════════════════════════════════════════════════════════
//  HolographicRAG — Spectral Retrieval-Augmented Generation Engine
// ═══════════════════════════════════════════════════════════════

/// Holographic RAG Engine — retrieves the most relevant knowledge chunk
/// from disk using spectral cross-compression (dot product of lightweight
/// signatures), then runs FFT inference on the winning chunk.
///
/// # Example
///
/// ```rust,no_run
/// use coda_matrix_core::holographic_rag::HolographicRAG;
/// use coda_matrix_core::visual_tensor::VisualTensor3D;
///
/// let rag = HolographicRAG::new();
/// let prompt = VisualTensor3D::new(64, 64, 3);
/// let result = rag.retrieve_relevant_chunk(&prompt, "knowledge_base");
/// ```
pub struct HolographicRAG {
    /// Fourier engine for inference after retrieval.
    fourier: FourierEngine,
}

impl HolographicRAG {
    /// Create a new HolographicRAG engine with default FourierEngine.
    pub fn new() -> Self {
        Self {
            fourier: FourierEngine::new(),
        }
    }

    /// Retrieve the most relevant knowledge chunk from disk.
    ///
    /// # Algorithm
    ///
    /// 1. List all `.coda` files in `knowledge_dir`.
    /// 2. For each file, read only the first `SIG_BYTES + CODA_HEADER_SIZE` bytes
    ///    (the "spectral signature").
    /// 3. Compute the dot product between the signature and the prompt tensor
    ///    (truncated/padded to match dimensions).
    /// 4. The chunk with the highest score wins.
    /// 5. Load the winning chunk fully as a `VisualTensor3D`.
    /// 6. Return `(file_path, tensor)`.
    ///
    /// # Errors
    ///
    /// Returns `Err` if the directory is empty, no valid `.coda` files exist,
    /// or the winning chunk cannot be loaded.
    pub fn retrieve_relevant_chunk(
        &self,
        prompt_tensor: &VisualTensor3D,
        knowledge_dir: &str,
    ) -> Result<(String, VisualTensor3D), String> {
        // 1. List all .coda files
        let coda_files = Self::list_coda_files(knowledge_dir);

        if coda_files.is_empty() {
            return Err(format!(
                "No se encontraron archivos .coda en '{}'. ¿Se ha ejecutado la destilación?",
                knowledge_dir
            ));
        }

        println!("[RAG] Escaneando {} chunks de conocimiento...", coda_files.len());

        // 2. Score each chunk using only its spectral signature
        let mut best_score: f32 = f32::NEG_INFINITY;
        let mut best_path: String = String::new();
        let mut best_index: usize = 0;

        for (i, path) in coda_files.iter().enumerate() {
            match Self::read_spectral_signature(path) {
                Ok(signature) => {
                    let score = Self::spectral_correlation(&signature, prompt_tensor);
                    if score > best_score {
                        best_score = score;
                        best_path = path.clone();
                        best_index = i;
                    }
                }
                Err(e) => {
                    // Skip corrupted files gracefully — no panic
                    println!("[RAG] Chunk '{}' corrupto, omitiendo: {}", path, e);
                }
            }
        }

        if best_path.is_empty() {
            return Err(
                "Ningún chunk .coda produjo una puntuación válida. Todos corruptos o vacíos."
                    .to_string(),
            );
        }

        // Extract just the filename for display
        let filename = Path::new(&best_path)
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| best_path.clone());

        println!(
            "[RAG] Chunk seleccionado: {} (Score: {:.2})",
            filename, best_score
        );

        // 3. Load the winning chunk fully
        let tensor_data = Self::load_full_chunk(&best_path)?;

        let tensor = VisualTensor3D::from_data(
            tensor_data,
            DEFAULT_TENSOR_WIDTH,
            DEFAULT_TENSOR_HEIGHT,
            DEFAULT_TENSOR_DEPTH,
        );

        Ok((best_path, tensor))
    }

    /// Query with RAG: convert prompt → tensor → retrieve → FFT inference → decode.
    ///
    /// This is the full end-to-end RAG pipeline:
    /// 1. Convert the text prompt to a `VisualTensor3D` via FNV-1a hashing.
    /// 2. Retrieve the most relevant chunk via `retrieve_relevant_chunk`.
    /// 3. Run FFT inference (convolution) between the prompt tensor and the chunk tensor.
    /// 4. Decode the result into a human-readable string.
    ///
    /// # Prompt-to-Tensor Conversion
    ///
    /// Uses FNV-1a hashing to deterministically map each byte of the prompt
    /// to tensor elements, producing a 64×64×3 tensor that captures the
    /// spectral fingerprint of the query.
    pub fn query_with_rag(
        &self,
        prompt: &str,
        knowledge_dir: &str,
    ) -> Result<String, String> {
        // 1. Convert prompt to tensor via FNV-1a hashing
        let prompt_tensor = Self::prompt_to_tensor(prompt);

        // 2. Retrieve the most relevant chunk
        let (chunk_path, chunk_tensor) = self.retrieve_relevant_chunk(&prompt_tensor, knowledge_dir)?;

        // 3. Run FFT inference: convolve prompt with the retrieved chunk
        let inference_result = prompt_tensor.fft_convolve(&chunk_tensor);

        // 4. Decode the inference result
        let decoded = Self::decode_inference(&inference_result, &chunk_path);

        println!("[RAG] Inferencia completada usando solo el chunk relevante.");

        Ok(decoded)
    }

    // ═══════════════════════════════════════════════════════════
    //  Private Helpers
    // ═══════════════════════════════════════════════════════════

    /// List all `.coda` files in a directory, sorted by name.
    fn list_coda_files(dir: &str) -> Vec<String> {
        let path = Path::new(dir);
        if !path.exists() || !path.is_dir() {
            return Vec::new();
        }

        let mut files: Vec<String> = Vec::new();
        if let Ok(entries) = fs::read_dir(dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if let Some(ext) = p.extension() {
                    if ext == "coda" {
                        if let Some(s) = p.to_str() {
                            files.push(s.to_string());
                        }
                    }
                }
            }
        }

        files.sort();
        files
    }

    /// Read only the spectral signature (first 192 floats) from a `.coda` file.
    ///
    /// Uses `MemoryMappedVault` (Module 38) to memory-map the file read-only,
    /// reading only the lightweight signature without loading the entire file
    /// into physical RAM. The OS handles page faults transparently.
    fn read_spectral_signature(path: &str) -> Result<Vec<f32>, String> {
        let vault = MemoryMappedVault::open(path)?;

        // Read 192 floats (8×8×3 spectral signature) from the mmap
        let mut signature = vault.read_spectral_signature(SIG_VOLUME)?;

        // Pad to SIG_VOLUME if necessary (for consistent dot product)
        signature.resize(SIG_VOLUME, 0.0);

        Ok(signature)
    }

    /// Compute the spectral correlation (dot product) between a signature
    /// and a prompt tensor.
    ///
    /// The signature is 192 floats (8×8×3). The prompt tensor is flattened
    /// and we take the first 192 elements for the dot product.
    ///
    /// The dot product measures "interferencia constructiva" — how much
    /// the spectral patterns of the chunk align with the query.
    fn spectral_correlation(signature: &[f32], prompt: &VisualTensor3D) -> f32 {
        let prompt_flat = &prompt.data;

        // Take the first SIG_VOLUME elements from the prompt
        let n = signature.len().min(prompt_flat.len()).min(SIG_VOLUME);

        let mut score: f32 = 0.0;
        for i in 0..n {
            score += signature[i] * prompt_flat[i];
        }

        // Normalize by the product of L2 norms (cosine similarity)
        let sig_norm: f32 = signature.iter().take(n).map(|x| x * x).sum::<f32>().sqrt();
        let prompt_norm: f32 = prompt_flat.iter().take(n).map(|x| x * x).sum::<f32>().sqrt();

        if sig_norm > 1e-8 && prompt_norm > 1e-8 {
            score / (sig_norm * prompt_norm)
        } else {
            0.0
        }
    }

    /// Load a full `.coda` chunk into RAM as a flat vector of f32.
    ///
    /// Uses `MemoryMappedVault` (Module 38) to memory-map the file read-only.
    /// The OS loads only the accessed pages into physical RAM — the rest
    /// stays on disk. For a 5 GB file, only ~50 KB of the winning chunk
    /// is actually in physical RAM.
    fn load_full_chunk(path: &str) -> Result<Vec<f32>, String> {
        let vault = MemoryMappedVault::open(path)?;
        let tensor = vault.read_full_tensor()?;
        Ok(tensor.data)
    }

    /// Convert a text prompt to a `VisualTensor3D` using FNV-1a hashing.
    ///
    /// Each byte of the prompt is hashed through FNV-1a to produce a
    /// deterministic spectral fingerprint in 64×64×3 space.
    fn prompt_to_tensor(prompt: &str) -> VisualTensor3D {
        let total = DEFAULT_TENSOR_WIDTH * DEFAULT_TENSOR_HEIGHT * DEFAULT_TENSOR_DEPTH;
        let mut data = vec![0.0f32; total];

        if prompt.is_empty() {
            return VisualTensor3D::from_data(
                data,
                DEFAULT_TENSOR_WIDTH,
                DEFAULT_TENSOR_HEIGHT,
                DEFAULT_TENSOR_DEPTH,
            );
        }

        // FNV-1a hash chain: each byte influences the tensor elements
        let mut hash: u32 = 2166136261; // FNV offset basis
        let bytes = prompt.as_bytes();

        for i in 0..total {
            // Mix in the prompt bytes cyclically
            let byte = bytes[i % bytes.len()];
            hash ^= byte as u32;
            hash = hash.wrapping_mul(16777619); // FNV prime

            // Additional mixing for better distribution
            hash ^= hash >> 16;
            hash = hash.wrapping_mul(0x85ebca6b);
            hash ^= hash >> 13;

            // Map to [-1, 1] range
            data[i] = (hash as f32 / u32::MAX as f32) * 2.0 - 1.0;
        }

        VisualTensor3D::from_data(
            data,
            DEFAULT_TENSOR_WIDTH,
            DEFAULT_TENSOR_HEIGHT,
            DEFAULT_TENSOR_DEPTH,
        )
    }

    /// Decode the inference result into a human-readable string.
    ///
    /// Extracts dominant spectral frequencies and energy metrics
    /// from the FFT-convolved result tensor.
    fn decode_inference(result: &VisualTensor3D, chunk_path: &str) -> String {
        let chunk_name = Path::new(chunk_path)
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| chunk_path.to_string());

        // Compute energy metrics
        let total_energy: f32 = result.data.iter().map(|x| x * x).sum();
        let mean_energy = if !result.data.is_empty() {
            total_energy / result.data.len() as f32
        } else {
            0.0
        };

        // Find the top 3 dominant spectral components
        let mut indexed: Vec<(usize, f32)> = result
            .data
            .iter()
            .enumerate()
            .map(|(i, &v)| (i, v * v))
            .collect();
        indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let top1 = if indexed.len() > 0 { indexed[0].0 } else { 0 };
        let top2 = if indexed.len() > 1 { indexed[1].0 } else { 0 };
        let top3 = if indexed.len() > 2 { indexed[2].0 } else { 0 };

        format!(
            "Resultado RAG [chunk: {}] | Energía total: {:.4} | Energía media: {:.6} | \
             Frecuencias dominantes: [{}, {}, {}] | Coherencia: {:.4}",
            chunk_name,
            total_energy,
            mean_energy,
            top1,
            top2,
            top3,
            result.coherence_energy
        )
    }

    /// Count the number of `.coda` files in a directory without loading any.
    pub fn count_chunks(knowledge_dir: &str) -> usize {
        Self::list_coda_files(knowledge_dir).len()
    }

    /// Get a reference to the internal FourierEngine.
    pub fn fourier(&self) -> &FourierEngine {
        &self.fourier
    }
}

impl Default for HolographicRAG {
    fn default() -> Self {
        Self::new()
    }
}

// ═══════════════════════════════════════════════════════════════
//  Tests
// ═══════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write as IoWrite;

    /// Helper: create a temporary `.coda` file with the given data.
    fn create_test_coda(path: &str, data: &[f32]) {
        let mut file = fs::File::create(path).unwrap();
        file.write_all(b"CODA").unwrap(); // magic
        file.write_all(&1u32.to_le_bytes()).unwrap(); // version
        file.write_all(&(DEFAULT_TENSOR_WIDTH as u32).to_le_bytes()).unwrap();
        file.write_all(&(DEFAULT_TENSOR_HEIGHT as u32).to_le_bytes()).unwrap();
        file.write_all(&(DEFAULT_TENSOR_DEPTH as u32).to_le_bytes()).unwrap();
        for &val in data {
            file.write_all(&val.to_le_bytes()).unwrap();
        }
    }

    #[test]
    fn test_holographic_rag_new() {
        let rag = HolographicRAG::new();
        let test_input = vec![1.0, 0.0];
        assert!(!rag.fourier().forward_fft(&test_input).is_empty());
    }

    #[test]
    fn test_holographic_rag_default() {
        let rag = HolographicRAG::default();
        let _ = rag.fourier();
    }

    #[test]
    fn test_list_coda_files_empty() {
        let files = HolographicRAG::list_coda_files("/nonexistent_dir_12345");
        assert!(files.is_empty());
    }

    #[test]
    fn test_list_coda_files_with_files() {
        let test_dir = "/tmp/test_rag_list_coda";
        let _ = fs::remove_dir_all(test_dir);
        fs::create_dir_all(test_dir).unwrap();

        // Create some .coda files
        fs::write(format!("{}/chunk_0.coda", test_dir), b"CODA").unwrap();
        fs::write(format!("{}/chunk_1.coda", test_dir), b"CODA").unwrap();
        fs::write(format!("{}/not_coda.txt", test_dir), b"hello").unwrap();

        let files = HolographicRAG::list_coda_files(test_dir);
        assert_eq!(files.len(), 2);
        assert!(files[0].contains("chunk_0.coda"));
        assert!(files[1].contains("chunk_1.coda"));

        let _ = fs::remove_dir_all(test_dir);
    }

    #[test]
    fn test_prompt_to_tensor_deterministic() {
        let t1 = HolographicRAG::prompt_to_tensor("hello world");
        let t2 = HolographicRAG::prompt_to_tensor("hello world");
        assert_eq!(t1.data, t2.data);
    }

    #[test]
    fn test_prompt_to_tensor_different_prompts() {
        let t1 = HolographicRAG::prompt_to_tensor("gato");
        let t2 = HolographicRAG::prompt_to_tensor("perro");
        // Different prompts should produce different tensors (almost surely)
        assert_ne!(t1.data, t2.data);
    }

    #[test]
    fn test_prompt_to_tensor_dimensions() {
        let tensor = HolographicRAG::prompt_to_tensor("test");
        assert_eq!(tensor.width, 64);
        assert_eq!(tensor.height, 64);
        assert_eq!(tensor.depth, 3);
        assert_eq!(tensor.data.len(), 64 * 64 * 3);
    }

    #[test]
    fn test_spectral_correlation_identical() {
        let sig = vec![1.0, 0.5, -0.3, 0.8, 0.0, 0.0, 0.0, 0.0,
                       0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let tensor = VisualTensor3D::from_vec(
            sig.clone(), 4, 4, 1,
        );
        // Correlation of a vector with itself should be ~1.0 (cosine similarity)
        let score = HolographicRAG::spectral_correlation(&sig, &tensor);
        assert!(score > 0.99, "Self-correlation should be ~1.0, got {}", score);
    }

    #[test]
    fn test_spectral_correlation_orthogonal() {
        let sig = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                       0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        // Orthogonal vector
        let ortho_data = vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                              0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let tensor = VisualTensor3D::from_vec(ortho_data, 4, 4, 1);
        let score = HolographicRAG::spectral_correlation(&sig, &tensor);
        assert!(score.abs() < 0.01, "Orthogonal vectors should have ~0 correlation, got {}", score);
    }

    #[test]
    fn test_read_spectral_signature_valid() {
        let test_dir = "/tmp/test_rag_signature";
        let _ = fs::remove_dir_all(test_dir);
        fs::create_dir_all(test_dir).unwrap();

        // Create a valid .coda file
        let path = format!("{}/test.coda", test_dir);
        let volume = DEFAULT_TENSOR_WIDTH * DEFAULT_TENSOR_HEIGHT * DEFAULT_TENSOR_DEPTH;
        let data: Vec<f32> = (0..volume).map(|i| (i as f32 * 0.001).sin()).collect();
        create_test_coda(&path, &data);

        let sig = HolographicRAG::read_spectral_signature(&path);
        assert!(sig.is_ok(), "Failed to read signature: {:?}", sig.err());
        let sig_data = sig.unwrap();
        assert_eq!(sig_data.len(), SIG_VOLUME, "Signature should have {} floats", SIG_VOLUME);

        let _ = fs::remove_dir_all(test_dir);
    }

    #[test]
    fn test_read_spectral_signature_invalid_magic() {
        let test_dir = "/tmp/test_rag_bad_magic";
        let _ = fs::remove_dir_all(test_dir);
        fs::create_dir_all(test_dir).unwrap();

        let path = format!("{}/bad.coda", test_dir);
        let mut file = fs::File::create(&path).unwrap();
        file.write_all(b"XODA").unwrap(); // wrong magic
        file.write_all(&1u32.to_le_bytes()).unwrap();
        file.write_all(&64u32.to_le_bytes()).unwrap();
        file.write_all(&64u32.to_le_bytes()).unwrap();
        file.write_all(&3u32.to_le_bytes()).unwrap();

        let sig = HolographicRAG::read_spectral_signature(&path);
        assert!(sig.is_err());
        assert!(sig.unwrap_err().contains("inválida"));

        let _ = fs::remove_dir_all(test_dir);
    }

    #[test]
    fn test_load_full_chunk_valid() {
        let test_dir = "/tmp/test_rag_full_chunk";
        let _ = fs::remove_dir_all(test_dir);
        fs::create_dir_all(test_dir).unwrap();

        let path = format!("{}/test.coda", test_dir);
        let volume = DEFAULT_TENSOR_WIDTH * DEFAULT_TENSOR_HEIGHT * DEFAULT_TENSOR_DEPTH;
        let data: Vec<f32> = (0..volume).map(|i| (i as f32 * 0.01).cos()).collect();
        create_test_coda(&path, &data);

        let loaded = HolographicRAG::load_full_chunk(&path);
        assert!(loaded.is_ok(), "Failed to load chunk: {:?}", loaded.err());
        let loaded_data = loaded.unwrap();
        assert_eq!(loaded_data.len(), volume);

        // Verify data integrity (first few values)
        for i in 0..10.min(data.len()) {
            assert!((loaded_data[i] - data[i]).abs() < 1e-6,
                "Data mismatch at index {}: expected {}, got {}",
                i, data[i], loaded_data[i]);
        }

        let _ = fs::remove_dir_all(test_dir);
    }

    #[test]
    fn test_retrieve_relevant_chunk_empty_dir() {
        let rag = HolographicRAG::new();
        let prompt = VisualTensor3D::new(64, 64, 3);
        let result = rag.retrieve_relevant_chunk(&prompt, "/nonexistent_rag_dir_99999");
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("No se encontraron"));
    }

    #[test]
    fn test_retrieve_relevant_chunk_with_files() {
        let test_dir = "/tmp/test_rag_retrieve";
        let _ = fs::remove_dir_all(test_dir);
        fs::create_dir_all(test_dir).unwrap();

        // Create 3 .coda files with different data
        let volume = DEFAULT_TENSOR_WIDTH * DEFAULT_TENSOR_HEIGHT * DEFAULT_TENSOR_DEPTH;

        // chunk_0: all 0.1
        let data0: Vec<f32> = vec![0.1; volume];
        create_test_coda(&format!("{}/chunk_0.coda", test_dir), &data0);

        // chunk_1: pattern that will have higher correlation
        let data1: Vec<f32> = (0..volume).map(|i| ((i as f32 * 0.1).sin() * 0.5 + 0.5)).collect();
        create_test_coda(&format!("{}/chunk_1.coda", test_dir), &data1);

        // chunk_2: all -0.1
        let data2: Vec<f32> = vec![-0.1; volume];
        create_test_coda(&format!("{}/chunk_2.coda", test_dir), &data2);

        let rag = HolographicRAG::new();
        let prompt = VisualTensor3D::from_data(
            (0..volume).map(|i| ((i as f32 * 0.1).sin())).collect(),
            64, 64, 3,
        );

        let result = rag.retrieve_relevant_chunk(&prompt, test_dir);
        assert!(result.is_ok(), "retrieve failed: {:?}", result.err());

        let (path, tensor) = result.unwrap();
        assert!(path.contains("chunk_"));
        assert_eq!(tensor.width, 64);
        assert_eq!(tensor.height, 64);
        assert_eq!(tensor.depth, 3);
        assert_eq!(tensor.data.len(), volume);

        let _ = fs::remove_dir_all(test_dir);
    }

    #[test]
    fn test_count_chunks() {
        let test_dir = "/tmp/test_rag_count";
        let _ = fs::remove_dir_all(test_dir);
        fs::create_dir_all(test_dir).unwrap();

        fs::write(format!("{}/a.coda", test_dir), b"CODA").unwrap();
        fs::write(format!("{}/b.coda", test_dir), b"CODA").unwrap();
        fs::write(format!("{}/c.txt", test_dir), b"hello").unwrap();

        assert_eq!(HolographicRAG::count_chunks(test_dir), 2);

        let _ = fs::remove_dir_all(test_dir);
    }

    #[test]
    fn test_decode_inference() {
        let tensor = VisualTensor3D::new(64, 64, 3);
        let result = HolographicRAG::decode_inference(&tensor, "test_chunk.coda");
        assert!(result.contains("test_chunk.coda"));
        assert!(result.contains("Energía total"));
    }

    #[test]
    fn test_query_with_rag_integration() {
        let test_dir = "/tmp/test_rag_query";
        let _ = fs::remove_dir_all(test_dir);
        fs::create_dir_all(test_dir).unwrap();

        // Create a .coda file
        let volume = DEFAULT_TENSOR_WIDTH * DEFAULT_TENSOR_HEIGHT * DEFAULT_TENSOR_DEPTH;
        let data: Vec<f32> = (0..volume).map(|i| (i as f32 * 0.01).sin()).collect();
        create_test_coda(&format!("{}/knowledge.coda", test_dir), &data);

        let rag = HolographicRAG::new();
        let result = rag.query_with_rag("¿Qué es la inteligencia artificial?", test_dir);
        assert!(result.is_ok(), "query_with_rag failed: {:?}", result.err());

        let response = result.unwrap();
        assert!(response.contains("Resultado RAG"));
        assert!(response.contains("knowledge.coda"));

        let _ = fs::remove_dir_all(test_dir);
    }
}

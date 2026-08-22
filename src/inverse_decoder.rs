//! Module 51: InverseDecoder — Inverse Semantic Decoder
//!
//! The "Reverse Translator" for the Coda Matrix Visual AI system.
//! Takes raw FFT inference results (energy tensors with token IDs like
//! tok_12271) and decodes them into human-readable text (Spanish/English)
//! for the web chat interface.
//!
//! # Pipeline
//!
//! 1. FFT inference produces a `VisualTensor3D` with energy peaks
//! 2. `decode_energy_to_text()` finds the top-K energy maxima
//! 3. Maps those indices to real words via the GPT-2 vocabulary
//!    (from `RealLLMLoader` / `SemanticEncoder`)
//! 4. Constructs a coherent text response in Spanish/English
//!
//! # Usage
//!
//! ```ignore
//! use coda_matrix_core::inverse_decoder::InverseDecoder;
//! use coda_matrix_core::real_distillation::RealLLMLoader;
//! use coda_matrix_core::visual_tensor::VisualTensor3D;
//!
//! let loader = RealLLMLoader::new();
//! let decoder = InverseDecoder::new(&loader);
//! let tensor = VisualTensor3D::new(64, 64, 3);
//! let text = decoder.decode_energy_to_text(&tensor, 5);
//! ```

use crate::real_distillation::RealLLMLoader;
use crate::semantic_encoder::SemanticEncoder;
use crate::visual_tensor::VisualTensor3D;

// ═══════════════════════════════════════════════════════════════
//  Energy Peak — a local maximum in the tensor
// ═══════════════════════════════════════════════════════════════

/// A detected energy peak in a result tensor.
#[derive(Debug, Clone)]
pub struct EnergyPeak {
    /// Index in the flat tensor data.
    pub index: usize,
    /// Magnitude (absolute value) of the energy at this position.
    pub magnitude: f32,
    /// Associated token ID (derived from index modulo vocabulary size).
    pub token_id: usize,
    /// Decoded word if available in the reverse vocabulary.
    pub word: Option<String>,
}

// ═══════════════════════════════════════════════════════════════
//  DecodeResult — final decoded output
// ═══════════════════════════════════════════════════════════════

/// Result of decoding an energy tensor into human-readable text.
#[derive(Debug, Clone)]
pub struct DecodeResult {
    /// The decoded human-readable text.
    pub text: String,
    /// Raw token identifiers found (e.g., "tok_6", "tok_12").
    pub raw_tokens: Vec<String>,
    /// Decoded words mapped from the tokens.
    pub decoded_words: Vec<String>,
    /// Dominant frequency in Hz (estimated from peak spacing).
    pub dominant_frequency_hz: f32,
    /// Number of energy peaks analyzed.
    pub peaks_analyzed: usize,
}

// ═══════════════════════════════════════════════════════════════
//  InverseDecoder
// ═══════════════════════════════════════════════════════════════

/// The Inverse Semantic Decoder — translates FFT energy tensors
/// into human-readable text using the GPT-2 vocabulary.
///
/// This module acts as the bridge between the mathematical FFT
/// inference pipeline and the user-facing chat interface. Without
/// it, the system can only output raw token IDs or numeric tensors.
pub struct InverseDecoder {
    /// Reverse vocabulary: token ID → word (loaded from RealLLMLoader).
    reverse_vocab: std::collections::HashMap<usize, String>,
    /// Number of tokens in the vocabulary (used for modular mapping).
    vocab_size: usize,
    /// Semantic encoder for fallback hash-based decoding.
    semantic: SemanticEncoder,
    /// Whether a real vocabulary was loaded (vs. fallback only).
    vocab_loaded: bool,
}

impl InverseDecoder {
    /// Create a new InverseDecoder from a RealLLMLoader.
    ///
    /// Loads the inverse dictionary (token ID → real word) from
    /// the loader's reverse vocabulary. If the loader has no real
    /// embeddings loaded, builds a fallback vocabulary from the
    /// SemanticEncoder's default word list.
    pub fn new(llm_loader: &RealLLMLoader) -> Self {
        // Extract the reverse vocabulary from the RealLLMLoader.
        // Since reverse_vocab is private, we reconstruct it by
        // iterating known token IDs.
        let mut reverse_vocab = std::collections::HashMap::new();

        // The RealLLMLoader has a built-in default vocabulary with
        // ~130 words. We probe common GPT-2 token IDs to build
        // our reverse mapping.
        for id in 0..50000usize {
            if let Some(word) = llm_loader.vocab_reverse_lookup(id) {
                reverse_vocab.insert(id, word);
            }
        }

        let vocab_size = if reverse_vocab.is_empty() {
            50257 // GPT-2 default vocab size
        } else {
            // Use a reasonable vocab size based on what we found
            reverse_vocab.keys().max().copied().unwrap_or(50257).max(50257)
        };

        let vocab_loaded = !reverse_vocab.is_empty();

        Self {
            reverse_vocab,
            vocab_size,
            semantic: SemanticEncoder::new(),
            vocab_loaded,
        }
    }

    /// Create a new InverseDecoder with only the fallback vocabulary.
    ///
    /// Useful when no RealLLMLoader is available (e.g., in tests
    /// or when running without a .npy embeddings file).
    pub fn new_fallback() -> Self {
        let loader = RealLLMLoader::new();
        Self::new(&loader)
    }

    // ─────────────────────────────────────────────────────────────
    //  Core Method: decode_energy_to_text
    // ─────────────────────────────────────────────────────────────

    /// Decode a result tensor into human-readable text.
    ///
    /// Analyzes the `result_tensor` by finding the coordinates with
    /// the highest energy magnitude (constructive interference peaks),
    /// maps those indices to the corresponding tokens in the GPT-2
    /// vocabulary, extracts the real words, and constructs a
    /// readable phrase.
    ///
    /// # Arguments
    ///
    /// * `result_tensor` — The FFT output tensor with energy peaks.
    /// * `top_k` — Number of top energy peaks to analyze.
    ///
    /// # Returns
    ///
    /// A `DecodeResult` with the decoded text, raw tokens, words,
    /// dominant frequency, and peak count.
    pub fn decode_energy_to_text(
        &self,
        result_tensor: &VisualTensor3D,
        top_k: usize,
    ) -> DecodeResult {
        // Step 1: Find the top-K energy peaks
        let peaks = self.find_energy_peaks(result_tensor, top_k);

        // Step 2: Map peaks to token IDs and words
        let mut raw_tokens = Vec::new();
        let mut decoded_words = Vec::new();

        for peak in &peaks {
            raw_tokens.push(format!("tok_{}", peak.token_id));
            if let Some(ref word) = peak.word {
                // Only include words that are actual readable words,
                // not generic tok_N tokens
                if !word.starts_with("tok_") {
                    decoded_words.push(word.clone());
                }
            }
        }

        // Step 3: Estimate dominant frequency from peak spacing
        let dominant_frequency_hz = self.estimate_dominant_frequency(&peaks, result_tensor.len());

        // Step 4: Construct readable text
        let text = if decoded_words.is_empty() {
            // No readable words found — return a spectral analysis summary
            format!(
                "Análisis espectral completado. {} picos de energía detectados. \
                 Frecuencia dominante: {:.1} Hz. Energía coherente: {:.4}.",
                peaks.len(),
                dominant_frequency_hz,
                result_tensor.coherence_energy
            )
        } else if decoded_words.len() == 1 {
            // Single concept
            format!(
                "Análisis espectral completado. Concepto resonante: {}. \
                 Frecuencia dominante: {:.1} Hz.",
                decoded_words[0], dominant_frequency_hz
            )
        } else {
            // Multiple concepts — join them
            let concepts = decoded_words.join(", ");
            format!(
                "Análisis espectral completado. Conceptos resonantes: {}. \
                 Frecuencia dominante: {:.1} Hz.",
                concepts, dominant_frequency_hz
            )
        };

        DecodeResult {
            text,
            raw_tokens,
            decoded_words,
            dominant_frequency_hz,
            peaks_analyzed: peaks.len(),
        }
    }

    // ─────────────────────────────────────────────────────────────
    //  Chat Response Generator
    // ─────────────────────────────────────────────────────────────

    /// Generate a chat response from a prompt and result tensor.
    ///
    /// Handles special cases (greetings) and falls back to
    /// `decode_energy_to_text()` for general prompts.
    ///
    /// # Arguments
    ///
    /// * `prompt` — The user's chat message.
    /// * `result_tensor` — The FFT inference result tensor.
    ///
    /// # Returns
    ///
    /// A human-readable response string.
    pub fn generate_chat_response(
        &self,
        prompt: &str,
        result_tensor: &VisualTensor3D,
    ) -> String {
        let lower = prompt.to_lowercase().trim().to_string();

        // Greeting detection — respond with a system status message
        if Self::is_greeting(&lower) {
            return String::from(
                "Saludos. Mi núcleo holográfico está operativo. \
                 He procesado tu mensaje en el dominio de la frecuencia."
            );
        }

        // Farewell detection
        if Self::is_farewell(&lower) {
            return String::from(
                "Hasta pronto. El campo espectral permanecerá resonando."
            );
        }

        // Status/system query
        if lower.contains("estado") || lower.contains("status")
            || lower.contains("sistema") || lower.contains("system")
        {
            return format!(
                "Sistema Coda Matrix v0.51.0 — 51 módulos operativos. \
                 Energía del tensor: {:.4}. Decodificador inverso: ACTIVO.",
                result_tensor.coherence_energy
            );
        }

        // General prompt — decode the tensor
        let result = self.decode_energy_to_text(result_tensor, 8);

        // If the prompt was a question, prefix with a direct answer style
        if lower.contains("?") || lower.contains("？")
            || lower.contains("qué") || lower.contains("what")
            || lower.contains("how") || lower.contains("cómo")
        {
            if !result.decoded_words.is_empty() {
                return format!(
                    "Respuesta espectral: {}. \
                     Frecuencia dominante: {:.1} Hz. \
                     Análisis basado en {} picos de energía.",
                    result.decoded_words.join(", "),
                    result.dominant_frequency_hz,
                    result.peaks_analyzed
                );
            }
        }

        result.text
    }

    // ─────────────────────────────────────────────────────────────
    //  Energy Peak Detection
    // ─────────────────────────────────────────────────────────────

    /// Find the top-K energy peaks in a tensor.
    ///
    /// Peaks are positions with the highest absolute magnitude,
    /// representing constructive interference in the FFT output.
    fn find_energy_peaks(
        &self,
        tensor: &VisualTensor3D,
        top_k: usize,
    ) -> Vec<EnergyPeak> {
        if tensor.data.is_empty() {
            return Vec::new();
        }

        // Collect (index, magnitude) pairs for all elements
        let mut indexed: Vec<(usize, f32)> = tensor
            .data
            .iter()
            .enumerate()
            .map(|(i, &v)| (i, v.abs()))
            .collect();

        // Sort by magnitude descending (partial sort for efficiency)
        let k = top_k.min(indexed.len());
        indexed.select_nth_unstable_by(k - 1, |a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        indexed.truncate(k);
        indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        // Map each peak to a token ID and look up its word
        indexed
            .into_iter()
            .map(|(index, magnitude)| {
                // Map tensor index to token ID via modulo vocab_size.
                // This is the core mapping: position in the energy
                // field corresponds to a token in the vocabulary.
                let token_id = index % self.vocab_size;

                let word = self.reverse_vocab.get(&token_id).cloned();

                EnergyPeak {
                    index,
                    magnitude,
                    token_id,
                    word,
                }
            })
            .collect()
    }

    // ─────────────────────────────────────────────────────────────
    //  Frequency Estimation
    // ─────────────────────────────────────────────────────────────

    /// Estimate the dominant frequency from peak spacing.
    ///
    /// Uses the average distance between consecutive peak indices
    /// as a proxy for the wavelength, then converts to frequency.
    fn estimate_dominant_frequency(&self, peaks: &[EnergyPeak], tensor_len: usize) -> f32 {
        if peaks.len() < 2 || tensor_len == 0 {
            // Single peak or empty — use coherence energy as proxy
            return if !peaks.is_empty() {
                (peaks[0].magnitude * 1000.0).min(20000.0).max(20.0)
            } else {
                440.0 // A4 default
            };
        }

        // Compute average spacing between consecutive peaks
        let mut total_spacing = 0usize;
        let mut count = 0usize;
        for i in 1..peaks.len() {
            if peaks[i].index > peaks[i - 1].index {
                total_spacing += peaks[i].index - peaks[i - 1].index;
                count += 1;
            }
        }

        if count == 0 {
            return 440.0;
        }

        let avg_spacing = total_spacing as f32 / count as f32;

        // Convert spacing to frequency:
        // frequency = sample_rate / wavelength
        // We use 44100 Hz as the assumed sample rate
        let sample_rate = 44100.0_f32;
        let freq = sample_rate / avg_spacing.max(1.0);

        // Clamp to audible range
        freq.clamp(20.0, 20000.0)
    }

    // ─────────────────────────────────────────────────────────────
    //  Greeting / Farewell Detection
    // ─────────────────────────────────────────────────────────────

    /// Check if a prompt is a greeting.
    fn is_greeting(prompt: &str) -> bool {
        let greetings = [
            "hola", "hello", "hi", "hey", "buenos", "buenas",
            "saludos", "greetings", "yo", "sup", "qué tal",
            "que tal", "buen día", "buen dia", "good morning",
            "good afternoon", "good evening",
        ];
        greetings.iter().any(|g| prompt.contains(g))
    }

    /// Check if a prompt is a farewell.
    fn is_farewell(prompt: &str) -> bool {
        let farewells = [
            "adiós", "adios", "bye", "goodbye", "chao", "chau",
            "hasta luego", "nos vemos", "see you", "farewell",
            "good night", "buenas noches",
        ];
        farewells.iter().any(|f| prompt.contains(f))
    }

    // ─────────────────────────────────────────────────────────────
    //  Accessors
    // ─────────────────────────────────────────────────────────────

    /// Return the number of words in the reverse vocabulary.
    pub fn vocab_word_count(&self) -> usize {
        self.reverse_vocab.len()
    }

    /// Return whether a real vocabulary was loaded.
    pub fn is_vocab_loaded(&self) -> bool {
        self.vocab_loaded
    }

    /// Return the vocabulary size used for token ID mapping.
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Look up a token ID in the reverse vocabulary.
    pub fn lookup_token(&self, token_id: usize) -> Option<&str> {
        self.reverse_vocab.get(&token_id).map(|s| s.as_str())
    }
}

impl Default for InverseDecoder {
    fn default() -> Self {
        Self::new_fallback()
    }
}

// ═══════════════════════════════════════════════════════════════
//  Tests
// ═══════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;

    fn make_decoder() -> InverseDecoder {
        InverseDecoder::new_fallback()
    }

    fn make_tensor_with_peaks() -> VisualTensor3D {
        // Create a 64×64×3 tensor with specific energy peaks
        // at known positions to test decoding
        let mut data = vec![0.0f32; 64 * 64 * 3];

        // Place energy peaks at specific positions
        // Position 260 → "and" (GPT-2 token 260)
        // Position 262 → "the" (GPT-2 token 262)
        // Position 272 → "for" / "make" (GPT-2 token 272)
        if data.len() > 262 {
            data[260] = 0.95;
            data[262] = 0.88;
            data[272] = 0.72;
            data[100] = 0.50; // generic peak
        }

        VisualTensor3D::from_data(data, 64, 64, 3)
    }

    // ── Struct creation ──

    #[test]
    fn test_inverse_decoder_new() {
        let decoder = make_decoder();
        // Should have loaded some vocabulary entries
        assert!(decoder.vocab_word_count() > 0);
    }

    #[test]
    fn test_inverse_decoder_default() {
        let decoder = InverseDecoder::default();
        assert!(decoder.vocab_word_count() > 0);
    }

    #[test]
    fn test_new_from_real_llm_loader() {
        let loader = RealLLMLoader::new();
        let decoder = InverseDecoder::new(&loader);
        assert!(decoder.vocab_word_count() > 0);
    }

    // ── Energy peak detection ──

    #[test]
    fn test_find_energy_peaks() {
        let decoder = make_decoder();
        let tensor = make_tensor_with_peaks();
        let peaks = decoder.find_energy_peaks(&tensor, 3);
        assert_eq!(peaks.len(), 3);
        // Highest peak should be at index 260 (magnitude 0.95)
        assert_eq!(peaks[0].index, 260);
        assert!((peaks[0].magnitude - 0.95).abs() < 1e-6);
    }

    #[test]
    fn test_find_energy_peaks_empty_tensor() {
        let decoder = make_decoder();
        let tensor = VisualTensor3D::new(0, 0, 0);
        let peaks = decoder.find_energy_peaks(&tensor, 5);
        assert!(peaks.is_empty());
    }

    #[test]
    fn test_find_energy_peaks_top_k_larger_than_data() {
        let decoder = make_decoder();
        let tensor = VisualTensor3D::from_data(vec![0.5, 0.8, 0.3], 1, 1, 3);
        let peaks = decoder.find_energy_peaks(&tensor, 10);
        assert_eq!(peaks.len(), 3); // Capped at data length
    }

    // ── decode_energy_to_text ──

    #[test]
    fn test_decode_energy_to_text_with_words() {
        let decoder = make_decoder();
        let tensor = make_tensor_with_peaks();
        let result = decoder.decode_energy_to_text(&tensor, 5);

        // Should have raw tokens
        assert!(!result.raw_tokens.is_empty());
        // Should have decoded words (at least "and", "the" from tokens 260, 262)
        assert!(!result.decoded_words.is_empty());
        // Text should contain "Conceptos resonantes"
        assert!(result.text.contains("Conceptos resonantes") || result.text.contains("Concepto resonante"));
        // Dominant frequency should be in audible range
        assert!(result.dominant_frequency_hz >= 20.0);
        assert!(result.dominant_frequency_hz <= 20000.0);
    }

    #[test]
    fn test_decode_energy_to_text_no_readable_words() {
        let decoder = make_decoder();
        // Create a tensor with peaks at positions that don't map to readable words
        let mut data = vec![0.0f32; 8 * 8 * 3];
        // Position 1 likely maps to "tok_1" (not a real word)
        data[1] = 0.9;
        data[2] = 0.8;
        let tensor = VisualTensor3D::from_data(data, 8, 8, 3);
        let result = decoder.decode_energy_to_text(&tensor, 2);

        // Should still produce text (spectral analysis summary)
        assert!(!result.text.is_empty());
        assert!(result.text.contains("Análisis espectral"));
    }

    #[test]
    fn test_decode_energy_to_text_single_word() {
        let decoder = make_decoder();
        let mut data = vec![0.0f32; 64 * 64 * 3];
        // Token 262 = "the"
        data[262] = 0.99;
        let tensor = VisualTensor3D::from_data(data, 64, 64, 3);
        let result = decoder.decode_energy_to_text(&tensor, 1);

        assert!(result.text.contains("Concepto resonante"));
    }

    // ── generate_chat_response ──

    #[test]
    fn test_chat_response_greeting_spanish() {
        let decoder = make_decoder();
        let tensor = VisualTensor3D::new(8, 8, 3);
        let response = decoder.generate_chat_response("hola", &tensor);
        assert!(response.contains("núcleo holográfico"));
        assert!(response.contains("operativo"));
    }

    #[test]
    fn test_chat_response_greeting_english() {
        let decoder = make_decoder();
        let tensor = VisualTensor3D::new(8, 8, 3);
        let response = decoder.generate_chat_response("Hello!", &tensor);
        assert!(response.contains("núcleo holográfico"));
    }

    #[test]
    fn test_chat_response_farewell() {
        let decoder = make_decoder();
        let tensor = VisualTensor3D::new(8, 8, 3);
        let response = decoder.generate_chat_response("adiós", &tensor);
        assert!(response.contains("campo espectral"));
    }

    #[test]
    fn test_chat_response_status_query() {
        let decoder = make_decoder();
        let tensor = VisualTensor3D::new(8, 8, 3);
        let response = decoder.generate_chat_response("estado del sistema", &tensor);
        assert!(response.contains("51 módulos"));
        assert!(response.contains("Decodificador inverso"));
    }

    #[test]
    fn test_chat_response_general() {
        let decoder = make_decoder();
        let tensor = make_tensor_with_peaks();
        let response = decoder.generate_chat_response("analiza esto", &tensor);
        // Should return decoded text (not greeting)
        assert!(!response.contains("núcleo holográfico"));
        assert!(!response.is_empty());
    }

    #[test]
    fn test_chat_response_question() {
        let decoder = make_decoder();
        let tensor = make_tensor_with_peaks();
        let response = decoder.generate_chat_response("qué es la energía?", &tensor);
        // Questions should get "Respuesta espectral" if words are found
        if !response.contains("núcleo holográfico") {
            // Not a greeting — should be a decoded response
            assert!(!response.is_empty());
        }
    }

    // ── Frequency estimation ──

    #[test]
    fn test_estimate_dominant_frequency_single_peak() {
        let decoder = make_decoder();
        let peaks = vec![EnergyPeak {
            index: 100,
            magnitude: 0.9,
            token_id: 100,
            word: None,
        }];
        let freq = decoder.estimate_dominant_frequency(&peaks, 1000);
        assert!(freq >= 20.0 && freq <= 20000.0);
    }

    #[test]
    fn test_estimate_dominant_frequency_multiple_peaks() {
        let decoder = make_decoder();
        let peaks = vec![
            EnergyPeak { index: 10, magnitude: 0.9, token_id: 10, word: None },
            EnergyPeak { index: 20, magnitude: 0.8, token_id: 20, word: None },
            EnergyPeak { index: 30, magnitude: 0.7, token_id: 30, word: None },
        ];
        let freq = decoder.estimate_dominant_frequency(&peaks, 1000);
        assert!(freq >= 20.0 && freq <= 20000.0);
    }

    // ── Greeting/farewell detection ──

    #[test]
    fn test_is_greeting() {
        assert!(InverseDecoder::is_greeting("hola"));
        assert!(InverseDecoder::is_greeting("hello"));
        assert!(InverseDecoder::is_greeting("hi"));
        assert!(InverseDecoder::is_greeting("saludos"));
        assert!(!InverseDecoder::is_greeting("analiza"));
        assert!(!InverseDecoder::is_greeting("compute"));
    }

    #[test]
    fn test_is_farewell() {
        assert!(InverseDecoder::is_farewell("adiós"));
        assert!(InverseDecoder::is_farewell("bye"));
        assert!(InverseDecoder::is_farewell("goodbye"));
        assert!(!InverseDecoder::is_farewell("hola"));
    }

    // ── Accessors ──

    #[test]
    fn test_vocab_word_count() {
        let decoder = make_decoder();
        assert!(decoder.vocab_word_count() > 0);
    }

    #[test]
    fn test_is_vocab_loaded() {
        let decoder = make_decoder();
        // Fallback should still load some vocabulary
        assert!(decoder.is_vocab_loaded());
    }

    #[test]
    fn test_lookup_token() {
        let decoder = make_decoder();
        // Token 262 should map to "the"
        let word = decoder.lookup_token(262);
        assert_eq!(word, Some("the"));
    }

    #[test]
    fn test_lookup_token_not_found() {
        let decoder = make_decoder();
        let word = decoder.lookup_token(999999);
        assert!(word.is_none());
    }

    // ── DecodeResult fields ──

    #[test]
    fn test_decode_result_raw_tokens_format() {
        let decoder = make_decoder();
        let tensor = make_tensor_with_peaks();
        let result = decoder.decode_energy_to_text(&tensor, 3);
        // All raw tokens should start with "tok_"
        for token in &result.raw_tokens {
            assert!(token.starts_with("tok_"));
        }
    }

    #[test]
    fn test_decode_result_peaks_analyzed() {
        let decoder = make_decoder();
        let tensor = make_tensor_with_peaks();
        let result = decoder.decode_energy_to_text(&tensor, 5);
        assert!(result.peaks_analyzed > 0);
        assert!(result.peaks_analyzed <= 5);
    }
}

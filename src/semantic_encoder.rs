//! Module 4: SemanticEncoder — Hash-based semantic encoding and text decomposition.
//!
//! IMPORTANT: Module 23 (semantic_mutator) uses this encoder for
//! representation learning and semantic drift operations.

/// Encoder that maps text to fixed-dimensional vector representations
/// and provides similarity computation between encodings.
#[derive(Debug, Clone)]
pub struct SemanticEncoder {
    /// Dimensionality of the encoding space.
    dimension: usize,
    /// Seed for hash-based encoding determinism.
    seed: u64,
}

impl SemanticEncoder {
    /// Create a new encoder with a default 128-dimensional space.
    pub fn new() -> Self {
        Self {
            dimension: 128,
            seed: 0xC0DA_C0DE_1337_u64, // magic seed constant
        }
    }

    /// Create an encoder with a custom dimension and seed.
    pub fn with_params(dimension: usize, seed: u64) -> Self {
        Self { dimension, seed }
    }

    /// Encode a text string into a fixed-dimensional vector using hash-based features.
    ///
    /// Each character and bigram contributes to different dimensions via hashing,
    /// producing a deterministic but distributed representation.
    pub fn encode(&self, text: &str) -> Vec<f32> {
        let mut vec = vec![0.0f32; self.dimension];
        let chars: Vec<char> = text.chars().collect();

        // Unigram features
        for (i, &ch) in chars.iter().enumerate() {
            let hash = self.hash_char(ch, i as u64);
            let dim = (hash as usize) % self.dimension;
            vec[dim] += (hash as f32).sin() / (1.0 + i as f32);
        }

        // Bigram features
        for i in 0..chars.len().saturating_sub(1) {
            let hash = self.hash_bigram(chars[i], chars[i + 1], i as u64);
            let dim = (hash as usize) % self.dimension;
            vec[dim] += (hash as f32).cos() * 0.5 / (1.0 + i as f32);
        }

        // Normalize to unit length
        let norm: f32 = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 1e-10 {
            for elem in vec.iter_mut() {
                *elem /= norm;
            }
        }

        vec
    }

    /// Decompose text into sub-semantic fragments by splitting on
    /// punctuation marks and common conjunctions.
    pub fn decompose(&self, text: &str) -> Vec<String> {
        let conjunctions = [" and ", " or ", " but ", " nor ", " yet ", " so ", " for "];

        let mut result: Vec<String> = Vec::new();
        let mut current = String::new();

        let chars: Vec<char> = text.chars().collect();
        let mut i = 0;

        while i < chars.len() {
            let mut matched_conjunction = false;

            // Check for conjunctions
            for conj in &conjunctions {
                let conj_chars: Vec<char> = conj.chars().collect();
                if i + conj_chars.len() <= chars.len() {
                    let slice: String = chars[i..i + conj_chars.len()].iter().collect();
                    if slice == *conj {
                        if !current.trim().is_empty() {
                            result.push(current.trim().to_string());
                        }
                        current.clear();
                        i += conj_chars.len();
                        matched_conjunction = true;
                        break;
                    }
                }
            }

            if !matched_conjunction {
                let ch = chars[i];
                if ch == '.' || ch == ',' || ch == ';' || ch == ':' || ch == '!' || ch == '?' {
                    if !current.trim().is_empty() {
                        result.push(current.trim().to_string());
                    }
                    current.clear();
                } else {
                    current.push(ch);
                }
                i += 1;
            }
        }

        if !current.trim().is_empty() {
            result.push(current.trim().to_string());
        }

        result
    }

    /// Compute cosine similarity between two encoded vectors.
    ///
    /// Returns a value in [-1, 1], where 1 indicates identical direction.
    pub fn similarity(&self, a: &Vec<f32>, b: &Vec<f32>) -> f32 {
        if a.len() != b.len() || a.is_empty() {
            return 0.0;
        }

        let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();

        let denom = norm_a * norm_b;
        if denom < 1e-10 {
            return 0.0;
        }

        (dot / denom).clamp(-1.0, 1.0)
    }

    /// Simple deterministic hash combining a character with position.
    fn hash_char(&self, ch: char, pos: u64) -> u64 {
        let mut h = self.seed;
        h = h.wrapping_mul(0x5851F42D4C957F2D);
        h ^= (ch as u64).wrapping_mul(0x2545F4914F6CDD1D);
        h ^= pos.wrapping_mul(0x9E3779B97F4A7C15);
        h = h.wrapping_mul(0x5851F42D4C957F2D);
        h ^= h >> 33;
        h
    }

    /// Hash combining two characters (bigram) with position.
    fn hash_bigram(&self, a: char, b: char, pos: u64) -> u64 {
        let mut h = self.seed ^ 0xBEEF;
        h = h.wrapping_mul(0x5851F42D4C957F2D);
        h ^= (a as u64).wrapping_mul(0x2545F4914F6CDD1D);
        h = h.wrapping_mul(0x5851F42D4C957F2D);
        h ^= (b as u64).wrapping_mul(0x9E3779B97F4A7C15);
        h ^= pos.wrapping_mul(0x123456789ABCDEF0);
        h ^= h >> 33;
        h
    }

    /// Return the encoding dimension.
    pub fn dimension(&self) -> usize {
        self.dimension
    }
}

impl Default for SemanticEncoder {
    fn default() -> Self {
        Self::new()
    }
}

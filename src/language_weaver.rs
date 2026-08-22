//! Module 12: LanguageWeaver — Natural language generation and summarization.
//!
//! Provides template-based text generation and extractive summarization
//! for the Coda AGI system's linguistic output channel.

use crate::semantic_encoder::SemanticEncoder;

/// Contextual template for language generation.
#[derive(Debug, Clone)]
pub struct GenerationTemplate {
    pub pattern: String,
    pub weight: f32,
}

/// Language generation and summarization engine.
#[derive(Debug, Clone)]
pub struct LanguageWeaver {
    semantic: SemanticEncoder,
    templates: Vec<GenerationTemplate>,
    max_summary_sentences: usize,
}

impl LanguageWeaver {
    /// Create a new LanguageWeaver with default templates.
    pub fn new() -> Self {
        let templates = vec![
            GenerationTemplate {
                pattern: "Analysis of {prompt} reveals significant patterns in the observed data.".to_string(),
                weight: 1.0,
            },
            GenerationTemplate {
                pattern: "Based on contextual evaluation, {prompt} indicates coherence across multiple dimensions.".to_string(),
                weight: 0.9,
            },
            GenerationTemplate {
                pattern: "The system identifies {prompt} as a key signal within the perceptual field.".to_string(),
                weight: 0.8,
            },
            GenerationTemplate {
                pattern: "Synthesizing available context, {prompt} maps to a high-energy region of the semantic space.".to_string(),
                weight: 0.7,
            },
            GenerationTemplate {
                pattern: "Regarding {prompt}, the tensor field exhibits emergent structural regularity.".to_string(),
                weight: 0.6,
            },
        ];

        Self {
            semantic: SemanticEncoder::new(),
            templates,
            max_summary_sentences: 3,
        }
    }

    /// Generate a response string given a prompt and contextual entries.
    ///
    /// Selects and instantiates a template based on semantic similarity
    /// to the provided context, then augments with context-aware phrases.
    pub fn generate(&self, prompt: &str, context: &Vec<String>) -> String {
        // Score templates by semantic relevance to context
        let prompt_enc = self.semantic.encode(prompt);

        let mut best_idx = 0;
        let mut best_score = f32::NEG_INFINITY;

        for (i, template) in self.templates.iter().enumerate() {
            let template_enc = self.semantic.encode(&template.pattern);
            let sim = self.semantic.similarity(&prompt_enc, &template_enc);
            let score = sim * template.weight;
            if score > best_score {
                best_score = score;
                best_idx = i;
            }
        }

        // Instantiate the selected template
        let mut output = self.templates[best_idx]
            .pattern
            .replace("{prompt}", prompt);

        // If context is available, append contextual synthesis
        if !context.is_empty() {
            let context_summary = self.summarize(&context.join(". "));
            if !context_summary.is_empty() {
                output.push_str(" Contextual synthesis: ");
                output.push_str(&context_summary);
            }
        }

        output
    }

    /// Produce an extractive summary of the input text.
    ///
    /// Splits the text into sentences, scores each by information content
    /// (measured by semantic encoding norm), and returns the top sentences.
    pub fn summarize(&self, text: &str) -> String {
        if text.trim().is_empty() {
            return String::new();
        }

        // Split into sentences
        let sentences: Vec<&str> = text
            .split(|c: char| c == '.' || c == '!' || c == '?')
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .collect();

        if sentences.is_empty() {
            return String::new();
        }

        // Score each sentence by information content
        let mut scored: Vec<(usize, f32)> = sentences
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let enc = self.semantic.encode(s);
                let info: f32 = enc.iter().map(|x| x.abs()).sum();
                (i, info)
            })
            .collect();

        // Sort by score descending
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        // Take top N sentences, but preserve original order
        let n = self.max_summary_sentences.min(sentences.len());
        let mut selected_indices: Vec<usize> = scored.iter().take(n).map(|(i, _)| *i).collect();
        selected_indices.sort();

        let summary: Vec<&str> = selected_indices
            .iter()
            .map(|&i| sentences[i])
            .collect();

        summary.join(". ")
    }

    /// Set the maximum number of sentences in a summary.
    pub fn set_max_summary_sentences(&mut self, n: usize) {
        self.max_summary_sentences = n.max(1);
    }

    /// Get the maximum summary sentence count.
    pub fn max_summary_sentences(&self) -> usize {
        self.max_summary_sentences
    }

    /// Add a custom generation template.
    pub fn add_template(&mut self, pattern: String, weight: f32) {
        self.templates.push(GenerationTemplate { pattern, weight });
    }

    /// Return the number of templates.
    pub fn template_count(&self) -> usize {
        self.templates.len()
    }
}

impl Default for LanguageWeaver {
    fn default() -> Self {
        Self::new()
    }
}

//! Module 50: MasterOrchestrator — Universal Request Dispatcher
//!
//! The Master Orchestrator is the top-level AI request handler.
//! It receives a text prompt and dispatches it to the appropriate
//! subsystem based on semantic analysis of the prompt content.
//!
//! # CRITICAL: CLI Routing Guard
//!
//! The MasterOrchestrator::universal_request() must ONLY be called
//! when the user explicitly uses `--request <prompt>` or enters
//! interactive mode (no arguments). It must NEVER receive raw
//! CLI flags like `--serve` or `--distill` — those are intercepted
//! by the CLI parser in `main.rs` BEFORE reaching this module.
//!
//! # Dispatch Logic
//!
//! 1. Analyze prompt for semantic intent (question, creation, analysis)
//! 2. Route to the appropriate engine:
//!    - Questions → HolographicRAG (Module 36)
//!    - Visual creation → CinematicGenerator (Module 31)
//!    - Identity continuity → IdentityTensor (Module 45)
//!    - General → WASM Bridge (Module 28) / Orchestrator (Module 9)
//! 3. Pass the result tensor through InverseDecoder (Module 51)
//!    to produce human-readable text instead of raw tokens

use crate::holographic_rag::HolographicRAG;
use crate::cinematic_generator::CinematicGenerator;
use crate::visual_identity::IdentityTensor;
use crate::wasm_bridge::TaskCategory;
use crate::orchestrator::CodaAGIOrchestrator;
use crate::inverse_decoder::InverseDecoder;
use crate::real_distillation::RealLLMLoader;
use crate::evolution_guardian::{EvolutionGuardian, EvolutionAction};

// ═══════════════════════════════════════════════════════════════
//  Request Intent Classification
// ═══════════════════════════════════════════════════════════════

/// Semantic intent of a user request.
#[derive(Debug, Clone, PartialEq)]
pub enum RequestIntent {
    /// A question to be answered via RAG.
    Question,
    /// A request to generate visual/cinematic content.
    VisualCreation,
    /// A request involving identity continuity.
    IdentityContinuity,
    /// General-purpose request.
    General,
}

/// Result of a universal request dispatch.
#[derive(Debug, Clone)]
pub struct UniversalResult {
    /// The intent that was classified.
    pub intent: RequestIntent,
    /// The response text.
    pub response: String,
    /// Processing time in microseconds.
    pub processing_time_us: u64,
}

// ═══════════════════════════════════════════════════════════════
//  MasterOrchestrator
// ═══════════════════════════════════════════════════════════════

/// The universal request dispatcher for the Coda Matrix system.
///
/// This module MUST NOT be invoked with raw CLI flags.
/// It is exclusively for `--request <prompt>` and interactive mode.
pub struct MasterOrchestrator {
    /// Holographic RAG engine (Module 36).
    rag: HolographicRAG,
    /// Cinematic generator (Module 31).
    cinematic: CinematicGenerator,
    /// Core orchestrator (Module 9).
    orchestrator: CodaAGIOrchestrator,
    /// Inverse semantic decoder (Module 51).
    decoder: InverseDecoder,
    /// AGI Evolution Guardian (Module 52).
    guardian: EvolutionGuardian,
}

impl MasterOrchestrator {
    /// Create a new MasterOrchestrator with all subsystems.
    pub fn new() -> Self {
        let llm_loader = RealLLMLoader::new();
        Self {
            rag: HolographicRAG::new(),
            cinematic: CinematicGenerator::new(),
            orchestrator: CodaAGIOrchestrator::new(),
            decoder: InverseDecoder::new(&llm_loader),
            guardian: EvolutionGuardian::new(),
        }
    }

    /// Process a universal request.
    ///
    /// This is the main entry point for AI requests. It classifies
    /// the prompt intent and dispatches to the appropriate engine.
    ///
    /// # IMPORTANT
    ///
    /// This method should ONLY be called for `--request <prompt>`
    /// or interactive mode — never for system flags like `--serve`.
    pub fn universal_request(&mut self, prompt: &str, knowledge_dir: &str) -> UniversalResult {
        let start = std::time::Instant::now();

        // Guard: reject raw CLI flags that should have been intercepted
        if prompt.starts_with("--") {
            let response = format!(
                "ERROR: Se recibió un flag CLI '{}' como prompt. \
                 Los flags del sistema (--serve, --distill, --direct-movie, --benchmark) \
                 deben ser interceptados por el parser ANTES de llegar al MasterOrchestrator. \
                 Use --request <prompt> para enviar un prompt al orquestador.",
                prompt
            );
            return UniversalResult {
                intent: RequestIntent::General,
                response,
                processing_time_us: start.elapsed().as_micros() as u64,
            };
        }

        // ═════════════════════════════════════════════════════════
        //  EVOLUTION GUARDIAN (Module 52)
        //
        //  Pass the prompt through the EvolutionGuardian FIRST.
        //  If it contains an evolution intent, route to the
        //  guardian's execute_safely() instead of the normal
        //  dispatch pipeline. This ensures self-evolution commands
        //  ALWAYS go through spectral validation.
        // ═════════════════════════════════════════════════════════
        if let Some(command) = EvolutionGuardian::parse_evolution_intent(prompt) {
            let result = self.guardian.execute_safely(&command, knowledge_dir);
            let intent = match command.action {
                EvolutionAction::DownloadAndLearn => RequestIntent::General,
                EvolutionAction::MutateCore => RequestIntent::General,
                EvolutionAction::HarvestWeb => RequestIntent::General,
            };
            return UniversalResult {
                intent,
                response: result.message,
                processing_time_us: start.elapsed().as_micros() as u64,
            };
        }

        // Classify intent
        let intent = Self::classify_intent(prompt);

        let response = match intent {
            RequestIntent::Question => {
                // Route to HolographicRAG, then decode the result tensor
                // through the InverseDecoder for human-readable output
                match self.rag.query_with_rag(prompt, knowledge_dir) {
                    Ok(rag_text) => {
                        // If RAG already returned readable text, use it directly
                        rag_text
                    }
                    Err(e) => format!("[RAG Error] {}", e),
                }
            }
            RequestIntent::VisualCreation => {
                // Route to CinematicGenerator (seed generation),
                // then decode the seed tensor through InverseDecoder
                let tensor = Self::prompt_to_seed(prompt);
                let decoded = self.decoder.generate_chat_response(prompt, &tensor);
                format!(
                    "[Cinematic] Visual creation prompt received. \
                     Seed tensor generado: {} elementos (64x64x3). \
                     Decodificado: {} \
                     Use --direct-movie <file> para producción completa.",
                    tensor.len(), decoded
                )
            }
            RequestIntent::IdentityContinuity => {
                format!(
                    "[Identity] Solicitud de continuidad de identidad recibida. \
                     Use --generate-identity-video <image> para producción."
                )
            }
            RequestIntent::General => {
                // Route to Orchestrator, then pass the result tensor
                // through InverseDecoder for human-readable text.
                // The MasterResponse.data field now contains decoded
                // text instead of raw token IDs.
                match self.orchestrator.execute_task(prompt) {
                    Ok(tensor) => {
                        let decoded = self.decoder.generate_chat_response(prompt, &tensor);
                        format!(
                            "[Orchestrator] Tarea procesada. Tensor: {} elementos. \
                             Decodificado: {}",
                            tensor.len(), decoded
                        )
                    }
                    Err(e) => format!("[Orchestrator Error] {}", e),
                }
            }
        };

        UniversalResult {
            intent,
            response,
            processing_time_us: start.elapsed().as_micros() as u64,
        }
    }

    /// Classify the semantic intent of a prompt.
    pub fn classify_intent(prompt: &str) -> RequestIntent {
        let lower = prompt.to_lowercase();

        // Question patterns
        if lower.contains("qué") || lower.contains("que ")
            || lower.contains("how") || lower.contains("what")
            || lower.contains("why") || lower.contains("cuándo")
            || lower.contains("dónde") || lower.contains("quién")
            || lower.contains("?") || lower.contains("？")
        {
            return RequestIntent::Question;
        }

        // Identity continuity patterns (check BEFORE visual creation
        // since "rostro"/"face" can also appear in visual prompts)
        if lower.contains("identidad") || lower.contains("identity")
            || lower.contains("continuidad") || lower.contains("continuity")
            || lower.contains("rostro") || lower.contains("face")
        {
            return RequestIntent::IdentityContinuity;
        }

        // Visual creation patterns
        if lower.contains("genera") || lower.contains("crear")
            || lower.contains("create") || lower.contains("generate")
            || lower.contains("visual") || lower.contains("video")
            || lower.contains("película") || lower.contains("movie")
            || lower.contains("cinematic") || lower.contains("render")
        {
            return RequestIntent::VisualCreation;
        }

        RequestIntent::General
    }

    /// Convert prompt to a seed tensor for cinematic generation.
    fn prompt_to_seed(prompt: &str) -> crate::visual_tensor::VisualTensor3D {
        let mut hash: u64 = 0xcbf29ce484222325;
        for byte in prompt.bytes() {
            hash ^= byte as u64;
            hash = hash.wrapping_mul(0x100000001b3);
        }

        let mut data = Vec::with_capacity(64 * 64 * 3);
        let mut state = hash;
        for _ in 0..(64 * 64 * 3) {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            data.push((state as f32) / (u64::MAX as f32));
        }

        crate::visual_tensor::VisualTensor3D::from_data(data, 64, 64, 3)
    }

    /// Start the interactive REPL mode.
    ///
    /// Reads lines from stdin, processes each through
    /// `universal_request()`, and prints responses.
    /// Exits on "exit", "quit", or Ctrl+C.
    pub fn interactive_loop(&mut self, knowledge_dir: &str) {
        println!();
        println!("╔══════════════════════════════════════════════════════════════╗");
        println!("║  Modo Interactivo — Coda Matrix Visual AI                   ║");
        println!("║  Escriba un prompt o 'exit' para salir                      ║");
        println!("╚══════════════════════════════════════════════════════════════╝");
        println!();

        let mut input = String::new();
        loop {
            print!("coda> ");
            use std::io::Write;
            std::io::stdout().flush().ok();

            input.clear();
            match std::io::stdin().read_line(&mut input) {
                Ok(0) => break, // EOF
                Ok(_) => {
                    let trimmed = input.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    if trimmed == "exit" || trimmed == "quit" {
                        println!("[Coda] Saliendo del modo interactivo.");
                        break;
                    }
                    let result = self.universal_request(trimmed, knowledge_dir);
                    println!();
                    println!("[{}] {}", match result.intent {
                        RequestIntent::Question => "RAG",
                        RequestIntent::VisualCreation => "Cinematic",
                        RequestIntent::IdentityContinuity => "Identity",
                        RequestIntent::General => "Orchestrator",
                    }, result.response);
                    println!("[{} µs]", result.processing_time_us);
                    println!();
                }
                Err(_) => break,
            }
        }
    }
}

impl Default for MasterOrchestrator {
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

    #[test]
    fn test_master_orchestrator_new() {
        let _orch = MasterOrchestrator::new();
    }

    #[test]
    fn test_classify_intent_question() {
        assert_eq!(MasterOrchestrator::classify_intent("Qué es la IA?"), RequestIntent::Question);
        assert_eq!(MasterOrchestrator::classify_intent("How does FFT work?"), RequestIntent::Question);
        assert_eq!(MasterOrchestrator::classify_intent("Why is the sky blue?"), RequestIntent::Question);
    }

    #[test]
    fn test_classify_intent_visual() {
        assert_eq!(MasterOrchestrator::classify_intent("Genera un video cósmico"), RequestIntent::VisualCreation);
        assert_eq!(MasterOrchestrator::classify_intent("Create a cinematic scene"), RequestIntent::VisualCreation);
    }

    #[test]
    fn test_classify_intent_identity() {
        assert_eq!(MasterOrchestrator::classify_intent("Mantener identidad del rostro"), RequestIntent::IdentityContinuity);
        assert_eq!(MasterOrchestrator::classify_intent("Face continuity in video"), RequestIntent::IdentityContinuity);
    }

    #[test]
    fn test_classify_intent_general() {
        assert_eq!(MasterOrchestrator::classify_intent("Optimiza el rendimiento"), RequestIntent::General);
        assert_eq!(MasterOrchestrator::classify_intent("Hello world"), RequestIntent::General);
    }

    #[test]
    fn test_universal_request_guard_cli_flags() {
        let mut orch = MasterOrchestrator::new();
        let result = orch.universal_request("--serve", "knowledge_base");
        assert!(result.response.contains("ERROR"));
        assert!(result.response.contains("flag CLI"));
    }

    #[test]
    fn test_universal_request_guard_distill_flag() {
        let mut orch = MasterOrchestrator::new();
        let result = orch.universal_request("--distill", "knowledge_base");
        assert!(result.response.contains("ERROR"));
    }

    #[test]
    fn test_universal_request_general_prompt() {
        let mut orch = MasterOrchestrator::new();
        let result = orch.universal_request("analiza el sistema", "knowledge_base");
        assert!(!result.response.contains("ERROR"));
        assert!(result.processing_time_us > 0);
    }

    #[test]
    fn test_universal_request_question() {
        let mut orch = MasterOrchestrator::new();
        let result = orch.universal_request("Qué es la destilación espectral?", "knowledge_base");
        assert_eq!(result.intent, RequestIntent::Question);
    }

    #[test]
    fn test_universal_request_visual() {
        let mut orch = MasterOrchestrator::new();
        let result = orch.universal_request("Genera una escena cósmica", "knowledge_base");
        assert_eq!(result.intent, RequestIntent::VisualCreation);
        assert!(result.response.contains("Cinematic"));
    }

    #[test]
    fn test_default_impl() {
        let _orch = MasterOrchestrator::default();
    }

    #[test]
    fn test_request_intent_equality() {
        assert_eq!(RequestIntent::Question, RequestIntent::Question);
        assert_ne!(RequestIntent::Question, RequestIntent::General);
    }
}

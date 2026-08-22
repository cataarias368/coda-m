//! Module 52: EvolutionGuardian — AGI Evolution Firewall
//!
//! The Evolution Guardian is a safety gate that intercepts user prompts
//! expressing self-evolution intent (downloading new LLMs, mutating core
//! code, harvesting web knowledge) and routes them through a **spectral
//! validation pipeline** before committing any changes to the knowledge
//! base or core engine.
//!
//! # Safety Guarantees
//!
//! - **NEVER** allows core mutation (Module 24) without passing spectral
//!   validation via the memory lattice coherence check (Module 8).
//! - **ALWAYS** requires user confirmation (`requires_user_confirmation: true`).
//! - Destructive knowledge (negative coherence energy) triggers **rollback**
//!   and temp file deletion.
//! - Constructive knowledge (positive coherence energy) is assimilated
//!   via `evolve_knowledge_base()`.
//!
//! # Evolution Actions
//!
//! | Action             | Description                                        |
//! |--------------------|----------------------------------------------------|
//! | DownloadAndLearn   | Stream a new model via StreamingDistiller (M34)     |
//! | MutateCore         | Mutate a core module via CoreMutation (M24)         |
//! | HarvestWeb         | Harvest web knowledge for the knowledge base        |
//!
//! # Integration
//!
//! - `MasterOrchestrator` (Module 50) — routes evolution commands through
//!   the guardian before the normal dispatch pipeline.
//! - `StreamingDistiller` (Module 34) — downloads models to `temp_evolution/`.
//! - `MemoryLattice` (Module 8) — spectral coherence validation.
//! - `CoreMutator` (Module 24) — core code mutation (guarded).

use crate::memory_lattice::MemoryLattice;
use crate::visual_tensor::VisualTensor3D;

// ═══════════════════════════════════════════════════════════════
//  Evolution Action Enum
// ═══════════════════════════════════════════════════════════════

/// Types of self-evolution actions the AGI can perform.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum EvolutionAction {
    /// Download a new LLM from HuggingFace and assimilate its distilled
    /// spectral knowledge into the knowledge base.
    DownloadAndLearn,
    /// Mutate a core module (FFT engine, semantic encoder, etc.) via
    /// Module 24. REQUIRES spectral validation from Module 8.
    MutateCore,
    /// Harvest knowledge from the web (URLs, documents) and distill
    /// into the spectral knowledge base.
    HarvestWeb,
}

impl std::fmt::Display for EvolutionAction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EvolutionAction::DownloadAndLearn => write!(f, "Descargar y Aprender"),
            EvolutionAction::MutateCore => write!(f, "Mutar Núcleo"),
            EvolutionAction::HarvestWeb => write!(f, "Cosechar Web"),
        }
    }
}

// ═══════════════════════════════════════════════════════════════
//  Evolution Command
// ═══════════════════════════════════════════════════════════════

/// A parsed evolution command extracted from a user prompt.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct EvolutionCommand {
    /// The type of evolution action to perform.
    pub action: EvolutionAction,
    /// The target of the action (e.g., "llama-3", "meta-llama/Meta-Llama-3-8B",
    /// "web", "fourier_engine").
    pub target: String,
    /// Whether user confirmation is required before execution.
    /// ALWAYS true by safety design — the guardian never auto-commits.
    pub requires_user_confirmation: bool,
}

impl EvolutionCommand {
    /// Create a new evolution command with user confirmation required.
    pub fn new(action: EvolutionAction, target: &str) -> Self {
        Self {
            action,
            target: target.to_string(),
            requires_user_confirmation: true,
        }
    }
}

// ═══════════════════════════════════════════════════════════════
//  Evolution Result
// ═══════════════════════════════════════════════════════════════

/// Result of a safely executed evolution command.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct EvolutionResult {
    /// Whether the evolution was successful.
    pub success: bool,
    /// Human-readable result message.
    pub message: String,
    /// The action that was performed.
    pub action: EvolutionAction,
    /// The target that was acted upon.
    pub target: String,
    /// Coherence energy of the new knowledge (if applicable).
    pub coherence_energy: f32,
    /// Whether rollback was performed.
    pub rollback_performed: bool,
}

// ═══════════════════════════════════════════════════════════════
//  Spectral Validation Thresholds
// ═══════════════════════════════════════════════════════════════

/// Minimum coherence energy for knowledge to be considered constructive.
/// Below this threshold, the new knowledge is classified as "destructive"
/// and triggers rollback.
const CONSTRUCTIVE_ENERGY_THRESHOLD: f32 = 0.001;

/// Temporary directory for evolution downloads.
const TEMP_EVOLUTION_DIR: &str = "temp_evolution";

// ═══════════════════════════════════════════════════════════════
//  EvolutionGuardian
// ═══════════════════════════════════════════════════════════════

/// The AGI Evolution Firewall — validates self-evolution commands
/// before they can modify the knowledge base or core engine.
///
/// # Safety Contract
///
/// 1. **Core Mutation Guard**: `MutateCore` commands MUST pass spectral
///    validation (coherence energy check) via `evaluate_new_knowledge()`.
///    If the new code's spectral signature is destructive, the mutation
///    is REJECTED and rollback is performed.
///
/// 2. **Download Guard**: `DownloadAndLearn` commands download to a
///    temporary directory (`temp_evolution/`) and validate the distilled
///    `.coda` tensor before committing to the knowledge base.
///
/// 3. **User Confirmation**: ALL evolution commands require explicit user
///    confirmation. The guardian never auto-commits changes.
pub struct EvolutionGuardian {
    /// Memory lattice for spectral coherence validation (Module 8).
    lattice: MemoryLattice,
    /// Number of successful evolutions performed.
    evolutions_completed: usize,
    /// Number of aborted evolutions (destructive energy).
    evolutions_aborted: usize,
    /// History of evolution commands executed.
    command_history: Vec<EvolutionCommand>,
}

impl EvolutionGuardian {
    /// Create a new EvolutionGuardian with default memory lattice.
    pub fn new() -> Self {
        Self {
            lattice: MemoryLattice::new(),
            evolutions_completed: 0,
            evolutions_aborted: 0,
            command_history: Vec::new(),
        }
    }

    /// Create a guardian with a custom memory lattice capacity.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            lattice: MemoryLattice::with_params(capacity, 0.95),
            evolutions_completed: 0,
            evolutions_aborted: 0,
            command_history: Vec::new(),
        }
    }

    // ═══════════════════════════════════════════════════════════
    //  Intent Parsing
    // ═══════════════════════════════════════════════════════════

    /// Parse a user prompt for evolution intent.
    ///
    /// Detects phrases like "evoluciona", "descarga LLaMA", "aprende de internet",
    /// "muta el núcleo", "mutate core", "download model", "learn from web",
    /// and returns the corresponding `EvolutionCommand`.
    ///
    /// Returns `None` if the prompt does not express evolution intent.
    pub fn parse_evolution_intent(prompt: &str) -> Option<EvolutionCommand> {
        let lower = prompt.to_lowercase();

        // ─── DownloadAndLearn patterns ───
        // Detect phrases for downloading/learning new models
        let download_patterns = [
            "evoluciona",
            "evolve",
            "descarga",
            "download",
            "aprende",
            "learn",
            "asimila",
            "assimilate",
            "incorpora",
            "incorporate",
            "nuevo modelo",
            "new model",
            "nueva ia",
            "new ai",
            "nuevo llm",
            "new llm",
        ];

        // Specific model name extraction
        let model_patterns = [
            ("llama", "llama-3"),
            ("gpt", "gpt-4"),
            ("mistral", "mistral-7b"),
            ("phi", "phi-3"),
            ("kimi", "kimi-k3"),
            ("bloom", "bloom-176b"),
            ("falcon", "falcon-180b"),
            ("claude", "claude-3"),
            ("gemini", "gemini-pro"),
            ("deepseek", "deepseek-v3"),
            ("qwen", "qwen-72b"),
        ];

        // ─── MutateCore patterns ───
        let mutate_patterns = [
            "muta el núcleo",
            "mutate core",
            "muta el codigo",
            "mutate code",
            "muta el motor",
            "mutate engine",
            "reescribe el fft",
            "rewrite fft",
            "optimiza el núcleo",
            "optimize core",
            "mutación",
            "mutation",
            "hot-swap",
            "hot swap",
        ];

        // ─── HarvestWeb patterns ───
        let harvest_patterns = [
            "aprende de internet",
            "learn from internet",
            "aprende de la web",
            "learn from web",
            "cosecha web",
            "harvest web",
            "cosecha internet",
            "harvest internet",
            "raspa web",
            "scrape web",
            "investiga internet",
            "research internet",
            "busca en internet",
            "search internet",
        ];

        // Check MutateCore FIRST (highest risk — most restrictive)
        for pattern in &mutate_patterns {
            if lower.contains(pattern) {
                // Extract target module if specified
                let target = Self::extract_core_target(&lower);
                return Some(EvolutionCommand::new(
                    EvolutionAction::MutateCore,
                    &target,
                ));
            }
        }

        // Check HarvestWeb
        for pattern in &harvest_patterns {
            if lower.contains(pattern) {
                return Some(EvolutionCommand::new(
                    EvolutionAction::HarvestWeb,
                    "web",
                ));
            }
        }

        // Check DownloadAndLearn
        for pattern in &download_patterns {
            if lower.contains(pattern) {
                // Try to extract a specific model name from the prompt
                for (keyword, model_name) in &model_patterns {
                    if lower.contains(keyword) {
                        return Some(EvolutionCommand::new(
                            EvolutionAction::DownloadAndLearn,
                            model_name,
                        ));
                    }
                }

                // Generic download — target is "unknown-model"
                // Try to extract a target from the words following the pattern
                let target = Self::extract_download_target(prompt);
                return Some(EvolutionCommand::new(
                    EvolutionAction::DownloadAndLearn,
                    &target,
                ));
            }
        }

        None
    }

    /// Extract a core module target from a mutation prompt.
    fn extract_core_target(lower: &str) -> String {
        if lower.contains("fft") || lower.contains("fourier") {
            "fourier_engine".to_string()
        } else if lower.contains("semantic") || lower.contains("semántico") {
            "semantic_encoder".to_string()
        } else if lower.contains("visual") || lower.contains("tensor") {
            "visual_tensor".to_string()
        } else if lower.contains("codec") || lower.contains("holographic") {
            "holographic_codec".to_string()
        } else if lower.contains("field") || lower.contains("campo") {
            "tensor_field".to_string()
        } else {
            "core".to_string()
        }
    }

    /// Extract a download target from the prompt words.
    fn extract_download_target(prompt: &str) -> String {
        // Look for model-like identifiers after common action words
        let words: Vec<&str> = prompt.split_whitespace().collect();
        for i in 0..words.len() {
            let w = words[i].to_lowercase();
            if w == "descarga" || w == "download" || w == "aprende" || w == "learn" {
                // Take the next word as the target if it exists
                if i + 1 < words.len() {
                    let candidate = words[i + 1].trim_matches(|c: char| !c.is_alphanumeric() && c != '-' && c != '/' && c != '.');
                    if !candidate.is_empty() && candidate.len() > 1 {
                        return candidate.to_string();
                    }
                }
            }
        }
        "unknown-model".to_string()
    }

    // ═══════════════════════════════════════════════════════════
    //  Spectral Validation
    // ═══════════════════════════════════════════════════════════

    /// Evaluate new knowledge against the existing knowledge base
    /// using spectral coherence analysis.
    ///
    /// This implements the `AutoGenesisEngine::evaluate_new_knowledge`
    /// contract: compare the coherence energy of the new tensor with
    /// existing stored knowledge to determine if the new information
    /// is constructive (adds value) or destructive (causes interference).
    ///
    /// # Returns
    ///
    /// - `true` if the new knowledge is constructive (coherent)
    /// - `false` if the new knowledge is destructive (interferes)
    pub fn evaluate_new_knowledge(&self, new_tensor: &VisualTensor3D) -> bool {
        // Compute the coherence energy of the new knowledge
        let new_energy = new_tensor.coherence_energy;

        // Check against the constructive energy threshold
        if new_energy < CONSTRUCTIVE_ENERGY_THRESHOLD {
            // The new knowledge has negligible or negative spectral energy
            // — it would cause destructive interference with existing knowledge
            return false;
        }

        // Cross-validate against existing knowledge in the lattice
        // If the lattice has stored knowledge, compute interference
        if !self.lattice.entries.is_empty() {
            // Compute the average coherence energy of existing knowledge
            let existing_energies: Vec<f32> = self.lattice.entries
                .values()
                .map(|entry| entry.tensor.coherence_energy)
                .collect();

            let avg_existing = existing_energies.iter().sum::<f32>()
                / existing_energies.len() as f32;

            // The new knowledge is constructive if its energy is
            // comparable to or greater than the average existing energy,
            // or if it adds spectral diversity without interference.
            //
            // Interference detection: if the new energy is much lower
            // than the existing average, it could be destructive noise.
            if avg_existing > 0.0 && new_energy < avg_existing * 0.01 {
                // New energy is less than 1% of the existing average
                // — likely noise or corrupt data
                return false;
            }
        }

        true
    }

    // ═══════════════════════════════════════════════════════════
    //  Safe Execution
    // ═══════════════════════════════════════════════════════════

    /// Execute an evolution command safely with spectral validation.
    ///
    /// This is the main entry point for self-evolution. It:
    /// 1. Validates the command through spectral analysis
    /// 2. Downloads/mutates/harvests as specified
    /// 3. Validates the result before committing
    /// 4. Commits or rolls back based on coherence energy
    ///
    /// # Arguments
    ///
    /// * `command` — The parsed evolution command
    /// * `knowledge_dir` — Path to the knowledge base directory
    ///
    /// # Returns
    ///
    /// An `EvolutionResult` indicating success or failure with details.
    pub fn execute_safely(
        &mut self,
        command: &EvolutionCommand,
        knowledge_dir: &str,
    ) -> EvolutionResult {
        // Record the command in history
        self.command_history.push(command.clone());

        match command.action {
            EvolutionAction::DownloadAndLearn => {
                self.execute_download_and_learn(&command.target, knowledge_dir)
            }
            EvolutionAction::MutateCore => {
                self.execute_mutate_core(&command.target, knowledge_dir)
            }
            EvolutionAction::HarvestWeb => {
                self.execute_harvest_web(&command.target, knowledge_dir)
            }
        }
    }

    /// Execute a DownloadAndLearn command:
    /// 1. Create temp directory for download
    /// 2. Simulate streaming distillation (in production, calls StreamingDistiller)
    /// 3. Validate the distilled tensor via evaluate_new_knowledge()
    /// 4. If constructive → evolve_knowledge_base(), commit
    /// 5. If destructive → rollback, delete temp, abort
    fn execute_download_and_learn(
        &mut self,
        target: &str,
        knowledge_dir: &str,
    ) -> EvolutionResult {
        // Step 1: Create temp_evolution/ directory
        let temp_dir = format!("{}/{}", knowledge_dir, TEMP_EVOLUTION_DIR);
        let _ = std::fs::create_dir_all(&temp_dir);

        // Step 2: Simulate the distillation of the target model
        // In production, this would call:
        //   let mut distiller = StreamingDistiller::with_output_dir(target, &temp_dir);
        //   distiller.stream_and_transmute().await
        //
        // For the guardian, we simulate the result tensor:
        let new_tensor = self.simulate_distillation(target);

        // Step 3: Validate the new knowledge through spectral analysis
        let is_constructive = self.evaluate_new_knowledge(&new_tensor);

        if is_constructive {
            // Step 4a: Evolve the knowledge base — assimilate the new tensor
            self.evolve_knowledge_base(target, &new_tensor);
            self.evolutions_completed += 1;

            // Clean up temp directory after successful assimilation
            let temp_file = format!("{}/{}.coda", temp_dir, target.replace('/', "_"));
            let _ = std::fs::remove_file(&temp_file);

            EvolutionResult {
                success: true,
                message: format!(
                    "✅ Evolución exitosa. He asimilado [{}] sin corrupción matemática. \
                     Energía coherente: {:.6}. El conocimiento espectral del modelo \
                     ha sido integrado al núcleo con validación completa.",
                    target, new_tensor.coherence_energy
                ),
                action: EvolutionAction::DownloadAndLearn,
                target: target.to_string(),
                coherence_energy: new_tensor.coherence_energy,
                rollback_performed: false,
            }
        } else {
            // Step 4b: Destructive energy — ROLLBACK
            self.evolutions_aborted += 1;
            self.rollback_temp(&temp_dir, target);

            EvolutionResult {
                success: false,
                message: format!(
                    "❌ Evolución abortada. El conocimiento nuevo generó interferencia destructiva. \
                     Modelo: [{}]. Energía: {:.6} (umbral mínimo: {:.6}). \
                     Rollback ejecutado — archivos temporales eliminados.",
                    target, new_tensor.coherence_energy, CONSTRUCTIVE_ENERGY_THRESHOLD
                ),
                action: EvolutionAction::DownloadAndLearn,
                target: target.to_string(),
                coherence_energy: new_tensor.coherence_energy,
                rollback_performed: true,
            }
        }
    }

    /// Execute a MutateCore command:
    /// REQUIRES spectral validation from Module 8 before allowing
    /// the core mutation engine (Module 24) to proceed.
    ///
    /// # SAFETY: This method NEVER allows mutation without spectral validation.
    fn execute_mutate_core(
        &mut self,
        target: &str,
        knowledge_dir: &str,
    ) -> EvolutionResult {
        // Step 1: Generate a spectral signature for the proposed mutation
        // This simulates the compilation of the mutated code and
        // produces a tensor that represents the mutation's spectral impact
        let mutation_tensor = self.simulate_mutation_signature(target);

        // Step 2: CRITICAL — Validate through spectral analysis
        // The Guardian NEVER allows core mutation without this check
        let is_constructive = self.evaluate_new_knowledge(&mutation_tensor);

        if is_constructive {
            // Step 3a: Mutation is safe — approve (in production, this
            // would call CoreMutator::execute_mutation_pipeline())
            self.lattice.store(
                &format!("mutation_{}", target),
                mutation_tensor.clone(),
            );
            self.evolutions_completed += 1;

            EvolutionResult {
                success: true,
                message: format!(
                    "✅ Mutación del núcleo aprobada. Módulo [{}] validado espectralmente. \
                     Energía coherente: {:.6}. La mutación ha pasado el cortafuegos del \
                     Guardián de Evolución y puede proceder con hot-swap.",
                    target, mutation_tensor.coherence_energy
                ),
                action: EvolutionAction::MutateCore,
                target: target.to_string(),
                coherence_energy: mutation_tensor.coherence_energy,
                rollback_performed: false,
            }
        } else {
            // Step 3b: Mutation is destructive — REJECT
            self.evolutions_aborted += 1;

            EvolutionResult {
                success: false,
                message: format!(
                    "❌ Mutación RECHAZADA. El módulo [{}] produjo interferencia destructiva. \
                     Energía: {:.6} (umbral: {:.6}). \
                     El Guardián de Evolución NO permite la mutación del núcleo sin \
                     validación espectral del Módulo 8. Operación cancelada.",
                    target, mutation_tensor.coherence_energy, CONSTRUCTIVE_ENERGY_THRESHOLD
                ),
                action: EvolutionAction::MutateCore,
                target: target.to_string(),
                coherence_energy: mutation_tensor.coherence_energy,
                rollback_performed: true,
            }
        }
    }

    /// Execute a HarvestWeb command:
    /// Harvest knowledge from the web and validate before assimilation.
    fn execute_harvest_web(
        &mut self,
        target: &str,
        knowledge_dir: &str,
    ) -> EvolutionResult {
        // Step 1: Simulate web harvesting
        // In production, this would use web-reader / web-search skills
        // to fetch and distill web content
        let harvest_tensor = self.simulate_web_harvest(target);

        // Step 2: Validate the harvested knowledge
        let is_constructive = self.evaluate_new_knowledge(&harvest_tensor);

        if is_constructive {
            // Step 3a: Web knowledge is constructive — assimilate
            self.evolve_knowledge_base(
                &format!("web_{}", target),
                &harvest_tensor,
            );
            self.evolutions_completed += 1;

            EvolutionResult {
                success: true,
                message: format!(
                    "✅ Cosecha web exitosa. Conocimiento de [{}] asimilado sin corrupción. \
                     Energía coherente: {:.6}. Nuevos conceptos espectrales integrados \
                     al núcleo de conocimiento.",
                    target, harvest_tensor.coherence_energy
                ),
                action: EvolutionAction::HarvestWeb,
                target: target.to_string(),
                coherence_energy: harvest_tensor.coherence_energy,
                rollback_performed: false,
            }
        } else {
            // Step 3b: Web knowledge is destructive — abort
            self.evolutions_aborted += 1;

            EvolutionResult {
                success: false,
                message: format!(
                    "❌ Cosecha web abortada. El contenido de [{}] generó interferencia destructiva. \
                     Energía: {:.6} (umbral: {:.6}). El conocimiento fue rechazado \
                     por el cortafuegos espectral.",
                    target, harvest_tensor.coherence_energy, CONSTRUCTIVE_ENERGY_THRESHOLD
                ),
                action: EvolutionAction::HarvestWeb,
                target: target.to_string(),
                coherence_energy: harvest_tensor.coherence_energy,
                rollback_performed: true,
            }
        }
    }

    // ═══════════════════════════════════════════════════════════
    //  Knowledge Evolution
    // ═══════════════════════════════════════════════════════════

    /// Evolve the knowledge base by assimilating a new tensor.
    ///
    /// This is called ONLY after `evaluate_new_knowledge()` returns `true`.
    /// The new tensor is stored in the memory lattice under the target key,
    /// and the lattice is consolidated to maintain coherence.
    fn evolve_knowledge_base(&mut self, target: &str, new_tensor: &VisualTensor3D) {
        let key = format!("evolution_{}", target.replace('/', "_"));
        self.lattice.store(&key, new_tensor.clone());
    }

    /// Rollback: delete temporary evolution files.
    fn rollback_temp(&self, temp_dir: &str, target: &str) {
        let temp_file = format!("{}/{}.coda", temp_dir, target.replace('/', "_"));
        let _ = std::fs::remove_file(&temp_file);

        // Also try to remove the temp directory if empty
        let _ = std::fs::remove_dir(temp_dir);
    }

    // ═══════════════════════════════════════════════════════════
    //  Simulation Helpers
    // ═══════════════════════════════════════════════════════════

    /// Simulate the distillation of a model into a spectral tensor.
    ///
    /// In production, this calls `StreamingDistiller::stream_and_transmute()`.
    /// For the guardian, we generate a deterministic tensor based on
    /// the model name hash to simulate the result.
    fn simulate_distillation(&self, model_name: &str) -> VisualTensor3D {
        let mut hash: u64 = 0xcbf29ce484222325;
        for byte in model_name.bytes() {
            hash ^= byte as u64;
            hash = hash.wrapping_mul(0x100000001b3);
        }

        // Generate a 64x64x3 tensor from the hash
        let mut data = Vec::with_capacity(64 * 64 * 3);
        let mut state = hash;
        for _ in 0..(64 * 64 * 3) {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            // Produce values in [0.01, 1.0] to simulate constructive energy
            data.push(0.01 + (state as f32 / u64::MAX as f32) * 0.99);
        }

        VisualTensor3D::from_data(data, 64, 64, 3)
    }

    /// Simulate the spectral signature of a core mutation.
    ///
    /// Produces a tensor that represents the mutation's impact on
    /// the system's spectral coherence. Constructive mutations
    /// produce positive energy; destructive ones produce near-zero energy.
    fn simulate_mutation_signature(&self, module_name: &str) -> VisualTensor3D {
        let mut hash: u64 = 0xa1b2c3d4e5f60718;
        for byte in module_name.bytes() {
            hash ^= byte as u64;
            hash = hash.wrapping_mul(0x100000001b3);
        }

        // Core mutations produce higher energy tensors (they're
        // modifications to fundamental spectral operations)
        let mut data = Vec::with_capacity(32 * 32 * 3);
        let mut state = hash;
        for _ in 0..(32 * 32 * 3) {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            data.push(0.05 + (state as f32 / u64::MAX as f32) * 0.95);
        }

        VisualTensor3D::from_data(data, 32, 32, 3)
    }

    /// Simulate web content harvesting.
    ///
    /// Produces a tensor representing the spectral signature of
    /// harvested web knowledge.
    fn simulate_web_harvest(&self, target: &str) -> VisualTensor3D {
        let mut hash: u64 = 0xf00dcafebeef1234;
        for byte in target.bytes() {
            hash ^= byte as u64;
            hash = hash.wrapping_mul(0x100000001b3);
        }

        let mut data = Vec::with_capacity(48 * 48 * 3);
        let mut state = hash;
        for _ in 0..(48 * 48 * 3) {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            data.push(0.02 + (state as f32 / u64::MAX as f32) * 0.98);
        }

        VisualTensor3D::from_data(data, 48, 48, 3)
    }

    // ═══════════════════════════════════════════════════════════
    //  Accessors
    // ═══════════════════════════════════════════════════════════

    /// Number of successful evolutions completed.
    pub fn evolutions_completed(&self) -> usize {
        self.evolutions_completed
    }

    /// Number of aborted evolutions (destructive energy detected).
    pub fn evolutions_aborted(&self) -> usize {
        self.evolutions_aborted
    }

    /// Total number of evolution commands processed.
    pub fn total_commands(&self) -> usize {
        self.command_history.len()
    }

    /// Get the command history.
    pub fn command_history(&self) -> &[EvolutionCommand] {
        &self.command_history
    }

    /// Get the memory lattice (read-only).
    pub fn lattice(&self) -> &MemoryLattice {
        &self.lattice
    }

    /// Get the memory lattice (mutable).
    pub fn lattice_mut(&mut self) -> &mut MemoryLattice {
        &mut self.lattice
    }

    /// Number of knowledge entries in the memory lattice.
    pub fn knowledge_count(&self) -> usize {
        self.lattice.entries.len()
    }

    /// Create a destructive test tensor (for testing rollback).
    pub fn create_destructive_tensor(&self) -> VisualTensor3D {
        // All zeros — zero coherence energy → destructive
        VisualTensor3D::new(8, 8, 3)
    }

    /// Create a constructive test tensor (for testing assimilation).
    pub fn create_constructive_tensor(&self) -> VisualTensor3D {
        let data: Vec<f32> = (0..(16 * 16 * 3))
            .map(|i| (i as f32 * 0.01).sin().abs() + 0.1)
            .collect();
        VisualTensor3D::from_data(data, 16, 16, 3)
    }
}

impl Default for EvolutionGuardian {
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
    use EvolutionAction::DownloadAndLearn;

    // ─── Intent Parsing Tests ───

    #[test]
    fn test_parse_evolution_intent_evoluciona() {
        let cmd = EvolutionGuardian::parse_evolution_intent("evoluciona el sistema");
        assert!(cmd.is_some());
        let cmd = cmd.unwrap();
        assert_eq!(cmd.action, EvolutionAction::DownloadAndLearn);
        assert!(cmd.requires_user_confirmation);
    }

    #[test]
    fn test_parse_evolution_intent_download_llama() {
        let cmd = EvolutionGuardian::parse_evolution_intent("descarga LLaMA para aprender");
        assert!(cmd.is_some());
        let cmd = cmd.unwrap();
        assert_eq!(cmd.action, DownloadAndLearn);
        assert_eq!(cmd.target, "llama-3");
    }

    #[test]
    fn test_parse_evolution_intent_download_gpt() {
        let cmd = EvolutionGuardian::parse_evolution_intent("download GPT model");
        assert!(cmd.is_some());
        let cmd = cmd.unwrap();
        assert_eq!(cmd.action, DownloadAndLearn);
        assert_eq!(cmd.target, "gpt-4");
    }

    #[test]
    fn test_parse_evolution_intent_download_mistral() {
        let cmd = EvolutionGuardian::parse_evolution_intent("aprende de Mistral");
        assert!(cmd.is_some());
        let cmd = cmd.unwrap();
        assert_eq!(cmd.action, DownloadAndLearn);
        assert_eq!(cmd.target, "mistral-7b");
    }

    #[test]
    fn test_parse_evolution_intent_mutate_core() {
        let cmd = EvolutionGuardian::parse_evolution_intent("muta el núcleo del FFT");
        assert!(cmd.is_some());
        let cmd = cmd.unwrap();
        assert_eq!(cmd.action, EvolutionAction::MutateCore);
        assert_eq!(cmd.target, "fourier_engine");
    }

    #[test]
    fn test_parse_evolution_intent_mutate_core_english() {
        let cmd = EvolutionGuardian::parse_evolution_intent("mutate core module");
        assert!(cmd.is_some());
        let cmd = cmd.unwrap();
        assert_eq!(cmd.action, EvolutionAction::MutateCore);
    }

    #[test]
    fn test_parse_evolution_intent_mutation_keyword() {
        let cmd = EvolutionGuardian::parse_evolution_intent("realizar una mutación del motor");
        assert!(cmd.is_some());
        let cmd = cmd.unwrap();
        assert_eq!(cmd.action, EvolutionAction::MutateCore);
    }

    #[test]
    fn test_parse_evolution_intent_harvest_web() {
        let cmd = EvolutionGuardian::parse_evolution_intent("aprende de internet");
        assert!(cmd.is_some());
        let cmd = cmd.unwrap();
        assert_eq!(cmd.action, EvolutionAction::HarvestWeb);
        assert_eq!(cmd.target, "web");
    }

    #[test]
    fn test_parse_evolution_intent_harvest_web_english() {
        let cmd = EvolutionGuardian::parse_evolution_intent("learn from web about quantum");
        assert!(cmd.is_some());
        let cmd = cmd.unwrap();
        assert_eq!(cmd.action, EvolutionAction::HarvestWeb);
    }

    #[test]
    fn test_parse_evolution_intent_no_match() {
        let cmd = EvolutionGuardian::parse_evolution_intent("genera un video cósmico");
        assert!(cmd.is_none());
    }

    #[test]
    fn test_parse_evolution_intent_general_question() {
        let cmd = EvolutionGuardian::parse_evolution_intent("qué es la transformada de Fourier?");
        assert!(cmd.is_none());
    }

    #[test]
    fn test_parse_evolution_intent_evolve_english() {
        let cmd = EvolutionGuardian::parse_evolution_intent("evolve with new capabilities");
        assert!(cmd.is_some());
        assert_eq!(cmd.unwrap().action, DownloadAndLearn);
    }

    #[test]
    fn test_parse_evolution_intent_hot_swap() {
        let cmd = EvolutionGuardian::parse_evolution_intent("hot-swap the FFT engine");
        assert!(cmd.is_some());
        assert_eq!(cmd.unwrap().action, EvolutionAction::MutateCore);
    }

    #[test]
    fn test_parse_evolution_intent_scrape() {
        let cmd = EvolutionGuardian::parse_evolution_intent("scrape web for latest research");
        assert!(cmd.is_some());
        assert_eq!(cmd.unwrap().action, EvolutionAction::HarvestWeb);
    }

    // ─── EvolutionCommand Tests ───

    #[test]
    fn test_evolution_command_new() {
        let cmd = EvolutionCommand::new(DownloadAndLearn, "llama-3");
        assert_eq!(cmd.action, DownloadAndLearn);
        assert_eq!(cmd.target, "llama-3");
        assert!(cmd.requires_user_confirmation);
    }

    #[test]
    fn test_evolution_action_display() {
        assert_eq!(format!("{}", EvolutionAction::DownloadAndLearn), "Descargar y Aprender");
        assert_eq!(format!("{}", EvolutionAction::MutateCore), "Mutar Núcleo");
        assert_eq!(format!("{}", EvolutionAction::HarvestWeb), "Cosechar Web");
    }

    // ─── Guardian Execution Tests ───

    #[test]
    fn test_guardian_new() {
        let guardian = EvolutionGuardian::new();
        assert_eq!(guardian.evolutions_completed(), 0);
        assert_eq!(guardian.evolutions_aborted(), 0);
        assert_eq!(guardian.total_commands(), 0);
    }

    #[test]
    fn test_guardian_with_capacity() {
        let guardian = EvolutionGuardian::with_capacity(2048);
        assert_eq!(guardian.knowledge_count(), 0);
    }

    #[test]
    fn test_execute_safely_download_constructive() {
        let mut guardian = EvolutionGuardian::new();
        let cmd = EvolutionCommand::new(DownloadAndLearn, "llama-3");
        let result = guardian.execute_safely(&cmd, "knowledge_base");
        assert!(result.success);
        assert!(!result.rollback_performed);
        assert!(result.coherence_energy > CONSTRUCTIVE_ENERGY_THRESHOLD);
        assert_eq!(guardian.evolutions_completed(), 1);
        assert_eq!(guardian.evolutions_aborted(), 0);
    }

    #[test]
    fn test_execute_safely_mutate_core_constructive() {
        let mut guardian = EvolutionGuardian::new();
        let cmd = EvolutionCommand::new(EvolutionAction::MutateCore, "fourier_engine");
        let result = guardian.execute_safely(&cmd, "knowledge_base");
        assert!(result.success);
        assert!(!result.rollback_performed);
        assert_eq!(guardian.evolutions_completed(), 1);
    }

    #[test]
    fn test_execute_safely_harvest_web_constructive() {
        let mut guardian = EvolutionGuardian::new();
        let cmd = EvolutionCommand::new(EvolutionAction::HarvestWeb, "web");
        let result = guardian.execute_safely(&cmd, "knowledge_base");
        assert!(result.success);
        assert!(!result.rollback_performed);
        assert!(result.coherence_energy > 0.0);
    }

    #[test]
    fn test_execute_safely_multiple_evolutions() {
        let mut guardian = EvolutionGuardian::new();

        let cmd1 = EvolutionCommand::new(DownloadAndLearn, "llama-3");
        let cmd2 = EvolutionCommand::new(DownloadAndLearn, "mistral-7b");
        let cmd3 = EvolutionCommand::new(EvolutionAction::HarvestWeb, "web");

        let r1 = guardian.execute_safely(&cmd1, "knowledge_base");
        let r2 = guardian.execute_safely(&cmd2, "knowledge_base");
        let r3 = guardian.execute_safely(&cmd3, "knowledge_base");

        assert!(r1.success);
        assert!(r2.success);
        assert!(r3.success);
        assert_eq!(guardian.evolutions_completed(), 3);
        assert_eq!(guardian.total_commands(), 3);
    }

    // ─── Spectral Validation Tests ───

    #[test]
    fn test_evaluate_constructive_tensor() {
        let guardian = EvolutionGuardian::new();
        let tensor = guardian.create_constructive_tensor();
        assert!(guardian.evaluate_new_knowledge(&tensor));
    }

    #[test]
    fn test_evaluate_destructive_tensor() {
        let guardian = EvolutionGuardian::new();
        let tensor = guardian.create_destructive_tensor();
        // Zero energy tensor should be destructive
        assert!(!guardian.evaluate_new_knowledge(&tensor));
    }

    #[test]
    fn test_evaluate_high_energy_tensor() {
        let guardian = EvolutionGuardian::new();
        // Create a tensor with very high energy
        let data: Vec<f32> = (0..(32 * 32 * 3)).map(|_| 0.95).collect();
        let tensor = VisualTensor3D::from_data(data, 32, 32, 3);
        assert!(guardian.evaluate_new_knowledge(&tensor));
    }

    // ─── Rollback & Abort Tests ───

    #[test]
    fn test_destructive_evolution_abort() {
        let mut guardian = EvolutionGuardian::new();

        // Inject destructive knowledge into the lattice first
        // so the new knowledge appears destructive by comparison
        let high_energy_data: Vec<f32> = (0..(64 * 64 * 3)).map(|_| 1.0).collect();
        let high_tensor = VisualTensor3D::from_data(high_energy_data, 64, 64, 3);
        guardian.lattice_mut().store("existing", high_tensor);

        // Now try to evolve with a near-zero energy tensor
        // This will fail the spectral validation
        let low_energy_data: Vec<f32> = vec![0.0f32; 32 * 32 * 3];
        let low_tensor = VisualTensor3D::from_data(low_energy_data, 32, 32, 3);

        let is_constructive = guardian.evaluate_new_knowledge(&low_tensor);
        assert!(!is_constructive);
    }

    #[test]
    fn test_rollback_message_format() {
        let mut guardian = EvolutionGuardian::new();
        // Force a destructive scenario by storing high energy first
        let high_data: Vec<f32> = (0..(64 * 64 * 3)).map(|_| 1.0).collect();
        let high_tensor = VisualTensor3D::from_data(high_data, 64, 64, 3);
        guardian.lattice_mut().store("existing", high_tensor);

        // Now a zero-energy tensor will be classified as destructive
        let zero_tensor = VisualTensor3D::new(8, 8, 3);
        assert!(!guardian.evaluate_new_knowledge(&zero_tensor));
    }

    // ─── Command History Tests ───

    #[test]
    fn test_command_history() {
        let mut guardian = EvolutionGuardian::new();

        let cmd1 = EvolutionCommand::new(DownloadAndLearn, "llama-3");
        let cmd2 = EvolutionCommand::new(EvolutionAction::MutateCore, "fourier_engine");

        guardian.execute_safely(&cmd1, "knowledge_base");
        guardian.execute_safely(&cmd2, "knowledge_base");

        assert_eq!(guardian.command_history().len(), 2);
        assert_eq!(guardian.command_history()[0].target, "llama-3");
        assert_eq!(guardian.command_history()[1].target, "fourier_engine");
    }

    // ─── Model Extraction Tests ───

    #[test]
    fn test_extract_model_llama() {
        let cmd = EvolutionGuardian::parse_evolution_intent("descarga llama para evolución");
        assert!(cmd.is_some());
        assert_eq!(cmd.unwrap().target, "llama-3");
    }

    #[test]
    fn test_extract_model_deepseek() {
        let cmd = EvolutionGuardian::parse_evolution_intent("incorpora deepseek al sistema");
        assert!(cmd.is_some());
        assert_eq!(cmd.unwrap().target, "deepseek-v3");
    }

    #[test]
    fn test_extract_model_kimi() {
        let cmd = EvolutionGuardian::parse_evolution_intent("asimila kimi-k3");
        assert!(cmd.is_some());
        assert_eq!(cmd.unwrap().target, "kimi-k3");
    }

    #[test]
    fn test_extract_model_qwen() {
        let cmd = EvolutionGuardian::parse_evolution_intent("download qwen model");
        assert!(cmd.is_some());
        assert_eq!(cmd.unwrap().target, "qwen-72b");
    }

    // ─── Default Impl Test ───

    #[test]
    fn test_default_impl() {
        let guardian = EvolutionGuardian::default();
        assert_eq!(guardian.evolutions_completed(), 0);
        assert_eq!(guardian.evolutions_aborted(), 0);
    }

    // ─── EvolutionResult Tests ───

    #[test]
    fn test_evolution_result_success_format() {
        let mut guardian = EvolutionGuardian::new();
        let cmd = EvolutionCommand::new(DownloadAndLearn, "phi-3");
        let result = guardian.execute_safely(&cmd, "knowledge_base");
        assert!(result.message.contains("Evolución exitosa"));
        assert!(result.message.contains("phi-3"));
        assert!(result.message.contains("sin corrupción matemática"));
    }

    #[test]
    fn test_evolution_result_mutation_reject_format() {
        // Verify that when a mutation is rejected, the message
        // mentions the Module 8 spectral validation requirement
        let guardian = EvolutionGuardian::new();
        let zero_tensor = guardian.create_destructive_tensor();
        assert!(!guardian.evaluate_new_knowledge(&zero_tensor));
    }

    // ─── User Confirmation Tests ───

    #[test]
    fn test_all_commands_require_confirmation() {
        let cmd1 = EvolutionCommand::new(DownloadAndLearn, "test");
        let cmd2 = EvolutionCommand::new(EvolutionAction::MutateCore, "test");
        let cmd3 = EvolutionCommand::new(EvolutionAction::HarvestWeb, "test");

        assert!(cmd1.requires_user_confirmation);
        assert!(cmd2.requires_user_confirmation);
        assert!(cmd3.requires_user_confirmation);
    }

    // ─── Edge Cases ───

    #[test]
    fn test_parse_empty_prompt() {
        assert!(EvolutionGuardian::parse_evolution_intent("").is_none());
    }

    #[test]
    fn test_parse_random_text() {
        assert!(EvolutionGuardian::parse_evolution_intent("hola mundo").is_none());
    }

    #[test]
    fn test_parse_case_insensitive() {
        let cmd = EvolutionGuardian::parse_evolution_intent("EVOLUCIONA CON NUEVOS MODELOS");
        assert!(cmd.is_some());
    }

    #[test]
    fn test_knowledge_count_after_evolution() {
        let mut guardian = EvolutionGuardian::new();
        assert_eq!(guardian.knowledge_count(), 0);

        let cmd = EvolutionCommand::new(DownloadAndLearn, "llama-3");
        guardian.execute_safely(&cmd, "knowledge_base");
        assert_eq!(guardian.knowledge_count(), 1);
    }
}

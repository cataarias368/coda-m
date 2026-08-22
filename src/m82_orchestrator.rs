//! Module 82.3: M82 Orchestrator
//! Ejecuta el ciclo completo de destilación cognitiva.

use crate::teacher_adapter::{TeacherAdapter, SemanticExtractor};
use crate::evidence_manager::EvidenceManager;
use crate::coda_compiler::CodaCompiler;
use crate::cognitive_ir::CognitiveIR;

pub struct M82Orchestrator {
    adapter: TeacherAdapter,
    evidence: EvidenceManager,
}

impl M82Orchestrator {
    pub fn new(api_key: String, base_url: String, model: String) -> Self {
        Self {
            adapter: TeacherAdapter::new(api_key, base_url, model),
            evidence: EvidenceManager::new(),
        }
    }

    /// Ejecuta el ciclo completo de destilación para una tarea específica.
    pub async fn run_distillation_cycle(&self, task: &str, domain: &str) -> Result<String, String> {
        println!("[M82] 🧠 Iniciando ciclo de destilación cognitiva...");
        println!("[M82] 📝 Tarea: \"{}\"", task);

        // 1. INGEST: Pedir conocimiento al Teacher LLM
        println!("[M82] 🔄 Solicitando conocimiento al Teacher LLM...");
        let llm_response = self.adapter.request_knowledge(task).await?;
        println!("[M82] ✅ Respuesta recibida ({} bytes)", llm_response.len());

        // 2. DISTILL: Transmutar JSON a Cognitive IR
        println!("[M82] 🧬 Extrayendo estructuras semánticas (Cognitive IR)...");
        let mut ir: CognitiveIR = SemanticExtractor::parse(&llm_response, &self.adapter.model);
        println!("[M82]   -> Hechos extraídos: {}", ir.facts.len());
        println!("[M82]   -> Reglas extraídas: {}", ir.rules.len());
        println!("[M82]   -> Procedimientos extraídos: {}", ir.procedures.len());

        // 3. VERIFY: Verificar independientemente (Evidence Manager)
        println!("[M82] 🔍 Verificando conocimiento de forma independiente...");
        for fact in ir.facts.values_mut() {
            let result = self.evidence.verify_claim(fact, domain).await;
            fact.verification.status = result.status.clone();
            fact.verification.verifier = Some(result.verifier.clone());
            fact.verification.evidence_ids.push(format!("ev_score_{:.2}", result.evidence_score));
        }

        // 4. COMPILE: Generar Bytecode ejecutable
        println!("[M82] ⚙️ Compilando a Bytecode Coda (.coda)...");
        let program = CodaCompiler::compile(&ir, domain);
        
        let asm_output = CodaCompiler::to_asm(&program);
        println!("[M82] ✅ Compilación exitosa. Bytecode generado:");
        println!("──────────────────────────────────────────────────────────");
        println!("{}", asm_output);
        println!("──────────────────────────────────────────────────────────");

        Ok(asm_output)
    }
}
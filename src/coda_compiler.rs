//! Module 82.2: CODA Bytecode Compiler
//! Transmuta el CognitiveIR (estructuras de datos) en Opcodes ejecutables.

use crate::cognitive_ir::*;

pub struct CodaCompiler;

impl CodaCompiler {
    /// Compila el CognitiveIR en un programa .coda.asm legible.
    pub fn compile(ir: &CognitiveIR, domain: &str) -> CodaProgram {
        let mut instructions = Vec::new();

        instructions.push(CodaOpcode::Nop);
        instructions.push(CodaOpcode::LoadConcept(domain.to_string()));

        // Compilar Hechos (Facts)
        for fact in ir.facts.values() {
            instructions.push(CodaOpcode::LoadEntity(fact.subject.0.clone()));
            instructions.push(CodaOpcode::LoadEntity(fact.object.0.clone()));
            instructions.push(CodaOpcode::MatchRelation(fact.predicate.clone()));
            
            // Si está verificado, aplicamos la regla; si no, solo la empujamos a la pila.
            if fact.verification.status == VerificationStatus::Verified {
                instructions.push(CodaOpcode::ApplyRule(fact.id.0.clone()));
            } else {
                instructions.push(CodaOpcode::PushValue(format!("unverified_fact:{}", fact.id.0)));
            }
        }

        // Compilar Reglas (Rules)
        for rule in ir.rules.values() {
            // Cargar condiciones
            for cond in &rule.conditions {
                instructions.push(CodaOpcode::LoadEntity(cond.subject.0.clone()));
                instructions.push(CodaOpcode::LoadEntity(cond.object.0.clone()));
                instructions.push(CodaOpcode::MatchRelation(cond.predicate.clone()));
            }
            // Aplicar regla
            instructions.push(CodaOpcode::ApplyRule(rule.id.0.clone()));
        }

        // Compilar Procedimientos (Strategies/Procedures)
        for proc in ir.procedures.values() {
            instructions.push(CodaOpcode::CallProcedure(proc.id.0.clone()));
            // Si el procedimiento incluye una llamada a una herramienta (ej. cargo check)
            for step in &proc.steps {
                if step.contains("cargo") || step.contains("rustc") {
                    instructions.push(CodaOpcode::CallTool(step.clone()));
                }
            }
            instructions.push(CodaOpcode::Verify);
        }

        instructions.push(CodaOpcode::StoreExperience(format!("domain:{}", domain)));
        instructions.push(CodaOpcode::Halt);

        // Generar Checksum simple del dominio
        let mut checksum = [0u8; 32];
        let domain_bytes = domain.as_bytes();
        for i in 0..32 {
            checksum[i] = domain_bytes[i % domain_bytes.len()];
        }

        CodaProgram {
            version: 1,
            domain: domain.to_string(),
            instructions,
            checksum,
        }
    }

    /// Exporta el programa a formato de texto ASM legible para debugging.
    pub fn to_asm(program: &CodaProgram) -> String {
        let mut asm = String::new();
        asm.push_str(&format!("; CODA v{} ASM - Domain: {}\n", program.version, program.domain));
        asm.push_str(&format!("; Checksum: {:?}\n\n", program.checksum));
        
        for (i, op) in program.instructions.iter().enumerate() {
            let op_str = match op {
                CodaOpcode::Nop => "NOP".to_string(),
                CodaOpcode::LoadConcept(c) => format!("LOAD_CONCEPT \"{}\"", c),
                CodaOpcode::LoadEntity(e) => format!("LOAD_ENTITY \"{}\"", e),
                CodaOpcode::MatchConcept(c) => format!("MATCH_CONCEPT \"{}\"", c),
                CodaOpcode::MatchRelation(r) => format!("MATCH_RELATION \"{}\"", r),
                CodaOpcode::PushValue(v) => format!("PUSH_VALUE \"{}\"", v),
                CodaOpcode::PopValue => "POP_VALUE".to_string(),
                CodaOpcode::ApplyRule(r) => format!("APPLY_RULE \"{}\"", r),
                CodaOpcode::CheckConstraint(c) => format!("CHECK_CONSTRAINT \"{}\"", c),
                CodaOpcode::CallProcedure(p) => format!("CALL_PROCEDURE \"{}\"", p),
                CodaOpcode::CallTool(t) => format!("CALL_TOOL \"{}\"", t),
                CodaOpcode::SetState(k, v) => format!("SET_STATE \"{}\" \"{}\"", k, v),
                CodaOpcode::GetState(k) => format!("GET_STATE \"{}\"", k),
                CodaOpcode::StoreExperience(e) => format!("STORE_EXPERIENCE \"{}\"", e),
                CodaOpcode::PatchGraph(g) => format!("PATCH_GRAPH \"{}\"", g),
                CodaOpcode::Verify => "VERIFY".to_string(),
                CodaOpcode::Halt => "HALT".to_string(),
            };
            asm.push_str(&format!("{:04}: {}\n", i, op_str));
        }
        asm
    }
}
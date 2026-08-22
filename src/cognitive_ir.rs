//! Module 82: Cognitive Knowledge Compiler (CKC) - Core Types & Opcodes
//! Define el Contrato Cognitivo (Cognitive IR) y el Bytecode ejecutable.

use std::collections::HashMap;

// ═══════════════════════════════════════════════════════════════
// 1. IDENTIFICADORES TIPIFICADOS (Type-Safe IDs)
// ═══════════════════════════════════════════════════════════════

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct EntityId(String);

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FactId(String);

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct RuleId(String);

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ProcedureId(String);

// ═══════════════════════════════════════════════════════════════
// 2. PROCEDENCIA Y VERIFICACIÓN (Provenance & Verification)
// ═══════════════════════════════════════════════════════════════

#[derive(Debug, Clone)]
pub enum SourceType {
    TeacherLLM,
    WebHarvester,
    GithubCrawler,
    UserInput,
    File,
}

#[derive(Debug, Clone)]
pub struct Provenance {
    pub source_id: String,
    pub source_type: SourceType,
    pub content_hash: [u8; 32],
    pub source_locator: Option<String>, // URL, DOI, Path
    pub extracted_at: u64,
    pub teacher_model: Option<String>,
    pub teacher_version: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum VerificationStatus {
    Unverified,
    PartiallyVerified,
    Verified,
    Contradicted,
    Rejected,
    HumanReviewed,
}

#[derive(Debug, Clone)]
pub struct VerificationState {
    pub status: VerificationStatus,
    pub verifier: Option<String>,
    pub verified_at: Option<u64>,
    pub evidence_ids: Vec<String>,
}

// ═══════════════════════════════════════════════════════════════
// 3. COGNITIVE IR (Representación Intermedia)
// ═══════════════════════════════════════════════════════════════

#[derive(Debug, Clone)]
pub struct Claim {
    pub id: FactId,
    pub subject: EntityId,
    pub predicate: String,
    pub object: EntityId,
    pub confidence: f32,
    pub provenance: Provenance,
    pub verification: VerificationState,
    pub created_at: u64,
}

#[derive(Debug, Clone)]
pub struct Condition {
    pub subject: EntityId,
    pub predicate: String,
    pub object: EntityId,
}

#[derive(Debug, Clone)]
pub struct Conclusion {
    pub subject: EntityId,
    pub predicate: String,
    pub object: EntityId,
}

#[derive(Debug, Clone)]
pub struct Rule {
    pub id: RuleId,
    pub conditions: Vec<Condition>,
    pub conclusions: Vec<Conclusion>,
    pub confidence: f32,
    pub provenance: Provenance,
    pub verification: VerificationState,
}

#[derive(Debug, Clone)]
pub enum Trigger {
    ErrorPattern(String),
    ConceptMatch(EntityId),
    TaskType(String),
}

#[derive(Debug, Clone)]
pub struct Procedure {
    pub id: ProcedureId,
    pub name: String,
    pub trigger: Vec<Trigger>,
    pub preconditions: Vec<Condition>,
    pub steps: Vec<String>, // Acciones conceptuales (ej. "inspect_cargo_manifest")
    pub postconditions: Vec<Condition>,
    pub confidence: f32,
    pub provenance: Provenance,
    pub verification: VerificationState,
}

// Contenedor principal del conocimiento extraído por el M82
#[derive(Debug, Clone, Default)]
pub struct CognitiveIR {
    pub facts: HashMap<FactId, Claim>,
    pub rules: HashMap<RuleId, Rule>,
    pub procedures: HashMap<ProcedureId, Procedure>,
}

// ═══════════════════════════════════════════════════════════════
// 4. CODA BYTECODE (Opcodes para la Cognitive VM - M72)
// ═══════════════════════════════════════════════════════════════

#[derive(Debug, Clone, PartialEq)]
pub enum CodaOpcode {
    Nop,                       // 00
    LoadConcept(String),       // 01
    LoadEntity(String),       // 02
    MatchConcept(String),     // 03
    MatchRelation(String),     // 04
    PushValue(String),        // 05
    PopValue,                 // 06
    ApplyRule(String),        // 07
    CheckConstraint(String),  // 08
    CallProcedure(String),    // 09
    CallTool(String),         // 10
    SetState(String, String), // 11
    GetState(String),         // 12
    StoreExperience(String),  // 13
    PatchGraph(String),      // 14
    Verify,                   // 15
    Halt,                     // 16
}

// Estructura de un programa .coda ejecutable
#[derive(Debug, Clone)]
pub struct CodaProgram {
    pub version: u32,
    pub domain: String,
    pub instructions: Vec<CodaOpcode>,
    pub checksum: [u8; 32],
}
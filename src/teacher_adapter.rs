//! Module 82: Teacher Adapter & Semantic Extractor
//! Conecta con un LLM Maestro (OpenAI/Kimi), valida el JSON Schema,
//! y lo transmuta en Cognitive IR (Rust structs).

use crate::cognitive_ir::*;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Sha256, Digest};

// ═══════════════════════════════════════════════════════════════
// 1. TEACHER ADAPTER (Cliente de Red)
// ═══════════════════════════════════════════════════════════════

pub struct TeacherAdapter {
    client: Client,
    api_key: String,
    base_url: String,
    model: String,
}

#[derive(Serialize)]
struct ChatRequest {
    model: String,
    messages: Vec<Message>,
    temperature: f32,
}

#[derive(Serialize, Deserialize, Clone)]
struct Message {
    role: String,
    content: String,
}

#[derive(Deserialize)]
struct ChatResponse {
    choices: Vec<Choice>,
}

#[derive(Deserialize)]
struct Choice {
    message: Message,
}

impl TeacherAdapter {
    pub fn new(api_key: String, base_url: String, model: String) -> Self {
        Self {
            client: Client::new(),
            api_key,
            base_url,
            model,
        }
    }

    /// Envía una tarea al LLM Maestro y devuelve su respuesta en texto (JSON)
    pub async fn request_knowledge(&self, task: &str) -> Result<String, String> {
        let system_prompt = "You are a Cognitive Knowledge Compiler. Analyze the task and respond ONLY with a valid JSON object matching this schema: 
        {\"claims\": [], \"rules\": [], \"procedures\": []}. 
        Each claim: {\"subject\": \"\", \"predicate\": \"\", \"object\": \"\", \"confidence\": 0.0}. 
        Each rule: {\"conditions\": [{\"subject\": \"\", \"predicate\": \"\", \"object\": \"\"}], \"conclusions\": [{\"subject\": \"\", \"predicate\": \"\", \"object\": \"\"}], \"confidence\": 0.0}. 
        Each procedure: {\"name\": \"\", \"trigger\": [\"\"], \"steps\": [\"\"], \"confidence\": 0.0}.";

        let req = ChatRequest {
            model: self.model.clone(),
            messages: vec![
                Message { role: "system".to_string(), content: system_prompt.to_string() },
                Message { role: "user".to_string(), content: task.to_string() },
            ],
            temperature: 0.2,
        };

        let resp = self.client
            .post(format!("{}/v1/chat/completions", self.base_url))
            .bearer_auth(&self.api_key)
            .json(&req)
            .send()
            .await
            .map_err(|e| format!("Network error: {}", e))?;

        if !resp.status().is_success() {
            return Err(format!("API Error: HTTP {}", resp.status()));
        }

        let chat_resp: ChatResponse = resp.json().await.map_err(|e| format!("JSON parse error: {}", e))?;
        
        chat_resp.choices
            .first()
            .map(|c| c.message.content.clone())
            .ok_or("No choices in response".to_string())
    }
}

// ═══════════════════════════════════════════════════════════════
// 2. SEMANTIC EXTRACTOR (Parser JSON -> CognitiveIR)
// ═══════════════════════════════════════════════════════════════

pub struct SemanticExtractor;

impl SemanticExtractor {
    /// Transmuta el texto JSON del LLM en estructuras Rust tipadas.
    pub fn parse(llm_response: &str, teacher_model: &str) -> CognitiveIR {
        let mut ir = CognitiveIR::default();
        
        // Si el LLM envía texto extra, intentamos extraer solo el bloque JSON
        let json_str = Self::extract_json_block(llm_response);
        let val: Value = match serde_json::from_str(&json_str) {
            Ok(v) => v,
            Err(_) => return ir, // Si el JSON falla, devolvemos IR vacío
        };

        let mut hasher = Sha256::new();
        hasher.update(llm_response.as_bytes());
        let content_hash = hasher.finalize().into();
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs();

        // 1. Parsear Claims (Facts)
        if let Some(claims) = val["claims"].as_array() {
            for (i, c) in claims.iter().enumerate() {
                let fact_id = FactId(format!("fact_{}", i));
                let fact = Claim {
                    id: fact_id.clone(),
                    subject: EntityId(c["subject"].as_str().unwrap_or("unknown").to_string()),
                    predicate: c["predicate"].as_str().unwrap_or("is").to_string(),
                    object: EntityId(c["object"].as_str().unwrap_or("unknown").to_string()),
                    confidence: c["confidence"].as_f64().unwrap_or(0.5) as f32,
                    provenance: Provenance {
                        source_id: format!("teacher_{}", teacher_model),
                        source_type: SourceType::TeacherLLM,
                        content_hash,
                        source_locator: None,
                        extracted_at: now,
                        teacher_model: Some(teacher_model.to_string()),
                        teacher_version: None,
                    },
                    verification: VerificationState {
                        status: VerificationStatus::Unverified, // Nunca autocertificado
                        verifier: None,
                        verified_at: None,
                        evidence_ids: vec![],
                    },
                    created_at: now,
                };
                ir.facts.insert(fact_id, fact);
            }
        }

        // 2. Parsear Rules
        if let Some(rules) = val["rules"].as_array() {
            for (i, r) in rules.iter().enumerate() {
                let rule_id = RuleId(format!("rule_{}", i));
                let conditions = r["conditions"].as_array()
                    .map(|arr| arr.iter().map(|c| Condition {
                        subject: EntityId(c["subject"].as_str().unwrap_or("").to_string()),
                        predicate: c["predicate"].as_str().unwrap_or("").to_string(),
                        object: EntityId(c["object"].as_str().unwrap_or("").to_string()),
                    }).collect())
                    .unwrap_or_default();

                let conclusions = r["conclusions"].as_array()
                    .map(|arr| arr.iter().map(|c| Conclusion {
                        subject: EntityId(c["subject"].as_str().unwrap_or("").to_string()),
                        predicate: c["predicate"].as_str().unwrap_or("").to_string(),
                        object: EntityId(c["object"].as_str().unwrap_or("").to_string()),
                    }).collect())
                    .unwrap_or_default();

                let rule = Rule {
                    id: rule_id.clone(),
                    conditions,
                    conclusions,
                    confidence: r["confidence"].as_f64().unwrap_or(0.5) as f32,
                    provenance: Provenance {
                        source_id: format!("teacher_{}", teacher_model),
                        source_type: SourceType::TeacherLLM,
                        content_hash,
                        source_locator: None,
                        extracted_at: now,
                        teacher_model: Some(teacher_model.to_string()),
                        teacher_version: None,
                    },
                    verification: VerificationState {
                        status: VerificationStatus::Unverified,
                        verifier: None,
                        verified_at: None,
                        evidence_ids: vec![],
                    },
                };
                ir.rules.insert(rule_id, rule);
            }
        }

        // 3. Parsear Procedures
        if let Some(procs) = val["procedures"].as_array() {
            for (i, p) in procs.iter().enumerate() {
                let proc_id = ProcedureId(format!("proc_{}", i));
                let triggers = p["trigger"].as_array()
                    .map(|arr| arr.iter().map(|t| Trigger::ErrorPattern(t.as_str().unwrap_or("").to_string())).collect())
                    .unwrap_or_default();

                let steps = p["steps"].as_array()
                    .map(|arr| arr.iter().map(|s| s.as_str().unwrap_or("").to_string()).collect())
                    .unwrap_or_default();

                let procedure = Procedure {
                    id: proc_id.clone(),
                    name: p["name"].as_str().unwrap_or("unnamed").to_string(),
                    trigger: triggers,
                    preconditions: vec![],
                    steps,
                    postconditions: vec![],
                    confidence: p["confidence"].as_f64().unwrap_or(0.5) as f32,
                    provenance: Provenance {
                        source_id: format!("teacher_{}", teacher_model),
                        source_type: SourceType::TeacherLLM,
                        content_hash,
                        source_locator: None,
                        extracted_at: now,
                        teacher_model: Some(teacher_model.to_string()),
                        teacher_version: None,
                    },
                    verification: VerificationState {
                        status: VerificationStatus::Unverified,
                        verifier: None,
                        verified_at: None,
                        evidence_ids: vec![],
                    },
                };
                ir.procedures.insert(proc_id, procedure);
            }
        }

        ir
    }

    /// Helper para extraer JSON si el LLM lo envuelve en texto o markdown
    fn extract_json_block(text: &str) -> String {
        if let Some(start) = text.find('{') {
            if let Some(end) = text.rfind('}') {
                return text[start..=end].to_string();
            }
        }
        "{}".to_string()
    }
}
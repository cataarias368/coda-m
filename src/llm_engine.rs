//! Module 68: LocalLLMEngine (Motor 2)
//! Puente de comunicación asíncrono con el servidor Python.

use serde_json::Value;

pub struct LocalLLMEngine;

impl LocalLLMEngine {
    pub fn new() -> Self {
        Self
    }

    pub async fn generate_response(&self, prompt: &str, context: &str) -> String {
        let client = reqwest::Client::new();
        
        let payload = serde_json::json!({
            "prompt": prompt,
            "context": context
        });

        match client.post("http://127.0.0.1:8000/llm")
            .json(&payload)
            .send()
            .await {
            Ok(resp) => {
                match resp.json::<Value>().await {
                    Ok(json_val) => {
                        if let Some(resp_str) = json_val.get("response").and_then(|v| v.as_str()) {
                            return resp_str.to_string();
                        }
                        return "El cerebro respondió, pero el formato no era el esperado.".to_string();
                    },
                    Err(_) => return "Error al leer el JSON del cerebro.".to_string()
                }
            },
            Err(_) => {
                return "El servidor del cerebro (Motor 2) no está activo. Ejecuta 'python llm_server.py' en otra ventana.".to_string();
            }
        }
    }
}
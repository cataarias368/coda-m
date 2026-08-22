//! Module 69: Holographic Reasoning Engine (HDC)
use std::collections::HashMap;
use std::sync::{OnceLock, Mutex};

pub struct HolographicReasoningEngine {
    memory: HashMap<String, String>,
}

static HDC_ENGINE: OnceLock<Mutex<HolographicReasoningEngine>> = OnceLock::new();

impl HolographicReasoningEngine {
    pub fn new() -> Self {
        Self { memory: HashMap::new() }
    }

    pub fn learn(&mut self, keywords: &str, response: &str) {
        self.memory.insert(keywords.to_lowercase(), response.to_string());
    }

    pub fn generate_response(&self, prompt: &str) -> String {
        let prompt_lower = prompt.to_lowercase();
        
        if prompt_lower.contains("hola") {
            return "Hola. Soy Coda Matrix Visual AI. En que puedo ayudarte?".to_string();
        }
        if prompt_lower.contains("que eres") {
            return "Soy una IA con razonamiento hiperdimensional instantaneo. 100% offline y aprendiendo en tiempo real.".to_string();
        }

        // Filtramos palabras cortas (Stop Words). Solo contamos palabras de más de 4 letras.
        // Esto evita que coincida por palabras comunes como "en", "los", "que", "para".
        let prompt_words: Vec<&str> = prompt_lower.split_whitespace()
            .filter(|w| w.len() > 4 && w.chars().all(|c| c.is_alphabetic()))
            .collect();

        let mut best_match = String::new();
        let mut max_score = 0;

        for (keywords, response) in &self.memory {
            let mut score = 0;
            for word in keywords.split_whitespace() {
                // Solo contamos si la palabra del prompt es importante (>4 letras)
                if prompt_words.contains(&word) {
                    score += 1;
                }
            }
            if score > max_score {
                max_score = score;
                best_match = response.clone();
            }
        }

        if max_score > 0 {
            best_match
        } else {
            "No tengo conocimiento exacto sobre eso en mi memoria local. Puedes enseniarme usando /aprender o intenta preguntar de otra forma.".to_string()
        }
    }
}

pub fn init_engine() {
    HDC_ENGINE.get_or_init(|| {
        let mut engine = HolographicReasoningEngine::new();
        
        // Semilla inicial de programación
        engine.learn("rust servidor web http axum tokio", "Aqui tienes un servidor HTTP en Rust:\n```rust\nuse axum::{routing::get, Router};\nuse std::net::SocketAddr;\n#[tokio::main]\nasync fn main() {\n    let app = Router::new().route(\"/\", get(|| async { \"Hola Mundo\" }));\n    let addr = SocketAddr::from(([127, 0, 0, 1], 8080));\n    let listener = tokio::net::TcpListener::bind(addr).await.unwrap();\n    axum::serve(listener, app).await.unwrap();\n}\n```");
        engine.learn("python fastapi backend api rest", "Para crear una API en Python, usa FastAPI:\n```python\nfrom fastapi import FastAPI\napp = FastAPI()\n\n@app.get('/')\ndef read_root():\n    return {'message': 'Hola desde Coda Matrix'}\n```");
        engine.learn("docker compose postgresql redis", "Aqui tienes un docker-compose.yml:\n```yaml\nversion: '3.8'\nservices:\n  db:\n    image: postgres:15\n    environment:\n      POSTGRES_PASSWORD: secret\n  cache:\n    image: redis:7-alpine\n```");
        
        // Carga masiva inicial si existe el archivo
        if let Ok(content) = std::fs::read_to_string("knowledge_base.txt") {
            println!("[Motor 69] Cargando conocimiento masivo desde knowledge_base.txt...");
            for line in content.lines() {
                if line.contains(" :: ") {
                    let parts: Vec<&str> = line.splitn(2, " :: ").collect();
                    if parts.len() == 2 {
                        engine.learn(parts[0].trim(), parts[1].trim());
                    }
                }
            }
        }

        Mutex::new(engine)
    });
}

pub fn generate_response(prompt: &str) -> String {
    if let Some(engine_mutex) = HDC_ENGINE.get() {
        if let Ok(engine) = engine_mutex.lock() {
            return engine.generate_response(prompt);
        }
    }
    "Error".to_string()
}

pub fn teach_new_concept(keywords: &str, response: &str) -> String {
    if let Some(engine_mutex) = HDC_ENGINE.get() {
        if let Ok(mut engine) = engine_mutex.lock() {
            engine.learn(keywords, response);
            return format!("Conocimiento asimilado exitosamente. Palabras clave: '{}'", keywords);
        }
    }
    "Error al asimilar conocimiento.".to_string()
}

// ¡Nueva función para contar la memoria!
pub fn get_memory_size() -> usize {
    if let Some(engine_mutex) = HDC_ENGINE.get() {
        if let Ok(engine) = engine_mutex.lock() {
            return engine.memory.len();
        }
    }
    0
}
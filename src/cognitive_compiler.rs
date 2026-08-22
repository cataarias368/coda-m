//! Module 75: Cognitive Compiler (Cognitive IR, Graph Reasoning & Generative Composition)
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct CognitiveNode {
    pub id: String,
    pub keywords: Vec<String>,
    pub requires: Vec<String>,
    pub code_snippet: String,
}

pub struct CognitiveGraph {
    nodes: HashMap<String, CognitiveNode>,
}

impl CognitiveGraph {
    pub fn new() -> Self {
        let mut graph = Self { nodes: HashMap::new() };
        
        // === CONOCIMIENTO BASE COMPILADO ===
        graph.add_node(CognitiveNode {
            id: "web_server".into(),
            keywords: vec!["web".into(), "servidor".into(), "http".into(), "api".into(), "axum".into(), "rest".into()],
            requires: vec!["router".into()],
            code_snippet: r#"use axum::{routing::get, Router};
use std::net::SocketAddr;

fn setup_web_server() -> Router {
    Router::new().route("/", get(|| async { "Servidor web operativo." }))
}
"#.to_string(),
        });

        graph.add_node(CognitiveNode {
            id: "database".into(),
            keywords: vec!["base".into(), "datos".into(), "database".into(), "sql".into(), "postgres".into(), "sqlite".into()],
            requires: vec![],
            code_snippet: r#"use sqlx::postgres::PgPoolOptions;

async fn setup_database() -> Result<sqlx::PgPool, sqlx::Error> {
    PgPoolOptions::new().max_connections(5).connect("postgres://user:pass@localhost/db").await
}
"#.to_string(),
        });

        graph.add_node(CognitiveNode {
            id: "auth".into(),
            keywords: vec!["auth".into(), "autenticacion".into(), "jwt".into(), "login".into(), "token".into()],
            requires: vec!["database".into()],
            code_snippet: r#"fn setup_auth() {
    println!("Inicializando middleware de autenticación JWT...");
}
"#.to_string(),
        });

        // ¡NUEVO! Nodo de WebSocket (Concepto independiente que se puede componer)
        graph.add_node(CognitiveNode {
            id: "websocket".into(),
            keywords: vec!["websocket".into(), "ws".into(), "tiempo".into(), "real".into(), "socket".into()],
            requires: vec![],
            code_snippet: r#"// Módulo WebSocket compuesto dinámicamente
fn setup_websocket() {
    println!("Canal WebSocket inicializado para tiempo real.");
}
"#.to_string(),
        });

        graph.add_node(CognitiveNode {
            id: "router".into(),
            keywords: vec!["router".into(), "rutas".into(), "endpoints".into()],
            requires: vec![],
            code_snippet: "".into(),
        });

        graph
    }

    fn add_node(&mut self, node: CognitiveNode) {
        self.nodes.insert(node.id.clone(), node);
    }

    // === Razonamiento y Composición Generativa ===
    pub fn resolve_request(&self, prompt: &str) -> Vec<&CognitiveNode> {
        let prompt_lower = prompt.to_lowercase();
        let mut required_nodes: Vec<String> = Vec::new();
        
        for node in self.nodes.values() {
            if node.id == "router" { continue; }
            for kw in &node.keywords {
                if prompt_lower.contains(kw) {
                    required_nodes.push(node.id.clone());
                    break;
                }
            }
        }

        // Composición: Si pide Web y WebSocket, ambos se añaden
        if required_nodes.contains(&"web_server".to_string()) {
            if !required_nodes.contains(&"router".to_string()) {
                required_nodes.push("router".into());
            }
        }

        // Resolver dependencias recursivas (Auth -> DB)
        let mut resolved: Vec<String> = Vec::new();
        let mut to_resolve = required_nodes.clone();
        while let Some(node_id) = to_resolve.pop() {
            if !resolved.contains(&node_id) {
                resolved.push(node_id.clone());
                if let Some(node) = self.nodes.get(&node_id) {
                    for dep in &node.requires {
                        if !resolved.contains(dep) && !to_resolve.contains(dep) {
                            to_resolve.push(dep.clone());
                        }
                    }
                }
            }
        }

        // Orden topológico (DB -> Auth -> WS -> WebServer)
        let mut ordered_nodes: Vec<&CognitiveNode> = Vec::new();
        if resolved.contains(&"database".to_string()) {
            ordered_nodes.push(self.nodes.get("database").unwrap());
        }
        if resolved.contains(&"auth".to_string()) {
            ordered_nodes.push(self.nodes.get("auth").unwrap());
        }
        if resolved.contains(&"websocket".to_string()) {
            ordered_nodes.push(self.nodes.get("websocket").unwrap());
        }
        if resolved.contains(&"web_server".to_string()) {
            ordered_nodes.push(self.nodes.get("web_server").unwrap());
        }

        ordered_nodes
    }

    // === Generación de Código por Composición ===
    pub fn compile_code(&self, prompt: &str) -> String {
        let nodes = self.resolve_request(prompt);
        
        let mut combined_code = String::from("// Proyecto razonado y compuesto por Coda Matrix Cognitive Compiler\n\n");
        let mut has_web = false;
        let mut has_db = false;
        let mut has_auth = false;
        let mut has_ws = false;

        for node in &nodes {
            if node.id == "web_server" { has_web = true; }
            if node.id == "database" { has_db = true; }
            if node.id == "auth" { has_auth = true; }
            if node.id == "websocket" { has_ws = true; }
            
            if !node.code_snippet.is_empty() {
                combined_code.push_str(&node.code_snippet);
                combined_code.push_str("\n\n");
            }
        }

        if has_web {
            combined_code.push_str("#[tokio::main]\nasync fn main() {\n");
            if has_db {
                combined_code.push_str("    let _db_pool = setup_database().await.expect(\"Error conectando a DB\");\n");
            }
            if has_auth {
                combined_code.push_str("    setup_auth();\n");
            }
            if has_ws {
                combined_code.push_str("    setup_websocket();\n");
            }
            combined_code.push_str("    let app = setup_web_server();\n");
            combined_code.push_str("    let addr = SocketAddr::from(([127, 0, 0, 1], 8080));\n");
            combined_code.push_str("    let listener = tokio::net::TcpListener::bind(addr).await.unwrap();\n");
            combined_code.push_str("    println!(\"Escuchando en http://{}\", addr);\n");
            combined_code.push_str("    axum::serve(listener, app).await.unwrap();\n}\n");
        }

        combined_code
    }

    pub fn get_cargo_deps(&self, prompt: &str) -> String {
        let nodes = self.resolve_request(prompt);
        let mut deps = Vec::new();
        if nodes.iter().any(|n| n.id == "database") { deps.push("sqlx = { version = \"0.7\", features = [\"runtime-tokio\", \"postgres\"] }"); }
        if nodes.iter().any(|n| n.id == "web_server") { deps.push("axum = \"0.7\"\ntokio = { version = \"1.0\", features = [\"full\"] }"); }
        if nodes.iter().any(|n| n.id == "websocket") { deps.push("axum = { version = \"0.7\", features = [\"ws\"] }"); }
        deps.join("\n")
    }
}
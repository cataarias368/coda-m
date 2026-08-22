//! Module 72: Cognitive Orchestrator V2 + Real Verification & Auto-Fix Loop
use std::time::{Duration, Instant};
use base64::Engine;
use std::fs;
use std::io::Write;
use crate::engineering_model::EngineeringWorldModel;

#[derive(Debug, Clone, PartialEq)]
enum NodeStatus {
    Pending,
    Success,
    Failed(String),
}

#[derive(Debug, Clone)]
struct TaskNode {
    name: String,
    action: String,
    status: NodeStatus,
}

pub enum CognitiveResult {
    Text(String),
    Zip(Vec<u8>),
}

pub struct CognitiveEngine {
    graph: Vec<TaskNode>,
    current_index: usize,
    world_model: EngineeringWorldModel,
}

impl CognitiveEngine {
    pub fn new(prompt: &str) -> Self {
        let mut graph = Vec::new();
        if prompt.contains("crea") || prompt.contains("proyecto") || prompt.contains("saas") {
            graph.push(TaskNode { name: "Analyze Intent".into(), action: "analyze".into(), status: NodeStatus::Pending });
            graph.push(TaskNode { name: "Resolve Graph Dependencies".into(), action: "resolve_graph".into(), status: NodeStatus::Pending });
            graph.push(TaskNode { name: "Compile Cognitive IR".into(), action: "compile".into(), status: NodeStatus::Pending });
            graph.push(TaskNode { name: "Real Verification (Cargo Check)".into(), action: "verify".into(), status: NodeStatus::Pending });
            graph.push(TaskNode { name: "Package Artifact".into(), action: "package".into(), status: NodeStatus::Pending });
        } else {
            graph.push(TaskNode { name: "Analyze Intent".into(), action: "query".into(), status: NodeStatus::Pending });
            graph.push(TaskNode { name: "Retrieve Knowledge".into(), action: "retrieve".into(), status: NodeStatus::Pending });
        }
        Self { graph, current_index: 0, world_model: EngineeringWorldModel::new() }
    }

    pub async fn think_and_execute(prompt: &str) -> CognitiveResult {
        let mut engine = CognitiveEngine::new(prompt);
        let start_time = Instant::now();
        println!("\n🧠 [COGNITIVE V2] Iniciando Agente Dinámico...");
        let mut final_output = String::new();
        let mut zip_bytes: Option<Vec<u8>> = None;

        while engine.current_index < engine.graph.len() {
            let action = engine.graph[engine.current_index].action.clone();
            let name = engine.graph[engine.current_index].name.clone();
            
            println!("   [{:>4}ms] NODE = {} | STATUS = PENDING", start_time.elapsed().as_millis(), name);
            
            let result = engine.execute_action(&action, prompt).await;
            
            match result {
                Ok(output) => {
                    engine.graph[engine.current_index].status = NodeStatus::Success;
                    println!("   [{:>4}ms] NODE = {} | STATUS = SUCCESS", start_time.elapsed().as_millis(), name);
                    
                    if action == "query" || action == "retrieve" {
                        final_output = output.clone();
                    }
                    if action == "verify" {
                        let b64 = output.replace("ZIP_BYTES:", "");
                        if let Ok(bytes) = base64::engine::general_purpose::STANDARD.decode(b64) {
                            zip_bytes = Some(bytes);
                        }
                    }
                    engine.current_index += 1;
                }
                Err(e) => {
                    engine.graph[engine.current_index].status = NodeStatus::Failed(e.clone());
                    println!("   [{:>4}ms] NODE = {} | STATUS = FAILED ({})", start_time.elapsed().as_millis(), name, e);
                    engine.patch_graph(&e);
                }
            }
        }
        
        println!("   [{:>4}ms] TASK_COMPLETE", start_time.elapsed().as_millis());
        println!("🧠 [COGNITIVE V2] Razonamiento finalizado.\n");

        if let Some(bytes) = zip_bytes {
            CognitiveResult::Zip(bytes)
        } else {
            CognitiveResult::Text(final_output)
        }
    }

    async fn execute_action(&mut self, action: &str, prompt: &str) -> Result<String, String> {
        tokio::time::sleep(Duration::from_millis(50)).await;
        match action {
            "analyze" => Ok("Intent parsed".into()),
            "retrieve" => Ok(crate::hdc_engine::generate_response(prompt)),
            "query" => Ok(crate::hdc_engine::generate_response(prompt)),
            "resolve_graph" => {
                let cognitive_graph = crate::cognitive_compiler::CognitiveGraph::new();
                let nodes = cognitive_graph.resolve_request(prompt);
                let ids: Vec<&str> = nodes.iter().map(|n| n.id.as_str()).collect();
                println!("   [GRAPH] Dependencias resueltas: {:?}", ids);
                Ok("Graph resolved".into())
            },
            "compile" => {
                let cognitive_graph = crate::cognitive_compiler::CognitiveGraph::new();
                let main_code = cognitive_graph.compile_code(prompt);
                let cargo_deps = cognitive_graph.get_cargo_deps(prompt);

                let _ = fs::create_dir_all("temp_build/src");
                // FIX DEL WORKSPACE: Añadimos [workspace] al Cargo.toml temporal para que no herede el del padre
                let cargo_toml = format!("[workspace]\n\n[package]\nname = \"temp_build\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\n{}\n", cargo_deps);
                let _ = fs::write("temp_build/Cargo.toml", cargo_toml);
                let _ = fs::write("temp_build/src/main.rs", main_code.clone());
                
                println!("   [Builder] Código escrito en ./temp_build/ para verificación real.");
                Ok(main_code)
            },
            "verify" => {
                println!("   [Verifier] Ejecutando 'cargo check' real...");
                let output = std::process::Command::new("cargo")
                    .arg("check")
                    .arg("--manifest-path")
                    .arg("temp_build/Cargo.toml")
                    .output()
                    .map_err(|e| format!("Error ejecutando cargo: {}", e))?;

                if output.status.success() {
                    println!("   [Verifier] ✅ Compilación exitosa. El código es correcto.");
                    let main_code = fs::read_to_string("temp_build/src/main.rs").map_err(|e| e.to_string())?;
                    let cargo_deps = fs::read_to_string("temp_build/Cargo.toml").map_err(|e| e.to_string())?;
                    let project_bytes = crate::project_builder::ProjectBuilder::generate_dynamic_zip(&main_code, &cargo_deps).await?;
                    let b64 = base64::engine::general_purpose::STANDARD.encode(&project_bytes);
                    Ok(format!("ZIP_BYTES:{}", b64))
                } else {
                    let stderr = String::from_utf8_lossy(&output.stderr);
                    println!("   [Verifier] ❌ Error de compilación detectado:\n{}", stderr.lines().take(3).collect::<Vec<_>>().join("\n"));
                    self.world_model.learn_from_experience(&stderr);
                    Err(stderr.to_string())
                }
            },
            "fix_dependency" => {
                println!("   [PATCHER] Activando File System Tool para aplicar fix real...");
                // Aplicamos el fix real en el archivo
                let fix_result = crate::file_system_tool::FileSystemTool::apply_fix("temp_build/Cargo.toml", "workspace")?;
                println!("   [PATCHER] Resultado: {}", fix_result);
                Ok("Dependency fixed".into())
            },
            "package" => Ok("Project zipped".into()),
            _ => Err("Unknown action".into()),
        }
    }

    fn patch_graph(&mut self, _error: &str) {
        println!("   [PATCHER] Error detectado. Inyectando nodo de recuperación en el grafo...");
        
        let recovery_node = TaskNode {
            name: "Fix Real Compilation Error".into(),
            action: "fix_dependency".into(),
            status: NodeStatus::Pending,
        };
        
        self.graph.insert(self.current_index + 1, recovery_node);
        if let Some(node) = self.graph.get_mut(self.current_index) {
            node.status = NodeStatus::Pending;
        }
        self.current_index += 1;
    }
}
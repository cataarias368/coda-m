//! Module 71: Autonomous Project Builder (Dynamic Code Packaging)
use std::io::{Write, Cursor};
use zip::write::ZipWriter;
use zip::CompressionMethod;

pub struct ProjectBuilder;

impl ProjectBuilder {
    pub async fn generate_project_zip(prompt: &str) -> Result<Vec<u8>, String> {
        let graph = crate::cognitive_compiler::CognitiveGraph::new();
        let main_code = graph.compile_code(prompt);
        let cargo_deps = graph.get_cargo_deps(prompt);
        Self::generate_dynamic_zip(&main_code, &cargo_deps).await
    }

    pub async fn generate_dynamic_zip(main_code: &str, cargo_deps: &str) -> Result<Vec<u8>, String> {
        println!("[Razonador] Empaquetando código compilado dinámicamente...");
        
        let buf = Cursor::new(Vec::new());
        let mut zip = ZipWriter::new(buf);
        let options = zip::write::FileOptions::default().compression_method(CompressionMethod::Stored);

        let cargo_toml = format!("[package]\nname = \"coda_cognitive_project\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\n{}\n", cargo_deps);
        zip.start_file("Cargo.toml", options).map_err(|e| e.to_string())?;
        zip.write_all(cargo_toml.as_bytes()).map_err(|e| e.to_string())?;

        zip.add_directory("src/", options).map_err(|e| e.to_string())?;
        zip.start_file("src/main.rs", options).map_err(|e| e.to_string())?;
        zip.write_all(main_code.as_bytes()).map_err(|e| e.to_string())?;

        zip.start_file("README.md", options).map_err(|e| e.to_string())?;
        zip.write_all(b"# Proyecto Generado por Coda Matrix Cognitive Compiler\n\nEjecuta `cargo run` para iniciar.").map_err(|e| e.to_string())?;

        let bytes = zip.finish().map_err(|e| e.to_string())?.into_inner();
        println!("[Razonador] Proyecto compilado y empaquetado exitosamente.");
        
        Ok(bytes)
    }
}
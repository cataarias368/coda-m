//! Module 79: Engineering World Model & Execution-Based Learning
use std::collections::HashMap;
use std::fs::OpenOptions;
use std::io::Write;

pub struct EngineeringWorldModel {
    // Mapea un patrón de error (ej. "unresolved import") a una solución (ej. "Añadir dependencia en Cargo.toml")
    known_errors: HashMap<String, String>,
}

impl EngineeringWorldModel {
    pub fn new() -> Self {
        let mut model = Self { known_errors: HashMap::new() };
        
        // Conocimiento base de ingeniería (Semilla)
        model.learn_error("unresolved import", "Revisar si la crate está en Cargo.toml o si el módulo existe.");
        model.learn_error("cannot find value", "La variable no fue definida o falta el 'let'.");
        model.learn_error("expected one of", "Error de sintaxis, falta un punto y coma o llave.");
        model.learn_error("mismatched types", "Los tipos de datos no coinciden. Revisar funciones y variables.");
        
        // Cargar conocimiento aprendido de ejecuciones anteriores
        if let Ok(content) = std::fs::read_to_string("engineering_knowledge.txt") {
            for line in content.lines() {
                if line.contains(" :: ") {
                    let parts: Vec<&str> = line.splitn(2, " :: ").collect();
                    if parts.len() == 2 {
                        model.known_errors.insert(parts[0].trim().to_string(), parts[1].trim().to_string());
                    }
                }
            }
        }
        
        model
    }

    pub fn learn_error(&mut self, pattern: &str, fix: &str) {
        self.known_errors.insert(pattern.to_lowercase().to_string(), fix.to_string());
    }

    /// Busca si el error del compilador ya lo conocemos
    pub fn find_fix(&self, compiler_error: &str) -> Option<&String> {
        let error_lower = compiler_error.to_lowercase();
        for (pattern, fix) in &self.known_errors {
            if error_lower.contains(pattern) {
                return Some(fix);
            }
        }
        None
    }

    /// ¡Execution-Based Learning! (Módulo 78)
    /// Si ve un error nuevo, lo aprende y lo guarda en disco para siempre.
    pub fn learn_from_experience(&mut self, error_output: &str) {
        // Extraemos la primera línea del error como patrón
        let first_line = error_output.lines().next().unwrap_or("Unknown error");
        let pattern = first_line.split("-->").last().unwrap_or(first_line).trim().to_lowercase();
        
        if !pattern.is_empty() && !self.known_errors.contains_key(&pattern) {
            let fix = format!("Analizar línea de error y aplicar corrección manual para: {}", pattern);
            self.learn_error(&pattern, &fix);
            
            // Persistir en disco
            if let Ok(mut file) = OpenOptions::new().create(true).append(true).open("engineering_knowledge.txt") {
                let _ = writeln!(file, "{} :: {}", pattern, fix);
            }
            println!("   [Learning] 🧠 Nuevo error de ingeniería aprendido y guardado: '{}'", pattern);
        }
    }
}
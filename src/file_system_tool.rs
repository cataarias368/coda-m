//! Module 80: File System Tool & Workspace Fixer
use std::fs;
use std::path::Path;

pub struct FileSystemTool;

impl FileSystemTool {
    /// Lee un archivo del disco
    pub fn read_file(path: &str) -> Result<String, String> {
        fs::read_to_string(path).map_err(|e| format!("Error leyendo {}: {}", path, e))
    }

    /// Escribe código en el disco (Modifica archivos reales)
    pub fn write_file(path: &str, content: &str) -> Result<(), String> {
        fs::write(path, content).map_err(|e| format!("Error escribiendo {}: {}", path, e))
    }

    /// Aplica un fix real a un archivo basado en el error del compilador
    pub fn apply_fix(file_path: &str, error_pattern: &str) -> Result<String, String> {
        let mut content = Self::read_file(file_path)?;
        
        // Si el error es de Workspace, le añadimos [workspace] al Cargo.toml temporal
        if error_pattern.contains("workspace") {
            if !content.contains("[workspace]") {
                content = format!("[workspace]\n\n{}", content);
                Self::write_file(file_path, &content)?;
                return Ok("Fix aplicado: Etiqueta [workspace] añadida al Cargo.toml para aislarlo.".into());
            }
        }
        
        // Aquí se pueden añadir más reglas de fix reales en el futuro
        Ok("No se requirió fix de archivos.".into())
    }
}
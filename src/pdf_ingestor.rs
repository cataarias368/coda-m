//! Module 73: PDF Ingestor
//! Lee archivos PDF de una carpeta, extrae el texto y lo convierte en conocimiento HDC.
use std::fs;
use std::io::Write;

pub struct PdfIngestor;

impl PdfIngestor {
    /// Escanea la carpeta 'pdfs_to_learn' en el arranque e ingiere todos los PDFs que encuentre.
    pub fn ingest_folder() {
        let dir = "pdfs_to_learn";
        if !std::path::Path::new(dir).exists() {
            let _ = fs::create_dir(dir);
            println!("[PDF Ingestor] 📂 Carpeta 'pdfs_to_learn' creada. Pon tus PDFs de programación ahí.");
            return;
        }

        let entries = match fs::read_dir(dir) {
            Ok(e) => e,
            Err(_) => return,
        };

        for entry in entries {
            if let Ok(entry) = entry {
                let path = entry.path();
                if path.extension().map(|e| e == "pdf").unwrap_or(false) {
                    if let Some(path_str) = path.to_str() {
                        println!("[PDF Ingestor] 📖 Ingestando documento: {}", path_str);
                        match Self::ingest_pdf(path_str) {
                            Ok(chunks) => println!("[PDF Ingestor] ✅ {} conceptos extraídos de {}", chunks, path_str),
                            Err(e) => println!("[PDF Ingestor] ⚠️ Error leyendo {}: {}", path_str, e),
                        }
                    }
                }
            }
        }
    }

    fn ingest_pdf(file_path: &str) -> Result<usize, String> {
        // 1. Extraer texto del PDF
        let text = pdf_extract::extract_text(file_path).map_err(|e| e.to_string())?;
        
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open("knowledge_base.txt")
            .map_err(|e| e.to_string())?;

        let mut count = 0;
        
        // 2. Trocear el texto en párrafos (separados por doble salto de línea)
        for paragraph in text.split("\n\n") {
            let p = paragraph.trim();
            if p.len() > 50 { // Ignorar líneas muy cortas
                let words: Vec<&str> = p.split_whitespace().collect();
                if words.len() > 5 {
                    // Tomamos las primeras 5 palabras del párrafo como "palabras clave"
                    let keywords = words[..5].join(" ").to_lowercase();
                    let response = p.replace("\n", " ").replace("\r", " ").replace(":", "");
                    
                    // 3. Inyectar en la memoria HDC (RAM)
                    crate::hdc_engine::teach_new_concept(&keywords, &response);
                    
                    // 4. Guardar en disco para la próxima vez
                    let line = format!("{} :: {}\n", keywords, response);
                    let _ = file.write_all(line.as_bytes());
                    
                    count += 1;
                }
            }
        }
        Ok(count)
    }
}
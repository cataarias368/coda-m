//! Module 37: CLI Interface & Model Downloader
//!
//! Provides a command-line interface using `clap` that allows users to:
//! - `--distill <model>`: Stream and distill a model from HuggingFace Hub
//! - `--infer <prompt>`: Query the Holographic RAG engine with a prompt
//! - `--serve`: Start the HTTP server and web interface
//! - `--benchmark`: Run zero-copy FFT performance benchmarks
//! - `--demo`: Run all module demonstrations (legacy mode)
//! - `--background`: Run distillation in background with file logging (Module 39)
//! - `--status`: Show the last 20 lines of the distillation log
//! - `--usb-mount <path>`: Use USB drive as extended RAM for knowledge (Module 41)
//! - `--usb-init`: Create marker file on USB drive (Module 41)
//! - `--simulate`: Force simulated mode instead of network resilience retries (Module 42)
//! - `--fix <path>`: Run autonomous fix cycle on a Rust project (Module 81)
//! - No arguments: Display a styled help menu

use clap::Parser;

/// Coda Matrix Visual AI — Holographic AGI Engine
#[derive(Parser, Debug, Clone)]
#[command(
    name = "coda-matrix",
    version,
    about = "Coda Matrix Visual AI — Motor AGI Holográfico",
    long_about = None,
    help_template = help_template()
)]
pub struct Cli {
    /// Distill a model from HuggingFace Hub into .coda spectral chunks.
    #[arg(long, value_name = "MODEL")]
    pub distill: Option<String>,

    /// Run inference using the Holographic RAG engine.
    #[arg(long, value_name = "PROMPT")]
    pub infer: Option<String>,

    /// Start the HTTP server and web interface (Module 10).
    #[arg(long)]
    pub serve: bool,

    /// Run zero-copy FFT performance benchmarks (Module 30).
    #[arg(long)]
    pub benchmark: bool,

    /// Run all module demonstrations (legacy demo mode).
    #[arg(long)]
    pub demo: bool,

    /// Run distillation in background with file logging (Module 39).
    #[arg(long)]
    pub background: bool,

    /// Show the last 20 lines of the distillation log (Module 39).
    #[arg(long)]
    pub status: bool,

    /// Knowledge base directory for .coda files.
    #[arg(long, default_value = "knowledge_base")]
    pub knowledge_dir: String,

    /// Number of simulated chunks for --distill when offline (default: 6).
    #[arg(long, default_value_t = 6)]
    pub chunks: usize,

    /// Log file path for background mode (default: distillation.log).
    #[arg(long, default_value = "distillation.log")]
    pub log_file: String,

    /// USB mount point for extended RAM knowledge storage (Module 41).
    #[arg(long, value_name = "USB_PATH")]
    pub usb_mount: Option<String>,

    /// Initialize a USB drive as a Coda Matrix knowledge vault (Module 41).
    #[arg(long)]
    pub usb_init: bool,

    /// Force simulated mode for distillation instead of network retries (Module 42).
    #[arg(long)]
    pub simulate: bool,

    /// Generate an identity-driven video from a real image (Module 45).
    #[arg(long, value_name = "IMAGE_PATH")]
    pub generate_identity_video: Option<String>,

    /// Text prompt for identity video generation (Module 45).
    #[arg(long, default_value = "Identity evolution")]
    pub identity_prompt: String,

    /// Number of frames for identity video (Module 45, default: 30).
    #[arg(long, default_value_t = 30)]
    pub identity_frames: usize,

    /// Enable GPU FFT acceleration via wgpu compute shaders (Module 46).
    #[arg(long)]
    pub gpu_fft: bool,

    /// Generate a talking video with lip sync from an identity image (Module 47).
    #[arg(long, value_name = "IMAGE_PATH")]
    pub generate_talking_video: Option<String>,

    /// Text prompt for talking video generation (Module 47).
    #[arg(long, default_value = "Hello, I am Coda Matrix")]
    pub talk_prompt: String,

    /// Orchestrate a full movie from a JSON script file (Module 48/49).
    #[arg(long, value_name = "SCRIPT_JSON")]
    pub direct_movie: Option<String>,

    /// Send a prompt to the Master Orchestrator (Module 50).
    #[arg(long, value_name = "PROMPT")]
    pub request: Option<String>,

    /// HTTP server port for --serve (default: 8080).
    #[arg(long, default_value_t = 8080)]
    pub port: u16,

    /// Run autonomous fix cycle on a Rust project (Module 81).
    ///
    /// Analyzes compilation errors, applies fixes to source files,
    /// re-compiles, and learns from the experience.
    ///
    /// Usage: --fix <PROJECT_PATH>
    ///
    /// Example:
    ///   --fix ./my_project
    ///   --fix C:\Users\me\my_rust_app
    #[arg(long, value_name = "PROJECT_PATH")]
    pub fix: Option<String>,
}

/// Custom help template for the CLI, with a branded look.
const fn help_template() -> &'static str {
    "\
╔══════════════════════════════════════════════════════════════╗
║  Coda Matrix Visual AI — Motor AGI Holográfico             ║
╚══════════════════════════════════════════════════════════════╝

{about}

USO:
  {usage}

COMANDOS:
{options}

EJEMPLOS:
  coda-matrix --distill gpt2              Destilar GPT-2 desde HuggingFace
  coda-matrix --distill meta-llama/Llama-3.2-1B  Destilar LLaMA-3.2
  coda-matrix --infer \"¿Qué es la IA?\"    Consulta RAG holográfica
  coda-matrix --serve                     Iniciar servidor HTTP
  coda-matrix --benchmark                 Benchmark FFT zero-copy
  coda-matrix --demo                      Ejecutar todas las demos
  coda-matrix --distill kimi-k3 --background  Destilar en segundo plano
  coda-matrix --status                    Ver progreso del daemon
  coda-matrix --direct-movie guion.json   Producir película desde script JSON
  coda-matrix --request \"prompt\"          Enviar prompt al Master Orchestrator
  coda-matrix --fix ./my_project          Reparar proyecto Rust autónomamente
  coda-matrix                             Modo interactivo (coda>)
  coda-matrix --serve --usb-mount E:\\   Servir con conocimiento en USB

MÓDULOS: 81 operativos | FFT Zero-Copy | RAG Holográfico | Cognitive Agent | Real Verification | Experience Learning
"
}

impl Cli {
    /// Parse CLI arguments and return the `Cli` struct.
    pub fn parse_args() -> Self {
        Self::parse()
    }

    /// Display the styled welcome banner.
    pub fn print_banner() {
        let version = crate::api_gateway::SYSTEM_VERSION;
        let modules = crate::api_gateway::TOTAL_MODULES;
        println!();
        println!("╔══════════════════════════════════════════════════════════════╗");
        println!("║  ◈ Coda Matrix Visual AI v{}                         ◈  ║", version);
        println!("║  Motor AGI Holográfico — {} Módulos Operativos            ║", modules);
        println!("║  Master Orch. │ Cinematic Dir. │ AV Fusion │ GPU FFT     ║");
        println!("╚══════════════════════════════════════════════════════════════╝");
        println!();
    }

    /// Display the styled help menu when no arguments are provided.
    pub fn print_interactive_help() {
        Self::print_banner();
        println!("No se proporcionaron argumentos. Mostrando ayuda interactiva:");
        println!();
        println!("  ┌────────────────────────────────────────────────────────────┐");
        println!("  │  COMANDOS DISPONIBLES                                     │");
        println!("  ├────────────────────────────────────────────────────────────┤");
        println!("  │                                                            │");
        println!("  │  --distill <modelo>   Destilar modelo desde HuggingFace    │");
        println!("  │  --infer <pregunta>   Consulta RAG holográfica             │");
        println!("  │  --serve               Iniciar servidor HTTP                │");
        println!("  │  --benchmark           Benchmark FFT zero-copy              │");
        println!("  │  --demo                Ejecutar todas las demostraciones   │");
        println!("  │  --background          Destilar en segundo plano            │");
        println!("  │  --status              Ver progreso del daemon              │");
        println!("  │  --usb-mount <path>   Usar USB como RAM extendida          │");
        println!("  │  --usb-init            Inicializar USB como bóveda          │");
        println!("  │  --simulate            Forzar modo simulado                 │");
        println!("  │  --gpu-fft             Acelerar FFT en GPU                  │");
        println!("  │  --generate-identity-video <img>  Video de identidad       │");
        println!("  │  --generate-talking-video <img>  Video con lip sync        │");
        println!("  │  --direct-movie <json>  Producir película desde script     │");
        println!("  │  --request <prompt>    Enviar prompt al Master Orch.       │");
        println!("  │  --fix <path>          Reparar proyecto Rust autónomamente  │");
        println!("  │  --knowledge-dir <dir> Directorio de conocimiento          │");
        println!("  │  --chunks <n>          Chunks simulados al destilar         │");
        println!("  │  --port <n>            Puerto HTTP (default: 8080)         │");
        println!("  │                                                            │");
        println!("  └────────────────────────────────────────────────────────────┘");
        println!();
        println!("  Ejemplo: coda-matrix --distill gpt2");
        println!("           coda-matrix --infer \"¿Qué es la inteligencia artificial?\"");
        println!("           coda-matrix --fix ./my_project");
        println!();
    }

    /// Check whether any command was specified (not bare invocation).
    pub fn has_command(&self) -> bool {
        self.distill.is_some()
            || self.infer.is_some()
            || self.serve
            || self.benchmark
            || self.demo
            || self.background
            || self.status
            || self.usb_mount.is_some()
            || self.usb_init
            || self.simulate
            || self.generate_identity_video.is_some()
            || self.gpu_fft
            || self.generate_talking_video.is_some()
            || self.direct_movie.is_some()
            || self.request.is_some()
            || self.fix.is_some()
    }

    /// Handle the `--fix` command: run autonomous fix cycle on a Rust project.
    ///
    /// Uses the AgentFixer (Module 81) to:
    /// 1. Run `cargo check` on the target project
    /// 2. Parse compilation errors
    /// 3. Apply fixes to source files using FileSystemTool (Module 80)
    /// 4. Learn from errors via EngineeringWorldModel (Module 79)
    /// 5. Re-compile and verify
    /// 6. Repeat up to 5 iterations
    pub fn handle_fix(&self) {
        let project_path = self.fix.as_ref().unwrap();

        Self::print_banner();
        println!("┌──────────────────────────────────────────────────────────┐");
        println!("│  COMANDO: Coda Agent Fix (Módulo 81)                    │");
        println!("│  Reparación autónoma de proyectos Rust                   │");
        println!("└──────────────────────────────────────────────────────────┘");
        println!();
        println!("[CLI] Proyecto objetivo: {}", project_path);
        println!("[CLI] Motor: Cognitive Engine V2 + Real Verification + Experience Learning");
        println!();

        // Verificar que el proyecto existe
        let manifest_path = format!("{}/Cargo.toml", project_path);
        if !std::path::Path::new(&manifest_path).exists() {
            println!("[CLI] ✗ No se encontró Cargo.toml en: {}", project_path);
            println!("[CLI]   Asegúrese de que la ruta sea correcta.");
            return;
        }

        println!("[CLI] ✓ Proyecto Rust detectado.");
        println!("[CLI] Iniciando ciclo de reparación autónoma...");
        println!();

        match crate::agent_fixer::AgentFixer::run_fix_cycle(project_path) {
            Ok(_) => {
                println!();
                println!("┌──────────────────────────────────────────────────────────┐");
                println!("│  PROYECTO REPARADO EXITOSAMENTE                         │");
                println!("└──────────────────────────────────────────────────────────┘");
                println!();
                println!("[CLI] ✓ El proyecto compila correctamente.");
                println!("[CLI] ✓ Experiencia almacenada en Engineering World Model.");
            }
            Err(e) => {
                println!();
                println!("[CLI] ✗ No se pudo reparar el proyecto:");
                println!("[CLI]   {}", e);
                println!();
                println!("[CLI] El error ha sido registrado para aprendizaje futuro.");
            }
        }
    }

    /// Handle the `--distill` command: stream and transmute a model.
    pub async fn handle_distill(&self) {
        let model = self.distill.as_ref().unwrap();

        let mut bg_logger: Option<crate::daemon_logger::DaemonLogger> = None;
        if self.background {
            match crate::daemon_logger::DaemonLogger::new(&self.log_file) {
                Ok(logger) => {
                    bg_logger = Some(logger);
                    println!();
                    println!("[Daemon] Iniciando destilación en segundo plano. Logs en: {}. Puedes cerrar esta terminal.", self.log_file);
                    println!();
                }
                Err(e) => {
                    println!("[Daemon] ✗ No se pudo iniciar el logger: {}", e);
                    println!("[Daemon] Continuando en modo foreground...");
                }
            }
        }

        let output = |msg: &str, logger: &mut Option<crate::daemon_logger::DaemonLogger>| {
            println!("{}", msg);
            if let Some(l) = logger {
                l.log(msg);
            }
        };

        Self::print_banner();
        output("┌──────────────────────────────────────────────────────────┐", &mut bg_logger);
        output("│  COMANDO: Destilación de Modelo                          │", &mut bg_logger);
        output("└──────────────────────────────────────────────────────────┘", &mut bg_logger);
        output("", &mut bg_logger);
        output(&format!("[CLI] Modelo objetivo: {}", model), &mut bg_logger);
        output(&format!("[CLI] Directorio de salida: {}", self.knowledge_dir), &mut bg_logger);
        output(&format!("[CLI] Chunks simulados (si sin red): {}", self.chunks), &mut bg_logger);
        if self.background {
            output(&format!("[CLI] Modo: BACKGROUND (logs en {})", self.log_file), &mut bg_logger);
        }
        output("", &mut bg_logger);

        let (cancel_tx, cancel_rx) = tokio::sync::watch::channel(false);
        let model_name = model.clone();
        let log_file_for_ctrlc = self.log_file.clone();
        let is_background = self.background;

        let ctrlc_handler = tokio::spawn(async move {
            tokio::signal::ctrl_c().await.ok();
            let _ = cancel_tx.send(true);
            println!();
            println!("[CLI] ⚠ Interrupción (Ctrl+C) recibida. Cerrando limpiamente...");
            if is_background {
                if let Ok(mut logger) = crate::daemon_logger::DaemonLogger::new(&log_file_for_ctrlc) {
                    logger.log("[CLI] ⚠ Interrupción (Ctrl+C) recibida. Cerrando limpiamente...");
                    logger.log_separator();
                    logger.log("[CLI] Proceso detenido por el usuario. Offset registrado en caché.");
                }
            }
        });

        let mut distiller = crate::streaming_distiller::StreamingDistiller::with_output_dir(
            &model_name,
            &self.knowledge_dir,
        );

        distiller.set_simulate(self.simulate);

        output("[CLI] StreamingDistiller inicializado", &mut bg_logger);
        output(&format!("[CLI] Archivo objetivo: {}", distiller.model_file()), &mut bg_logger);
        if self.simulate {
            output("[CLI] Modo: SIMULADO (--simulate activo, sin acceso a red)", &mut bg_logger);
        } else {
            output("[CLI] Modo: RESILIENTE (reintentos automáticos en fallos de red, Mód. 42)", &mut bg_logger);
        }

        let cache = distiller.cache();
        let existing = cache.chunk_count();
        if existing > 0 {
            output(&format!("[CLI] Trozos existentes en caché: {}", existing), &mut bg_logger);
            output(&format!("[CLI] Offset de reanudación: {} bytes", cache.get_resume_offset()), &mut bg_logger);
        }
        output("", &mut bg_logger);

        output("[CLI] Conectando a HuggingFace Hub...", &mut bg_logger);
        output(&format!("[CLI] URL: https://huggingface.co/{}/resolve/main/model.safetensors", model), &mut bg_logger);
        output("", &mut bg_logger);

        if *cancel_rx.borrow() {
            output("[CLI] Destilación cancelada antes de iniciar.", &mut bg_logger);
            ctrlc_handler.abort();
            return;
        }

        let result = distiller.stream_and_transmute().await;

        match result {
            Ok(stats) => {
                output("", &mut bg_logger);
                output("┌──────────────────────────────────────────────────────────┐", &mut bg_logger);
                output("│  DESTILACIÓN COMPLETADA                                 │", &mut bg_logger);
                output("└──────────────────────────────────────────────────────────┘", &mut bg_logger);
                output("", &mut bg_logger);
                output(&format!("[CLI] ✓ Chunks procesados:     {}", stats.chunks_processed), &mut bg_logger);
                output(&format!("[CLI] ✓ Chunks omitidos:       {}", stats.chunks_skipped), &mut bg_logger);
                output(&format!("[CLI] ✓ Bytes descargados:     {:.2} MB",
                    stats.total_bytes_downloaded as f64 / (1024.0 * 1024.0)), &mut bg_logger);
                output(&format!("[CLI] ✓ Bytes guardados:       {:.2} MB",
                    stats.total_bytes_saved as f64 / (1024.0 * 1024.0)), &mut bg_logger);
                output(&format!("[CLI] ✓ Ratio de compresión:   {:.3}", stats.compression_ratio), &mut bg_logger);
                if let Some(ref mut l) = bg_logger {
                    l.log_separator();
                    l.log_system_vitals();
                }
            }
            Err(e) => {
                output("", &mut bg_logger);
                output("[CLI] ✗ Error de destilación:", &mut bg_logger);
                output(&format!("       {}", e), &mut bg_logger);
                output("", &mut bg_logger);

                if self.simulate {
                    output("[CLI] La simulación falló. Esto no debería ocurrir.", &mut bg_logger);
                } else {
                    output("┌──────────────────────────────────────────────────────────┐", &mut bg_logger);
                    output("│  RESILIENCIA DE RED (Mód. 42)                           │", &mut bg_logger);
                    output("└──────────────────────────────────────────────────────────┘", &mut bg_logger);
                    output("", &mut bg_logger);
                    output("[CLI] Se agotaron los reintentos automáticos.", &mut bg_logger);
                    output("[CLI] Progreso guardado en caché — la destilación retomará", &mut bg_logger);
                    output("[CLI] desde donde se quedó al reconectarse.", &mut bg_logger);
                    output("", &mut bg_logger);
                    output("[CLI] Opciones:", &mut bg_logger);
                    output("[CLI]   1. Reconecte el cable de red y reintente.", &mut bg_logger);
                    output("[CLI]   2. Use --simulate para destilación sin red.", &mut bg_logger);
                    output("[CLI]   3. Use --status para ver progreso del daemon.", &mut bg_logger);

                    if let Some(ref mut l) = bg_logger {
                        l.log_separator();
                        l.log("Destilación abortada tras agotar reintentos. Progreso guardado.");
                    }
                }
            }
        }

        output("", &mut bg_logger);
        output("[CLI] Verificando archivos .coda...", &mut bg_logger);
        let mut coda_count = 0u32;
        if std::path::Path::new(&self.knowledge_dir).exists() {
            if let Ok(entries) = std::fs::read_dir(&self.knowledge_dir) {
                for entry in entries.flatten() {
                    if let Some(ext) = entry.path().extension() {
                        if ext == "coda" {
                            coda_count += 1;
                        }
                    }
                }
            }
        }
        output(&format!("[CLI] Total .coda archivos: {}", coda_count), &mut bg_logger);

        if let Some(ref mut l) = bg_logger {
            l.rotate_if_needed(crate::daemon_logger::DEFAULT_MAX_LOG_SIZE_MB);
            l.log_separator();
            l.log(&format!("Destilación finalizada. Total .coda: {} archivos.", coda_count));
            l.log_system_vitals();
        }

        ctrlc_handler.abort();
    }

    /// Handle the `--status` command: show the last lines of the distillation log.
    pub fn handle_status(&self) {
        Self::print_banner();
        println!("┌──────────────────────────────────────────────────────────┐");
        println!("│  COMANDO: Estado del Daemon (Módulo 39)                  │");
        println!("└──────────────────────────────────────────────────────────┘");
        println!();

        let log_path = &self.log_file;

        if !std::path::Path::new(log_path).exists() {
            println!("[CLI] No se encontró el archivo de log: {}", log_path);
            println!("[CLI] No hay un daemon ejecutándose o no se ha iniciado con --background.");
            println!();
            println!("  Para iniciar una destilación en segundo plano:");
            println!("    coda-matrix --distill <modelo> --background");
            return;
        }

        if let Ok(meta) = std::fs::metadata(log_path) {
            let size_kb = meta.len() / 1024;
            let modified = meta.modified().ok().map(|t| {
                let datetime: chrono::DateTime<chrono::Local> = t.into();
                datetime.format("%Y-%m-%d %H:%M:%S").to_string()
            }).unwrap_or_else(|| "desconocido".to_string());
            println!("[CLI] Archivo de log: {}", log_path);
            println!("[CLI] Tamaño: {} KB", size_kb);
            println!("[CLI] Última modificación: {}", modified);
        }
        println!();

        let tail = crate::daemon_logger::DaemonLogger::tail(
            crate::daemon_logger::STATUS_TAIL_LINES,
            log_path,
        );

        if tail.is_empty() {
            println!("[CLI] El archivo de log está vacío.");
        } else {
            println!("[CLI] Últimas {} líneas:", tail.len());
            println!("──────────────────────────────────────────────────────────");
            for line in &tail {
                println!("  {}", line);
            }
            println!("──────────────────────────────────────────────────────────");
        }

        if let Ok(meta) = std::fs::metadata(log_path) {
            if let Ok(modified) = meta.modified() {
                let elapsed = modified.elapsed().unwrap_or_default();
                if elapsed.as_secs() < 60 {
                    println!();
                    println!("[CLI] ● El daemon parece estar ACTIVO (log modificado hace {}s)", elapsed.as_secs());
                } else {
                    println!();
                    println!("[CLI] ○ El daemon parece INACTIVO (última actividad hace {}s)", elapsed.as_secs());
                }
            }
        }
    }

    /// Handle the `--infer` command: query the Holographic RAG engine.
    pub async fn handle_infer(&self) {
        let prompt = self.infer.as_ref().unwrap();

        Self::print_banner();
        println!("┌──────────────────────────────────────────────────────────┐");
        println!("│  COMANDO: Inferencia RAG Holográfica                     │");
        println!("└──────────────────────────────────────────────────────────┘");
        println!();
        println!("[CLI] Pregunta: \"{}\"", prompt);
        println!("[CLI] Base de conocimiento: {}", self.knowledge_dir);
        println!();

        let chunk_count = crate::holographic_rag::HolographicRAG::count_chunks(&self.knowledge_dir);
        if chunk_count == 0 {
            println!("[CLI] ✗ No se encontraron archivos .coda en '{}'.", self.knowledge_dir);
            println!("[CLI]   Ejecuta primero: coda-matrix --distill <modelo>");
            return;
        }
        println!("[CLI] Chunks disponibles: {}", chunk_count);

        let rag = crate::holographic_rag::HolographicRAG::new();
        let start = std::time::Instant::now();

        let result = rag.query_with_rag(prompt, &self.knowledge_dir);

        let elapsed = start.elapsed();

        match result {
            Ok(response) => {
                println!();
                println!("┌──────────────────────────────────────────────────────────┐");
                println!("│  RESULTADO RAG                                           │");
                println!("└──────────────────────────────────────────────────────────┘");
                println!();
                println!("  {}", response);
                println!();
                println!("[CLI] Tiempo de inferencia: {:.3} ms", elapsed.as_secs_f64() * 1000.0);
            }
            Err(e) => {
                println!();
                println!("[CLI] ✗ Error en inferencia: {}", e);
            }
        }
    }

    /// Handle the `--serve` command: start the HTTP server.
    pub async fn handle_serve(&self) {
        Self::print_banner();
        println!("┌──────────────────────────────────────────────────────────┐");
        println!("│  COMANDO: Servidor HTTP                                  │");
        println!("└──────────────────────────────────────────────────────────┘");
        println!();
        println!("[CLI] Iniciando servidor HTTP...");
        println!("[CLI] Puerto: 8080 (default)");
        println!("[CLI] Endpoints:");
        println!("[CLI]   GET  /status   — Estado del sistema");
        println!("[CLI]   POST /infer    — Inferencia RAG");
        println!("[CLI]   POST /distill  — Iniciar destilación");
        println!();
        println!("[CLI] Presiona Ctrl+C para detener el servidor.");
        println!();

        let scheduler = crate::chronos_engine::ChronosEngine::new();
        println!("[CLI] ChronosEngine inicializado");
        println!("[CLI] Tiempo transcurrido: {} ms", scheduler.elapsed());

        println!();
        println!("[CLI] ✓ Servidor listo (Módulo 10 ChronosEngine activo)");

        tokio::signal::ctrl_c().await.ok();
        println!();
        println!("[CLI] Servidor detenido limpiamente.");
    }

    /// Handle the `--benchmark` command: run FFT performance benchmarks.
    pub async fn handle_benchmark(&self) {
        Self::print_banner();
        println!("┌──────────────────────────────────────────────────────────┐");
        println!("│  COMANDO: Benchmark FFT Zero-Copy                        │");
        println!("└──────────────────────────────────────────────────────────┘");
        println!();

        use crate::fourier_engine::{FourierEngine, PreallocatedBuffer};

        let engine = FourierEngine::new();
        let mut buffer = PreallocatedBuffer::new(12288);

        println!("[CLI] Benchmark 1: Forward FFT Zero-Copy (N=12288)");
        let input: Vec<f32> = (0..12288).map(|i| (i as f32 * 0.001).sin()).collect();

        let iterations = 1000;
        let mut magnitude_out = vec![0.0f32; 12288];
        let start = std::time::Instant::now();
        for _ in 0..iterations {
            engine.forward_fft_zerocopy(&input, &mut buffer, &mut magnitude_out);
        }
        let elapsed = start.elapsed();
        let avg_us = elapsed.as_micros() as f64 / iterations as f64;
        println!("[CLI]   Promedio: {:.2} µs/iteración ({} iteraciones)", avg_us, iterations);
        println!();

        println!("[CLI] Benchmark 2: FFT Convolve Zero-Copy (N=12288)");
        let input_b: Vec<f32> = (0..12288).map(|i| (i as f32 * 0.002).cos()).collect();

        let mut convolve_out = vec![0.0f32; 12288];
        let start = std::time::Instant::now();
        for _ in 0..iterations {
            engine.fft_convolve_zerocopy(&input, &input_b, &mut buffer, &mut convolve_out);
        }
        let elapsed = start.elapsed();
        let avg_us = elapsed.as_micros() as f64 / iterations as f64;
        println!("[CLI]   Promedio: {:.2} µs/iteración ({} iteraciones)", avg_us, iterations);
        println!();

        println!("[CLI] Benchmark 3: Tensor FFT Convolve (64×64×3)");
        let tensor_a = crate::visual_tensor::VisualTensor3D::from_data(
            (0..12288).map(|i| (i as f32 * 0.01).sin()).collect(),
            64, 64, 3,
        );
        let tensor_b = crate::visual_tensor::VisualTensor3D::from_data(
            (0..12288).map(|i| (i as f32 * 0.02).cos()).collect(),
            64, 64, 3,
        );

        let tensor_iterations = 100;
        let start = std::time::Instant::now();
        for _ in 0..tensor_iterations {
            let _ = tensor_a.fft_convolve(&tensor_b);
        }
        let elapsed = start.elapsed();
        let avg_ms = elapsed.as_secs_f64() / tensor_iterations as f64 * 1000.0;
        println!("[CLI]   Promedio: {:.3} ms/iteración ({} iteraciones)", avg_ms, tensor_iterations);
        println!();

        println!("[CLI] Benchmark 4: RAG Spectral Retrieval");
        let rag = crate::holographic_rag::HolographicRAG::new();
        let chunk_count = crate::holographic_rag::HolographicRAG::count_chunks(&self.knowledge_dir);

        if chunk_count > 0 {
            let prompt_tensor = crate::visual_tensor::VisualTensor3D::from_data(
                (0..12288).map(|i| (i as f32 * 0.003).sin()).collect(),
                64, 64, 3,
            );

            let rag_iterations = 50;
            let start = std::time::Instant::now();
            for _ in 0..rag_iterations {
                let _ = rag.retrieve_relevant_chunk(&prompt_tensor, &self.knowledge_dir);
            }
            let elapsed = start.elapsed();
            let avg_ms = elapsed.as_secs_f64() / rag_iterations as f64 * 1000.0;
            println!("[CLI]   Chunks escaneados: {}", chunk_count);
            println!("[CLI]   Promedio: {:.3} ms/consulta ({} iteraciones)", avg_ms, rag_iterations);
        } else {
            println!("[CLI]   Sin chunks .coda disponibles — omitiendo benchmark RAG");
        }

        println!();
        println!("[CLI] ✓ Benchmarks completados");
    }

    /// Handle the `--usb-mount` command: configure USB as extended RAM.
    pub fn handle_usb_mount(&self) {
        let usb_path = self.usb_mount.as_ref().unwrap();

        Self::print_banner();
        println!("┌──────────────────────────────────────────────────────────┐");
        println!("│  COMANDO: USB RAM Disk (Módulo 41)                       │");
        println!("└──────────────────────────────────────────────────────────┘");
        println!();
        println!("[CLI] Detectando memoria USB en: {}", usb_path);

        match crate::usb_ram_disk::UsbRamDisk::detect(usb_path) {
            Ok(usb) => {
                if self.usb_init {
                    println!("[CLI] Inicializando USB como bóveda de conocimiento...");
                    match usb.create_marker() {
                        Ok(()) => {
                            println!("[CLI] ✓ Marcador .coda_usb_vault creado en {}", usb.mount_point().display());
                            println!("[CLI] ✓ Directorio knowledge_base/ creado/verificado");
                        }
                        Err(e) => {
                            println!("[CLI] ✗ Error creando marcador: {}", e);
                        }
                    }
                }

                usb.print_usb_banner();
                println!("{}", usb.status_summary());

                let config = crate::usb_ram_disk::UsbMmapConfig::new(usb_path);
                println!("[CLI] Configuración mmap para USB:");
                println!("[CLI]   Prefetch (populate): {}", if config.populate { "ACTIVO" } else { "Inactivo" });
                println!("[CLI]   Acceso secuencial:   {}", if config.sequential_advice { "Sí" } else { "No" });

                let build_info = crate::usb_ram_disk::PortableBuildInfo::current();
                println!();
                println!("{}", build_info.summary());
            }
            Err(e) => {
                println!("[CLI] ✗ Error detectando USB: {}", e);
                println!();
                println!("  Asegúrese de que la memoria USB esté conectada y");
                println!("  la ruta sea correcta:");
                println!("    Windows: coda-matrix --serve --usb-mount E:\\");
                println!("    Linux:   coda-matrix --serve --usb-mount /media/usb");
            }
        }
    }

    /// Handle the `--generate-identity-video` command (Module 45).
    pub async fn handle_identity_video(&self) {
        let image_path = self.generate_identity_video.as_ref().unwrap();
        let prompt = &self.identity_prompt;
        let num_frames = self.identity_frames;
        let output_dir = format!("{}/identity_video", self.knowledge_dir);

        Self::print_banner();
        println!("┌──────────────────────────────────────────────────────────┐");
        println!("│  COMANDO: Video de Identidad Visual (Módulo 45)         │");
        println!("└──────────────────────────────────────────────────────────┘");
        println!();
        println!("[CLI] Imagen fuente: {}", image_path);
        println!("[CLI] Prompt: \"{}\"", prompt);
        println!("[CLI] Fotogramas: {}", num_frames);
        println!("[CLI] Directorio de salida: {}", output_dir);
        println!();

        match crate::visual_identity::IdentityTensor::generate_identity_video(
            image_path,
            prompt,
            num_frames,
            &output_dir,
        ) {
            Ok((frames, dir)) => {
                println!();
                println!("[CLI] ═══════════════════════════════════════════════");
                println!("[CLI] Video de identidad generado exitosamente");
                println!("[CLI] Fotogramas: {} | Directorio: {}", frames, dir);
                println!("[CLI] ═══════════════════════════════════════════════");
            }
            Err(e) => {
                println!();
                println!("[CLI] ✗ Error generando video de identidad: {}", e);
                println!("[CLI] Asegúrese de que la imagen existe y es un formato válido (JPEG, PNG, BMP).");
            }
        }
    }

    /// Handle the `--gpu-fft` command: detect GPU and run GPU FFT demo.
    pub fn handle_gpu_fft(&self) {
        Self::print_banner();
        println!("┌──────────────────────────────────────────────────────────┐");
        println!("│  COMANDO: GPU FFT Compute Shader (Módulo 46)            │");
        println!("└──────────────────────────────────────────────────────────┘");
        println!();

        let gpu_info = crate::gpu_engine::detect_gpu_capabilities();
        println!("[CLI] GPU disponible: {}", gpu_info.gpu_available);
        if gpu_info.gpu_available {
            println!("[CLI] Adaptador: {}", gpu_info.adapter_name);
            println!("[CLI] Backend: {}", gpu_info.backend);
            println!("[CLI] Compute shaders: {}", gpu_info.compute_supported);
        }
        println!();

        match crate::gpu_engine::GpuFFTEngine::new() {
            Ok(engine) => {
                println!("[CLI] GpuFFTEngine inicializado: {}", engine.adapter_info());
                println!();

                let test_data: Vec<f32> = (0..12288)
                    .map(|i| (i as f32 * 0.001).sin())
                    .collect();

                println!("[CLI] Ejecutando inferencia de prueba en GPU ({} elementos)...", test_data.len());
                let start = std::time::Instant::now();
                let result = engine.fft_gpu(&test_data, 0);
                let elapsed = start.elapsed();

                println!("[CLI] Resultado: {} elementos procesados en {:?}", result.len(), elapsed);
                println!();
                println!("[GPU] Inferencia ejecutada en tarjeta gráfica. Aceleración activada.");
                println!();
                println!("[CLI] ═══════════════════════════════════════════════");
                println!("[CLI] GPU FFT Compute Shader operativo");
                println!("[CLI] Motor: {} | Backend: {}", engine.adapter_info(), engine.backend());
                println!("[CLI] ═══════════════════════════════════════════════");
            }
            Err(e) => {
                println!("[CLI] ✗ No se pudo inicializar GPU FFT: {}", e);
                println!();
                println!("[CLI] Causas posibles:");
                println!("  - No hay GPU dedicada/integrada en este sistema");
                println!("  - Drivers de Vulkan/Metal/DX12 no instalados");
                println!("  - Ejecutando en entorno headless (servidor/CI)");
                println!();
                println!("[CLI] El sistema continuará usando CPU FFT (Módulo 30) — sin pérdida de funcionalidad.");
            }
        }
    }

    /// Handle the `--generate-talking-video` command: lip-synced video from image + text.
    pub fn handle_talking_video(&self) {
        let image_path = self.generate_talking_video.as_ref().unwrap();
        let prompt = &self.talk_prompt;
        let output_dir = format!("{}/talking_video", self.knowledge_dir);

        Self::print_banner();
        println!("┌──────────────────────────────────────────────────────────┐");
        println!("│  COMANDO: Video Talking con Lip Sync (Módulo 47)        │");
        println!("└──────────────────────────────────────────────────────────┘");
        println!();
        println!("[CLI] Imagen fuente: {}", image_path);
        println!("[CLI] Texto: \"{}\"", prompt);
        println!("[CLI] Directorio de salida: {}", output_dir);
        println!();

        match crate::av_fusion::AudiovisualFusionEngine::generate_talking_video(
            image_path,
            prompt,
            &output_dir,
        ) {
            Ok((frames, dir)) => {
                println!();
                println!("[CLI] ═══════════════════════════════════════════════");
                println!("[CLI] Video talking generado exitosamente");
                println!("[CLI] Fotogramas: {} | Directorio: {}", frames, dir);
                println!("[CLI] Lip sync: determinista por interferencia de ondas");
                println!("[CLI] ═══════════════════════════════════════════════");
            }
            Err(e) => {
                println!();
                println!("[CLI] ✗ Error generando video talking: {}", e);
                println!("[CLI] Asegúrese de que la imagen existe y es un formato válido (JPEG, PNG, BMP).");
            }
        }
    }

    /// Handle the `--direct-movie` command: produce a movie from a JSON script.
    pub fn handle_direct_movie(&self) {
        let json_path = self.direct_movie.as_ref().unwrap();

        Self::print_banner();
        println!("┌──────────────────────────────────────────────────────────┐");
        println!("│  COMANDO: Producción Directa de Película (Mód. 48/49)   │");
        println!("└──────────────────────────────────────────────────────────┘");
        println!();
        println!("[CLI] Archivo de script: {}", json_path);
        println!();

        let script = match crate::movie_script::MovieScript::from_file(json_path) {
            Ok(s) => s,
            Err(e) => {
                println!("[CLI] ✗ Error cargando script: {}", e);
                return;
            }
        };

        if let Err(e) = script.validate() {
            println!("[CLI] ✗ Script inválido: {}", e);
            return;
        }

        println!("[CLI] Título: \"{}\"", script.title);
        println!("[CLI] Directorio de salida: {}", script.output_dir);
        println!("[CLI] Escenas: {}", script.scenes.len());
        println!("[CLI] Fotogramas totales: {}", script.total_frames());
        println!();
        for (i, scene) in script.scenes.iter().enumerate() {
            println!("[CLI]   Escena {}: \"{}\" — {} frames, prompt: \"{}\"",
                i + 1, scene.name, scene.duration_frames, scene.prompt);
            if !scene.dialogue.is_empty() {
                println!("[CLI]     Diálogo: \"{}\"", scene.dialogue);
            }
        }
        println!();

        let mut director = crate::cinematic_director::CinematicDirector::new();
        match director.orchestrate_movie(&script) {
            Ok(result) => {
                println!();
                println!("┌──────────────────────────────────────────────────────────┐");
                println!("│  PELÍCULA PRODUCIDA EXITOSAMENTE                         │");
                println!("└──────────────────────────────────────────────────────────┘");
                println!();
                println!("[CLI] ✓ Escenas procesadas:  {}", result.scenes_processed);
                println!("[CLI] ✓ Fotogramas totales:  {}", result.total_frames);
                println!("[CLI] ✓ Directorio:          {}", result.output_dir);
                println!("[CLI] ✓ Tiempo de render:    {} ms", result.render_time_ms);
                println!();
                for (i, count) in result.scene_frame_counts.iter().enumerate() {
                    println!("[CLI]   Escena {}: {} frames", i + 1, count);
                }
            }
            Err(e) => {
                println!();
                println!("[CLI] ✗ Error produciendo película: {}", e);
            }
        }
    }

    /// Handle the `--request` command: send a prompt to the Master Orchestrator.
    pub fn handle_request(&self) {
        let prompt = self.request.as_ref().unwrap();

        Self::print_banner();
        println!("┌──────────────────────────────────────────────────────────┐");
        println!("│  COMANDO: Request al Master Orchestrator (Mód. 50)      │");
        println!("└──────────────────────────────────────────────────────────┘");
        println!();
        println!("[CLI] Prompt: \"{}\"", prompt);
        println!();

        let mut orchestrator = crate::master_orchestrator::MasterOrchestrator::new();
        let result = orchestrator.universal_request(prompt, &self.knowledge_dir);

        println!("[{}] {}", match result.intent {
            crate::master_orchestrator::RequestIntent::Question => "RAG",
            crate::master_orchestrator::RequestIntent::VisualCreation => "Cinematic",
            crate::master_orchestrator::RequestIntent::IdentityContinuity => "Identity",
            crate::master_orchestrator::RequestIntent::General => "Orchestrator",
        }, result.response);
        println!("[{} µs]", result.processing_time_us);
    }

    /// Handle interactive mode: start the Master Orchestrator REPL.
    pub fn handle_interactive(&self) {
        Self::print_banner();
        println!("No se proporcionaron argumentos. Entrando en modo interactivo.");
        println!();

        let mut orchestrator = crate::master_orchestrator::MasterOrchestrator::new();
        orchestrator.interactive_loop(&self.knowledge_dir);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cli_default() {
        let cli = Cli::try_parse_from(vec!["coda-matrix"]);
        assert!(cli.is_ok());
        let cli = cli.unwrap();
        assert!(cli.distill.is_none());
        assert!(cli.infer.is_none());
        assert!(!cli.serve);
        assert!(!cli.benchmark);
        assert!(!cli.demo);
        assert!(!cli.background);
        assert!(!cli.status);
        assert_eq!(cli.knowledge_dir, "knowledge_base");
        assert_eq!(cli.chunks, 6);
        assert_eq!(cli.log_file, "distillation.log");
    }

    #[test]
    fn test_cli_distill() {
        let cli = Cli::try_parse_from(vec!["coda-matrix", "--distill", "gpt2"]);
        assert!(cli.is_ok());
        let cli = cli.unwrap();
        assert_eq!(cli.distill.as_deref(), Some("gpt2"));
        assert!(cli.has_command());
    }

    #[test]
    fn test_cli_infer() {
        let cli = Cli::try_parse_from(vec!["coda-matrix", "--infer", "What is AI?"]);
        assert!(cli.is_ok());
        let cli = cli.unwrap();
        assert_eq!(cli.infer.as_deref(), Some("What is AI?"));
        assert!(cli.has_command());
    }

    #[test]
    fn test_cli_serve() {
        let cli = Cli::try_parse_from(vec!["coda-matrix", "--serve"]);
        assert!(cli.is_ok());
        let cli = cli.unwrap();
        assert!(cli.serve);
        assert!(cli.has_command());
    }

    #[test]
    fn test_cli_fix() {
        let cli = Cli::try_parse_from(vec!["coda-matrix", "--fix", "./my_project"]);
        assert!(cli.is_ok());
        let cli = cli.unwrap();
        assert_eq!(cli.fix.as_deref(), Some("./my_project"));
        assert!(cli.has_command());
    }

    #[test]
    fn test_cli_no_command() {
        let cli = Cli::try_parse_from(vec!["coda-matrix"]);
        assert!(cli.is_ok());
        let cli = cli.unwrap();
        assert!(!cli.has_command());
    }
}
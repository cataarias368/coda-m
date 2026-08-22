//! Module 34/42/43: StreamingDistiller — Streaming LLM Distillation in Transit
//!
//! Implements "Destilación en Tránsito": connects to HuggingFace Hub via HTTP,
//! downloads model weights (e.g., LLaMA-3, Kimi-K3, GPT-2) in 512 KB chunks,
//! transmutes each chunk into a VisualTensor3D in RAM, applies FFT spectral
//! compression, saves the distilled tensor to disk as `.coda` files, and
//! immediately frees the original chunk from memory.
//!
//! # Architecture
//!
//! ```text
//! HuggingFace Hub ──HTTP GET (stream)──→ 512 KB chunks
//!                                         ↓
//!                                    Byte → f32 reinterpret
//!                                         ↓
//!                                    VisualTensor3D (64×64×3)
//!                                         ↓
//!                                    FFT spectral compression
//!                                         ↓
//!                                    Save as .coda file
//!                                         ↓
//!                                    Drop chunk (free RAM)
//! ```
//!
//! # Memory Discipline
//!
//! Each downloaded chunk is transmuted and saved to disk **before** the next
//! chunk is processed. The original `bytes` are dropped explicitly after
//! transmutation, ensuring peak RAM usage is bounded by:
//!
//! `chunk_size + tensor_size + fft_buffer_size ≈ 512 KB + 192 KB + 192 KB ≈ 896 KB`
//!
//! regardless of the total model size.
//!
//! # Multi-Shard Support (Module 43)
//!
//! Gigamodels like Kimi-K3 (594 GB) or LLaMA-3 70B are split into multiple
//! "shards" (e.g., `model-00001-of-00030.safetensors`). The distiller queries
//! the HuggingFace API to discover all `*.safetensors` files, then downloads
//! each shard sequentially with per-shard chunk prefixes (`shard1_chunk_000`,
//! `shard2_chunk_000`, etc.). Cache and resilience (Module 42) apply to each
//! shard independently.
//!
//! # Network Resilience (Module 42)
//!
//! If a network error occurs (timeout, DNS failure, connection reset), the
//! distiller **does not** abort to simulated mode. Instead, it retries the
//! failed chunk up to `MAX_RETRIES` times (default: 5) with a fixed backoff
//! delay of `RETRY_DELAY_SECS` seconds (default: 5). Only after all retries
//! are exhausted does it abort and save the progress for later resume.
//!
//! # Progress Tracking (Module 42)
//!
//! If the server provides a `Content-Length` header, real-time progress is
//! displayed: chunk count, percentage, bytes saved, and download speed.
//!
//! # Error Handling
//!
//! Network failures (no internet, DNS errors, HTTP 4xx/5xx) trigger
//! automatic retries with backoff. Only after `MAX_RETRIES` consecutive
//! failures does the distiller abort — **no panics**, **no simulated fallback**.

use crate::fourier_engine::FourierEngine;
use crate::knowledge_cache::SpectralCache;
use crate::visual_tensor::VisualTensor3D;

use futures_util::StreamExt;
use reqwest::Client;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

// ═══════════════════════════════════════════════════════════════
//  Constants
// ═══════════════════════════════════════════════════════════════

/// Streaming chunk size: 512 KB = 524,288 bytes.
///
/// Reduced from 1 MB to 512 KB for more stable downloads on slow
/// or intermittent connections (Module 42). Smaller chunks mean
/// less data lost per network interruption and finer-grained
/// retry granularity.
const CHUNK_SIZE: usize = 524_288;

/// Target tensor width for transmuted chunks.
const TENSOR_WIDTH: usize = 64;

/// Target tensor height for transmuted chunks.
const TENSOR_HEIGHT: usize = 64;

/// Target tensor depth (RGB channels).
const TENSOR_DEPTH: usize = 3;

/// Total elements in the target tensor (64 × 64 × 3 = 12,288).
const TENSOR_VOLUME: usize = TENSOR_WIDTH * TENSOR_HEIGHT * TENSOR_DEPTH;

/// Maximum number of retry attempts for a failed chunk download (Module 42).
///
/// After this many consecutive failures, the distiller aborts and saves
/// progress for later resume. Set to 5 for a total wait of up to 25 seconds
/// of backoff before giving up.
const MAX_RETRIES: u32 = 5;

/// Delay in seconds between retry attempts (Module 42).
///
/// A fixed 5-second delay gives the network time to recover from transient
/// issues (DNS flaps, router reconnections, mobile handoffs) without
/// hammering the server.
const RETRY_DELAY_SECS: u64 = 5;

/// HuggingFace Hub API base URL for file downloads.
const HF_API_BASE: &str = "https://huggingface.co";

/// HuggingFace Hub REST API base URL for model metadata (Module 43).
///
/// Querying this endpoint returns a JSON object with a `siblings` array
/// listing all files in the repository, which we use to discover shards.
const HF_API_ENDPOINT: &str = "https://huggingface.co/api/models";

/// Default output directory for distilled .coda files.
const DEFAULT_OUTPUT_DIR: &str = "knowledge_base";

// ═══════════════════════════════════════════════════════════════
//  StreamingDistiller — Async LLM Weight Streamer
// ═══════════════════════════════════════════════════════════════

/// Streaming LLM Distiller — downloads model weights from HuggingFace Hub
/// in chunks, transmutes them to visual tensors with FFT compression,
/// and saves distilled `.coda` files to disk.
///
/// # Example
///
/// ```rust,no_run
/// use coda_matrix_core::streaming_distiller::StreamingDistiller;
///
/// # #[tokio::main]
/// # async fn main() {
/// let mut distiller = StreamingDistiller::new("gpt2");
/// let result = distiller.stream_and_transmute().await;
/// match result {
///     Ok(stats) => println!("Distilled {} chunks", stats.chunks_processed),
///     Err(e) => println!("Error: {}", e),
/// }
/// # }
/// ```
pub struct StreamingDistiller {
    /// HuggingFace repository ID (e.g., "meta-llama/Meta-Llama-3-8B", "gpt2").
    hf_repo_id: String,
    /// File name within the repo to stream (default: "model.safetensors").
    model_file: String,
    /// HTTP client for streaming requests.
    client: Client,
    /// FFT engine for spectral compression.
    fft_engine: FourierEngine,
    /// Output directory for .coda files.
    output_dir: String,
    /// Spectral knowledge cache for resume support and deduplication.
    cache: SpectralCache,
    /// Whether to force simulated mode (Module 42: --simulate flag).
    ///
    /// When true, `stream_and_transmute()` skips network access and runs
    /// `stream_simulated()` instead. When false (default), network failures
    /// trigger retries rather than falling back to simulation.
    simulate: bool,
}

/// Statistics from a completed streaming distillation run.
#[derive(Debug, Clone)]
pub struct DistillationStats {
    /// Total number of chunks processed (newly distilled).
    pub chunks_processed: usize,
    /// Total number of chunks skipped (already in cache).
    pub chunks_skipped: usize,
    /// Total bytes downloaded from HuggingFace.
    pub total_bytes_downloaded: u64,
    /// Total bytes saved to disk (after FFT compression).
    pub total_bytes_saved: u64,
    /// Compression ratio (saved / downloaded).
    pub compression_ratio: f64,
    /// Total time elapsed in milliseconds.
    pub elapsed_ms: f64,
    /// HuggingFace repo ID that was distilled.
    pub repo_id: String,
    /// Resume byte offset (0 if fresh start, >0 if resuming).
    pub resume_offset: u64,
    /// Number of shards processed (Module 43). 1 for single-file models.
    pub shards_processed: usize,
    /// Total number of shards discovered (Module 43). 1 for single-file models.
    pub total_shards: usize,
}

impl StreamingDistiller {
    /// Create a new StreamingDistiller for a given HuggingFace model repo.
    ///
    /// # Arguments
    ///
    /// * `hf_repo_id` — The HuggingFace repository ID (e.g., "gpt2",
    ///   "meta-llama/Meta-Llama-3-8B").
    ///
    /// The HTTP client is configured with a 30-second timeout and
    /// streaming support for large file downloads.
    pub fn new(hf_repo_id: &str) -> Self {
        let client = Client::builder()
            .timeout(std::time::Duration::from_secs(600))   // Overall request timeout (10 min for large models)
            .connect_timeout(std::time::Duration::from_secs(30))  // Connection timeout
            .read_timeout(std::time::Duration::from_secs(60))     // Read timeout (Module 42: 60s for intermittent reds)
            .build()
            .unwrap_or_else(|_| Client::new());

        Self {
            hf_repo_id: hf_repo_id.to_string(),
            model_file: "model.safetensors".to_string(),
            client,
            fft_engine: FourierEngine::new(),
            output_dir: DEFAULT_OUTPUT_DIR.to_string(),
            cache: SpectralCache::new(),
            simulate: false,
        }
    }

    /// Create a StreamingDistiller with a custom model file name.
    pub fn with_model_file(hf_repo_id: &str, model_file: &str) -> Self {
        let mut distiller = Self::new(hf_repo_id);
        distiller.model_file = model_file.to_string();
        distiller
    }

    /// Create a StreamingDistiller with a custom output directory.
    pub fn with_output_dir(hf_repo_id: &str, output_dir: &str) -> Self {
        let mut distiller = Self::new(hf_repo_id);
        distiller.output_dir = output_dir.to_string();
        distiller
    }

    /// Get the HuggingFace repo ID.
    pub fn hf_repo_id(&self) -> &str {
        &self.hf_repo_id
    }

    /// Get the model file name.
    pub fn model_file(&self) -> &str {
        &self.model_file
    }

    /// Get a reference to the spectral cache.
    pub fn cache(&self) -> &SpectralCache {
        &self.cache
    }

    /// Get a mutable reference to the spectral cache.
    pub fn cache_mut(&mut self) -> &mut SpectralCache {
        &mut self.cache
    }

    /// Set simulate mode (Module 42).
    ///
    /// When `true`, `stream_and_transmute()` will skip network access
    /// and run `stream_simulated()` instead. When `false` (default),
    /// network failures trigger retries rather than falling back to
    /// simulated mode.
    pub fn set_simulate(&mut self, simulate: bool) {
        self.simulate = simulate;
    }

    /// Get the simulate flag.
    pub fn simulate(&self) -> bool {
        self.simulate
    }

    // ─────────────────────────────────────────────────────────
    //  fetch_shard_list — Multi-Shard Discovery (Module 43)
    // ─────────────────────────────────────────────────────────

    /// Query the HuggingFace Hub API to discover all `.safetensors` shards
    /// for a given repository.
    ///
    /// # API Response Structure
    ///
    /// The HuggingFace API at `https://huggingface.co/api/models/{repo}`
    /// returns JSON with a `siblings` array containing file entries:
    ///
    /// ```json
    /// {
    ///   "siblings": [
    ///     {"rfilename": "model-00001-of-00030.safetensors"},
    ///     {"rfilename": "model-00002-of-00030.safetensors"},
    ///     ...
    ///   ]
    /// }
    /// ```
    ///
    /// This method extracts all filenames matching `*.safetensors`, sorts
    /// them lexicographically (which matches the `00001-of-00030` numbering),
    /// and returns the list. If no `.safetensors` files are found, falls
    /// back to `["model.safetensors"]` as a default.
    ///
    /// # Errors
    ///
    /// Returns `Err(String)` if:
    /// - The HTTP request fails after `MAX_RETRIES` retries
    /// - The response is not valid JSON
    /// - The `siblings` field is missing or not an array
    ///
    /// **No panics** — all error paths return `Err(String)`.
    pub async fn fetch_shard_list(&self, repo: &str) -> Result<Vec<String>, String> {
        let api_url = format!("{}/{}", HF_API_ENDPOINT, repo);

        println!("[Streamer] Consultando API de HuggingFace para descubrir shards...");
        println!("[Streamer] API URL: {}", api_url);

        // Retry loop for API request (Module 42 resilience)
        let mut retries: u32 = 0;
        let response_text = loop {
            match self.client.get(&api_url).send().await {
                Ok(resp) => {
                    let status = resp.status();
                    if !status.is_success() {
                        return Err(format!(
                            "HuggingFace API error: {} (status {})\n\
                             URL: {}\n\
                             \n\
                             The model '{}' may not exist or may be private.",
                            status.canonical_reason().unwrap_or("Unknown"),
                            status.as_u16(),
                            api_url, repo
                        ));
                    }
                    // Read the full response body as text
                    match resp.text().await {
                        Ok(text) => break text,
                        Err(e) => {
                            return Err(format!("Failed to read API response body: {}", e));
                        }
                    }
                }
                Err(e) => {
                    retries += 1;
                    if retries > MAX_RETRIES {
                        return Err(format!(
                            "Failed to reach HuggingFace API after {} retries: {}",
                            MAX_RETRIES, e
                        ));
                    }
                    println!(
                        "[Streamer] ⚠ Error consultando API. Reintentando en {}s... (Intento {}/{})",
                        RETRY_DELAY_SECS, retries, MAX_RETRIES
                    );
                    tokio::time::sleep(std::time::Duration::from_secs(RETRY_DELAY_SECS)).await;
                }
            }
        };

        // Parse JSON to extract safetensors file list
        let safetensors_files = Self::parse_safetensors_from_json(&response_text)?;

        if safetensors_files.is_empty() {
            // No .safetensors found — fall back to default
            println!("[Streamer] No se encontraron archivos .safetensors en la API. Usando nombre por defecto.");
            Ok(vec!["model.safetensors".to_string()])
        } else if safetensors_files.len() == 1 {
            println!("[Streamer] Modelo de shard único detectado: {}", safetensors_files[0]);
            Ok(safetensors_files)
        } else {
            println!(
                "[Streamer] Modelo multi-shard detectado: {} shards encontrados",
                safetensors_files.len()
            );
            for (i, f) in safetensors_files.iter().enumerate() {
                println!("[Streamer]   Shard {}/{}: {}", i + 1, safetensors_files.len(), f);
            }
            Ok(safetensors_files)
        }
    }

    /// Parse the HuggingFace API JSON response to extract all `.safetensors` filenames.
    ///
    /// Handles multiple possible JSON structures:
    /// - `{"siblings": [{"rfilename": "..."}, ...]}` (standard)
    /// - `{"model_info": {"siblings": [...]}}` (alternative)
    /// - Falls back to scanning for any string matching `*.safetensors`
    fn parse_safetensors_from_json(json_text: &str) -> Result<Vec<String>, String> {
        let parsed: serde_json::Value = serde_json::from_str(json_text)
            .map_err(|e| format!("Failed to parse HuggingFace API JSON: {}", e))?;

        let mut files: Vec<String> = Vec::new();

        // Strategy 1: Look for "siblings" array at top level
        if let Some(siblings) = parsed.get("siblings").and_then(|v| v.as_array()) {
            for entry in siblings {
                if let Some(rfilename) = entry.get("rfilename").and_then(|v| v.as_str()) {
                    if rfilename.ends_with(".safetensors") {
                        files.push(rfilename.to_string());
                    }
                }
            }
        }

        // Strategy 2: Look for nested "model_info.siblings"
        if files.is_empty() {
            if let Some(model_info) = parsed.get("model_info") {
                if let Some(siblings) = model_info.get("siblings").and_then(|v| v.as_array()) {
                    for entry in siblings {
                        if let Some(rfilename) = entry.get("rfilename").and_then(|v| v.as_str()) {
                            if rfilename.ends_with(".safetensors") {
                                files.push(rfilename.to_string());
                            }
                        }
                    }
                }
            }
        }

        // Strategy 3: Deep scan for any string value ending in .safetensors
        if files.is_empty() {
            Self::scan_json_for_safetensors(&parsed, &mut files);
        }

        // Sort lexicographically (matches model-00001-of-00030 ordering)
        files.sort();

        Ok(files)
    }

    /// Recursively scan a JSON value for any string ending in `.safetensors`.
    ///
    /// This is a fallback strategy for unexpected API response structures.
    fn scan_json_for_safetensors(value: &serde_json::Value, results: &mut Vec<String>) {
        match value {
            serde_json::Value::String(s) => {
                if s.ends_with(".safetensors") {
                    results.push(s.clone());
                }
            }
            serde_json::Value::Array(arr) => {
                for item in arr {
                    Self::scan_json_for_safetensors(item, results);
                }
            }
            serde_json::Value::Object(map) => {
                for v in map.values() {
                    Self::scan_json_for_safetensors(v, results);
                }
            }
            _ => {}
        }
    }

    // ─────────────────────────────────────────────────────────
    //  stream_and_transmute — Main Streaming Pipeline
    // ─────────────────────────────────────────────────────────

    /// Stream model weights from HuggingFace and transmute each chunk.
    ///
    /// # Algorithm
    ///
    /// 1. Construct the download URL from the HuggingFace Hub API.
    /// 2. Issue an async HTTP GET with streaming response (with retries).
    /// 3. Read the response body in 512 KB chunks.
    /// 4. For each chunk:
    ///    a. Reinterpret bytes as f32 values (little-endian).
    ///    b. Reshape into a `VisualTensor3D(64, 64, 3)`.
    ///    c. Apply FFT spectral compression.
    ///    d. Save the compressed tensor as a `.coda` file.
    ///    e. Print progress with percentage, speed, and bytes saved.
    ///    f. **Drop the chunk** to free RAM.
    /// 5. Return `DistillationStats` with totals.
    ///
    /// # Network Resilience (Module 42)
    ///
    /// If `self.simulate` is `true`, runs `stream_simulated()` directly.
    /// Otherwise, network errors trigger up to `MAX_RETRIES` retries with
    /// `RETRY_DELAY_SECS`-second backoff between attempts. The distiller
    /// **never** falls back to simulated mode on its own — only after all
    /// retries are exhausted does it abort with `Err`.
    ///
    /// # Errors
    ///
    /// Returns `Err(String)` with a descriptive message for:
    /// - Network connectivity failures after `MAX_RETRIES` retries
    /// - HTTP errors (4xx, 5xx) that are not retryable
    /// - File I/O errors when saving .coda files
    ///
    /// **No panics** — all error paths return `Err(String)`.
    pub async fn stream_and_transmute(&mut self) -> Result<DistillationStats, String> {
        // ── Module 42: If --simulate flag is set, go directly to simulated mode ──
        if self.simulate {
            println!("[Streamer] ⚠ Flag --simulate activo. Ejecutando destilación simulada.");
            return self.stream_simulated(6).await;
        }

        let total_start = Instant::now();

        // ── Step 1: Discover all shards via HuggingFace API (Module 43) ──
        let shard_list = self.fetch_shard_list(&self.hf_repo_id).await?;
        let total_shards = shard_list.len();

        // ── Step 1b: Check cache for resume offset ──
        let resume_offset = self.cache.get_resume_offset();
        let cached_chunks = self.cache.chunk_count();

        println!("[Streamer] ═══════════════════════════════════════════════");
        println!("[Streamer] Streaming LLM Distillation en Tránsito");
        println!("[Streamer] Repo: {}", self.hf_repo_id);
        println!("[Streamer] Shards: {} archivo(s) .safetensors", total_shards);
        println!("[Streamer] Tamaño de fragmento: {} bytes ({:.1} KB)",
            CHUNK_SIZE, CHUNK_SIZE as f64 / 1024.0);
        println!("[Streamer] Resiliencia de red: {} reintentos, {}s de espera (Mód. 42)",
            MAX_RETRIES, RETRY_DELAY_SECS);
        println!("[Streamer] Timeout de lectura: 60 segundos (Mód. 42)");
        println!("[Streamer] Multi-shard: Mód. 43 activo");
        if resume_offset > 0 {
            println!("[Cache] Reanudando destilación desde el offset {} ({:.1} MB)",
                resume_offset, resume_offset as f64 / (1024.0 * 1024.0));
            println!("[Cache] Trozos en caché: {}", cached_chunks);
        }
        println!("[Streamer] ═══════════════════════════════════════════════");
        println!();

        // ── Step 2: Ensure output directory exists ──
        if !Path::new(&self.output_dir).exists() {
            fs::create_dir_all(&self.output_dir)
                .map_err(|e| format!("Failed to create output dir '{}': {}", self.output_dir, e))?;
        }

        // ── Step 3: Iterate over shards, distill each one (Module 43) ──
        let mut total_chunks_processed: usize = 0;
        let mut total_chunks_skipped: usize = 0;
        let mut total_bytes_downloaded: u64 = 0;
        let mut total_bytes_saved: u64 = 0;
        let mut shards_processed: usize = 0;

        for (shard_idx, shard_filename) in shard_list.iter().enumerate() {
            let shard_num = shard_idx + 1;
            let shard_prefix = format!("shard{}", shard_num);

            println!();
            println!("[Streamer] ═══════════════════════════════════════════════");
            println!("[Streamer] Iniciando descarga de Shard {}/{}: {}",
                shard_num, total_shards, shard_filename);
            println!("[Streamer] ═══════════════════════════════════════════════");
            println!();

            // Construct download URL for this shard
            let url = format!(
                "{}/{}/resolve/main/{}",
                HF_API_BASE, self.hf_repo_id, shard_filename
            );
            println!("[Streamer] URL: {}", url);

            // Issue streaming HTTP GET with retry (Module 42)
            println!("[Streamer] Conectando a HuggingFace Hub...");

            let mut connection_retries: u32 = 0;
            let response = loop {
                let request = self.client.get(&url);

                match request.send().await {
                    Ok(resp) => {
                        let status = resp.status();
                        if !status.is_success() {
                            return Err(format!(
                                "HTTP error from HuggingFace: {} (status {})\n\
                                 URL: {}\n\
                                 Shard: {}/{} ({})\n\
                                 \n\
                                 Possible causes:\n\
                                 - The model '{}' does not exist or is private\n\
                                 - The shard file '{}' is missing from the repository\n\
                                 - Rate limiting or server error\n\
                                 \n\
                                 Try: https://huggingface.co/{} to verify the model exists",
                                status.canonical_reason().unwrap_or("Unknown"),
                                status.as_u16(),
                                url,
                                shard_num, total_shards, shard_filename,
                                self.hf_repo_id,
                                shard_filename,
                                self.hf_repo_id
                            ));
                        }
                        println!("[Streamer] ✓ Conexión establecida (HTTP {})", status.as_u16());
                        break resp;
                    }
                    Err(e) => {
                        connection_retries += 1;
                        if connection_retries > MAX_RETRIES {
                            let error_kind = if e.is_connect() {
                                "Connection failed"
                            } else if e.is_timeout() {
                                "Connection timed out"
                            } else {
                                "Network error"
                            };

                            return Err(format!(
                                "{}: {} (after {} retries)\n\
                                 Shard: {}/{} ({})\n\
                                 \n\
                                 ╔══════════════════════════════════════════════════════════════╗\n\
                                 ║  No se pudo conectar a HuggingFace Hub                   ║\n\
                                 ╠══════════════════════════════════════════════════════════════╣\n\
                                 ║                                                            ║\n\
                                 ║  Se agotaron los reintentos. Progreso guardado en caché. ║\n\
                                 ║  Reconecte el cable de red y reintente. La IA retomará   ║\n\
                                 ║  exactamente donde se quedó.                               ║\n\
                                 ╚══════════════════════════════════════════════════════════════╝",
                                error_kind, e, MAX_RETRIES,
                                shard_num, total_shards, shard_filename
                            ));
                        }

                        println!(
                            "[Streamer] ⚠ Error de red. Reintentando en {} segundos... (Intento {}/{})",
                            RETRY_DELAY_SECS, connection_retries, MAX_RETRIES
                        );
                        println!("[Streamer]   Error: {}", e);
                        tokio::time::sleep(std::time::Duration::from_secs(RETRY_DELAY_SECS)).await;
                    }
                }
            };

            println!();

            // Extract Content-Length for this shard
            let shard_content_length: Option<u64> = response
                .headers()
                .get("content-length")
                .and_then(|v| v.to_str().ok())
                .and_then(|v| v.parse::<u64>().ok());

            if let Some(total) = shard_content_length {
                let total_mb = total as f64 / (1024.0 * 1024.0);
                let estimated_chunks = (total as usize + CHUNK_SIZE - 1) / CHUNK_SIZE;
                println!(
                    "[Streamer] Content-Length: {} bytes ({:.1} MB) ≈ {} chunks estimados",
                    total, total_mb, estimated_chunks
                );
            } else {
                println!("[Streamer] Content-Length no disponible para este shard.");
            }

            // Stream this shard in chunks
            let mut shard_chunk_idx: usize = 0;
            let mut shard_bytes_downloaded: u64 = 0;
            let mut shard_bytes_saved: u64 = 0;
            let mut shard_chunks_processed: usize = 0;
            let mut shard_chunks_skipped: usize = 0;
            let mut chunk_buffer: Vec<u8> = Vec::with_capacity(CHUNK_SIZE);
            let mut consecutive_stream_errors: u32 = 0;
            let shard_start = Instant::now();

            let mut stream = response.bytes_stream();

            while let Some(chunk_result) = stream.next().await {
                let chunk = match chunk_result {
                    Ok(bytes) => bytes,
                    Err(e) => {
                        consecutive_stream_errors += 1;
                        if consecutive_stream_errors > MAX_RETRIES {
                            return Err(format!(
                                "Error de lectura del stream después de {} reintentos: {}\n\
                                 Shard: {}/{} ({})\n\
                                 Progreso guardado: {} chunks procesados, {} bytes descargados.\n\
                                 Reconecte y la destilación retomará desde este punto.",
                                MAX_RETRIES, e,
                                shard_num, total_shards, shard_filename,
                                total_chunks_processed + shard_chunks_processed,
                                total_bytes_downloaded + shard_bytes_downloaded
                            ));
                        }

                        println!(
                            "[Streamer] ⚠ Error de red en lectura. Reintentando en {} segundos... (Intento {}/{})",
                            RETRY_DELAY_SECS, consecutive_stream_errors, MAX_RETRIES
                        );
                        println!("[Streamer]   Error: {}", e);
                        tokio::time::sleep(std::time::Duration::from_secs(RETRY_DELAY_SECS)).await;
                        continue;
                    }
                };

                consecutive_stream_errors = 0;
                chunk_buffer.extend_from_slice(&chunk);
                shard_bytes_downloaded += chunk.len() as u64;

                // Process complete chunks
                while chunk_buffer.len() >= CHUNK_SIZE {
                    let data: Vec<u8> = chunk_buffer.drain(..CHUNK_SIZE).collect();

                    // Module 43: Per-shard chunk ID prefix
                    let chunk_id = format!("{}_chunk_{:03}", shard_prefix, shard_chunk_idx);

                    // Cache check
                    if self.cache.has_chunk(&chunk_id) {
                        shard_chunks_skipped += 1;
                        shard_chunk_idx += 1;
                        drop(data);
                        continue;
                    }

                    let _chunk_start = Instant::now();

                    let floats = Self::bytes_to_floats(&data);
                    let tensor = Self::build_tensor(floats, shard_chunk_idx);
                    let compressed = self.apply_fft_compression(&tensor);

                    let filename = format!("{}/{}.coda", self.output_dir, chunk_id);
                    let saved_bytes = self.save_coda_file(&compressed, &filename)?;

                    shard_bytes_saved += saved_bytes;
                    shard_chunks_processed += 1;
                    self.cache.register_chunk(&chunk_id, &filename);

                    // Progress tracking (Module 42)
                    let saved_mb = shard_bytes_saved as f64 / (1024.0 * 1024.0);
                    let elapsed_secs = shard_start.elapsed().as_secs_f64();
                    let speed_mbps = if elapsed_secs > 0.0 {
                        shard_bytes_downloaded as f64 / (1024.0 * 1024.0) / elapsed_secs
                    } else {
                        0.0
                    };

                    if let Some(total_len) = shard_content_length {
                        let total_chunks = (total_len as usize + CHUNK_SIZE - 1) / CHUNK_SIZE;
                        let current_idx = shard_chunks_processed + shard_chunks_skipped;
                        let pct = if total_chunks > 0 {
                            current_idx as f64 / total_chunks as f64 * 100.0
                        } else {
                            0.0
                        };
                        println!(
                            "[Shard {}/{}] Progreso: {}/{} chunks ({:.1}%) | {:.1} MB guardados | Velocidad: {:.1} MB/s",
                            shard_num, total_shards,
                            current_idx, total_chunks, pct, saved_mb, speed_mbps
                        );
                    } else {
                        println!(
                            "[Shard {}/{}] Chunk {} ({} bytes) → {:.1} MB guardados | {:.1} MB/s",
                            shard_num, total_shards,
                            chunk_id, CHUNK_SIZE, saved_mb, speed_mbps
                        );
                    }

                    drop(data);
                    shard_chunk_idx += 1;
                }
            }

            // Process remaining bytes in buffer (partial last chunk)
            if !chunk_buffer.is_empty() {
                let chunk_id = format!("{}_chunk_{:03}", shard_prefix, shard_chunk_idx);
                let remaining = chunk_buffer.len();

                if !self.cache.has_chunk(&chunk_id) {
                    let floats = Self::bytes_to_floats(&chunk_buffer);
                    let tensor = Self::build_tensor(floats, shard_chunk_idx);
                    let compressed = self.apply_fft_compression(&tensor);
                    let filename = format!("{}/{}.coda", self.output_dir, chunk_id);
                    let saved_bytes = self.save_coda_file(&compressed, &filename)?;

                    shard_bytes_saved += saved_bytes;
                    shard_chunks_processed += 1;
                    shard_bytes_downloaded += remaining as u64;
                    self.cache.register_chunk(&chunk_id, &filename);

                    let saved_kb = saved_bytes as f64 / 1024.0;
                    println!(
                        "[Shard {}/{}] Chunk {} ({} bytes) → {:.0} KB guardados",
                        shard_num, total_shards, chunk_id, remaining, saved_kb
                    );
                } else {
                    shard_chunks_skipped += 1;
                }
                chunk_buffer.clear();
            }

            // Accumulate shard stats into total
            total_chunks_processed += shard_chunks_processed;
            total_chunks_skipped += shard_chunks_skipped;
            total_bytes_downloaded += shard_bytes_downloaded;
            total_bytes_saved += shard_bytes_saved;
            shards_processed += 1;

            println!();
            println!("[Streamer] ✓ Shard {}/{} completado: {} | {} chunks | {:.1} MB descargados | {:.1} MB guardados",
                shard_num, total_shards, shard_filename,
                shard_chunks_processed,
                shard_bytes_downloaded as f64 / (1024.0 * 1024.0),
                shard_bytes_saved as f64 / (1024.0 * 1024.0));
        }

        // ── Step 4: Compute final statistics ──
        let elapsed_ms = total_start.elapsed().as_secs_f64() * 1000.0;
        let compression_ratio = if total_bytes_downloaded > 0 {
            total_bytes_saved as f64 / total_bytes_downloaded as f64
        } else {
            0.0
        };

        let stats = DistillationStats {
            chunks_processed: total_chunks_processed,
            chunks_skipped: total_chunks_skipped,
            total_bytes_downloaded,
            total_bytes_saved,
            compression_ratio,
            elapsed_ms,
            repo_id: self.hf_repo_id.clone(),
            resume_offset,
            shards_processed,
            total_shards,
        };

        println!();
        println!("[Streamer] ═══════════════════════════════════════════════");
        println!("[Streamer] Destilación streaming completada");
        println!("[Streamer] Shards procesados:    {}/{}", stats.shards_processed, stats.total_shards);
        println!("[Streamer] Chunks procesados:    {}", stats.chunks_processed);
        println!("[Streamer] Chunks omitidos:      {} (caché)", stats.chunks_skipped);
        println!("[Streamer] Bytes descargados:    {} ({:.1} MB)",
            stats.total_bytes_downloaded,
            stats.total_bytes_downloaded as f64 / (1024.0 * 1024.0));
        println!("[Streamer] Bytes guardados:      {} ({:.1} MB)",
            stats.total_bytes_saved,
            stats.total_bytes_saved as f64 / (1024.0 * 1024.0));
        println!("[Streamer] Ratio de compresión:  {:.3}", stats.compression_ratio);
        println!("[Streamer] Tiempo total:         {:.1} ms ({:.2} s)",
            stats.elapsed_ms, stats.elapsed_ms / 1000.0);
        println!("[Streamer] Offset de reanudación: {} bytes", stats.resume_offset);
        println!("[Streamer] Memoria RAM máxima:   ~{:.1} KB (1 chunk + tensor + FFT)",
            (CHUNK_SIZE + TENSOR_VOLUME * 4 + TENSOR_VOLUME * 4) as f64 / 1024.0);
        println!("[Streamer] Resiliencia de red:    Mód. 42 ({} reintentos, {}s backoff)",
            MAX_RETRIES, RETRY_DELAY_SECS);
        println!("[Streamer] Multi-shard:           Mód. 43 ({} shards)", stats.total_shards);
        println!("[Streamer] ═══════════════════════════════════════════════");

        Ok(stats)
    }

    // ─────────────────────────────────────────────────────────
    //  Byte → f32 Reinterpretation
    // ─────────────────────────────────────────────────────────

    /// Reinterpret a byte slice as f32 values (little-endian).
    ///
    /// Groups bytes into 4-byte chunks and converts each to an f32.
    /// Remaining bytes (if the length is not a multiple of 4) are
    /// zero-padded to form a complete f32.
    fn bytes_to_floats(bytes: &[u8]) -> Vec<f32> {
        let n_complete = bytes.len() / 4;
        let mut floats = Vec::with_capacity(n_complete + 1);

        for i in 0..n_complete {
            let offset = i * 4;
            let raw: [u8; 4] = [
                bytes[offset],
                bytes[offset + 1],
                bytes[offset + 2],
                bytes[offset + 3],
            ];
            let value = f32::from_le_bytes(raw);
            // Clamp extreme values to prevent NaN/Inf in FFT
            let clamped = if value.is_nan() { 0.0 } else { value.clamp(-1e6, 1e6) };
            floats.push(clamped);
        }

        // Handle remaining bytes (0-3 leftover bytes)
        let remainder = bytes.len() % 4;
        if remainder > 0 {
            let offset = n_complete * 4;
            let mut raw = [0u8; 4];
            for i in 0..remainder {
                raw[i] = bytes[offset + i];
            }
            let value = f32::from_le_bytes(raw);
            let clamped = if value.is_nan() { 0.0 } else { value.clamp(-1e6, 1e6) };
            floats.push(clamped);
        }

        floats
    }

    // ─────────────────────────────────────────────────────────
    //  Tensor Construction
    // ─────────────────────────────────────────────────────────

    /// Build a `VisualTensor3D(64, 64, 3)` from a flat vector of f32 values.
    ///
    /// The input floats are tiled/repeated to fill the 64×64×3 = 12288
    /// element volume. A chunk-index-dependent phase modulation is applied
    /// to ensure different chunks produce visually distinct tensors.
    fn build_tensor(floats: Vec<f32>, chunk_idx: usize) -> VisualTensor3D {
        if floats.is_empty() {
            return VisualTensor3D::new(TENSOR_WIDTH, TENSOR_HEIGHT, TENSOR_DEPTH);
        }

        let mut data = vec![0.0f32; TENSOR_VOLUME];

        // Tile the float values to fill the tensor volume
        let len = floats.len();
        let phase_offset = chunk_idx as f32 * 0.1;

        for (i, slot) in data.iter_mut().enumerate() {
            let base_val = floats[i % len];

            // Apply chunk-specific phase modulation for visual diversity
            let x = (i % TENSOR_WIDTH) as f32 / TENSOR_WIDTH as f32;
            let y = ((i / TENSOR_WIDTH) % TENSOR_HEIGHT) as f32 / TENSOR_HEIGHT as f32;
            let spatial_phase = (x * std::f32::consts::PI + y * std::f32::consts::PI * 0.5
                + phase_offset).cos();

            *slot = base_val * (0.8 + 0.2 * spatial_phase);
        }

        let mut tensor = VisualTensor3D::from_data(data, TENSOR_WIDTH, TENSOR_HEIGHT, TENSOR_DEPTH);
        tensor.label = format!("stream_chunk_{:03}", chunk_idx);
        tensor
    }

    // ─────────────────────────────────────────────────────────
    //  FFT Spectral Compression
    // ─────────────────────────────────────────────────────────

    /// Apply FFT spectral compression to a visual tensor.
    ///
    /// Computes the forward FFT, takes the magnitude spectrum (discarding
    /// phase), then applies inverse FFT to get a spectrally compressed
    /// representation. The result has reduced information content but
    /// preserves the dominant spectral features.
    fn apply_fft_compression(&self, tensor: &VisualTensor3D) -> Vec<f32> {
        // Forward FFT: spatial domain → frequency domain
        let spectrum = self.fft_engine.forward_fft(&tensor.data);

        // Magnitude spectrum: |F(k)| — discards phase information
        // This is the compression step: phase is removed, halving
        // the information content (real + imag → magnitude only)
        let magnitude: Vec<f32> = spectrum.iter().map(|&v| v.abs()).collect();

        // Inverse FFT: frequency domain → spatial domain
        // The result is a spectrally compressed version of the original
        let compressed = self.fft_engine.inverse_fft(&magnitude);

        // Normalize to prevent unbounded growth
        let peak: f32 = compressed.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        if peak > 1e-10 {
            let scale = 1.0 / peak;
            compressed.iter().map(|&v| v * scale).collect()
        } else {
            compressed
        }
    }

    // ─────────────────────────────────────────────────────────
    //  .coda File Format — Save Compressed Tensor
    // ─────────────────────────────────────────────────────────

    /// Save a compressed tensor to disk as a `.coda` file.
    ///
    /// # File Format
    ///
    /// ```text
    /// [4 bytes]  Magic: "CODA"
    /// [4 bytes]  Version: u32 LE (1)
    /// [4 bytes]  Width: u32 LE
    /// [4 bytes]  Height: u32 LE
    /// [4 bytes]  Depth: u32 LE
    /// [4 bytes]  Data length: u32 LE (N)
    /// [N×? bytes] f32 data (little-endian)
    /// ```
    ///
    /// Returns the number of bytes written.
    fn save_coda_file(&self, data: &[f32], filename: &str) -> Result<u64, String> {
        let mut file = fs::File::create(filename)
            .map_err(|e| format!("Failed to create .coda file '{}': {}", filename, e))?;

        // Magic header
        file.write_all(b"CODA")
            .map_err(|e| format!("Failed to write magic: {}", e))?;

        // Version
        file.write_all(&1u32.to_le_bytes())
            .map_err(|e| format!("Failed to write version: {}", e))?;

        // Dimensions
        file.write_all(&(TENSOR_WIDTH as u32).to_le_bytes())
            .map_err(|e| format!("Failed to write width: {}", e))?;
        file.write_all(&(TENSOR_HEIGHT as u32).to_le_bytes())
            .map_err(|e| format!("Failed to write height: {}", e))?;
        file.write_all(&(TENSOR_DEPTH as u32).to_le_bytes())
            .map_err(|e| format!("Failed to write depth: {}", e))?;

        // Data length
        file.write_all(&(data.len() as u32).to_le_bytes())
            .map_err(|e| format!("Failed to write data length: {}", e))?;

        // f32 data (little-endian)
        for &value in data {
            file.write_all(&value.to_le_bytes())
                .map_err(|e| format!("Failed to write f32 value: {}", e))?;
        }

        let metadata = fs::metadata(filename)
            .map_err(|e| format!("Failed to stat file '{}': {}", filename, e))?;

        Ok(metadata.len())
    }

    // ─────────────────────────────────────────────────────────
    //  .coda File Format — Load Compressed Tensor
    // ─────────────────────────────────────────────────────────

    /// Load a `.coda` file from disk and reconstruct the tensor data.
    ///
    /// Validates the magic header, version, and dimensions before
    /// reading the f32 data.
    pub fn load_coda_file(filename: &str) -> Result<Vec<f32>, String> {
        let bytes = fs::read(filename)
            .map_err(|e| format!("Failed to read .coda file '{}': {}", filename, e))?;

        if bytes.len() < 24 {
            return Err(format!("File too small to be a valid .coda file: {} bytes", bytes.len()));
        }

        // Validate magic
        if &bytes[0..4] != b"CODA" {
            return Err("Invalid .coda magic header (expected 'CODA')".to_string());
        }

        // Read version
        let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        if version != 1 {
            return Err(format!("Unsupported .coda version: {} (expected 1)", version));
        }

        // Read dimensions (for validation)
        let width = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        let height = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
        let depth = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]) as usize;
        let data_len = u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]) as usize;

        // Read f32 data
        let header_size = 24;
        let expected_size = header_size + data_len * 4;
        if bytes.len() < expected_size {
            return Err(format!(
                "File truncated: expected {} bytes, got {}",
                expected_size, bytes.len()
            ));
        }

        let mut data = Vec::with_capacity(data_len);
        for i in 0..data_len {
            let offset = header_size + i * 4;
            let raw: [u8; 4] = [bytes[offset], bytes[offset + 1], bytes[offset + 2], bytes[offset + 3]];
            data.push(f32::from_le_bytes(raw));
        }

        // Validate dimensions match
        let expected_len = width * height * depth;
        if data_len != expected_len {
            return Err(format!(
                "Data length mismatch: header says {} elements, dimensions say {}×{}×{} = {}",
                data_len, width, height, depth, expected_len
            ));
        }

        Ok(data)
    }

    // ─────────────────────────────────────────────────────────
    //  Simulated Stream (Offline Testing)
    // ─────────────────────────────────────────────────────────

    /// Run a simulated streaming distillation without network access.
    ///
    /// Generates synthetic byte chunks (simulating downloaded model weights)
    /// and processes them through the same transmutation pipeline.
    /// Uses the SpectralCache to skip already-distilled chunks.
    /// Useful for testing and demonstration when no internet is available.
    pub async fn stream_simulated(&mut self, num_chunks: usize) -> Result<DistillationStats, String> {
        let total_start = Instant::now();

        let resume_offset = self.cache.get_resume_offset();
        let cached_chunks = self.cache.chunk_count();

        println!("[Streamer] ═══════════════════════════════════════════════");
        println!("[Streamer] Simulación de Streaming (sin red)");
        println!("[Streamer] Repo: {} (simulado)", self.hf_repo_id);
        println!("[Streamer] Chunks simulados: {}", num_chunks);
        println!("[Streamer] Tamaño de fragmento: {} bytes ({:.1} KB)",
            CHUNK_SIZE, CHUNK_SIZE as f64 / 1024.0);
        if cached_chunks > 0 {
            println!("[Cache] Trozos en caché: {} (offset: {} bytes)", cached_chunks, resume_offset);
        }
        println!("[Streamer] ═══════════════════════════════════════════════");
        println!();

        // Ensure output directory exists
        if !Path::new(&self.output_dir).exists() {
            fs::create_dir_all(&self.output_dir)
                .map_err(|e| format!("Failed to create output dir: {}", e))?;
        }

        let mut total_bytes_downloaded: u64 = 0;
        let mut total_bytes_saved: u64 = 0;
        let mut chunks_processed: usize = 0;
        let mut chunks_skipped: usize = 0;

        for chunk_idx in 0..num_chunks {
            let chunk_id = format!("stream_chunk_{:03}", chunk_idx);

            // ── Cache check: skip if already distilled ──
            if self.cache.has_chunk(&chunk_id) {
                chunks_skipped += 1;
                println!("[Streamer] Chunk {} ya destilado. Omitiendo...", chunk_id);
                tokio::task::yield_now().await;
                continue;
            }

            let chunk_start = Instant::now();

            // Generate synthetic data: deterministic pattern based on chunk index
            let mut data = vec![0u8; CHUNK_SIZE];
            for (i, byte) in data.iter_mut().enumerate() {
                // Deterministic pattern: mixes chunk index and position
                let val = (i as u64).wrapping_mul(2654435761_u64)
                    .wrapping_add((chunk_idx as u64).wrapping_mul(2246822519_u64));
                *byte = (val >> 16) as u8;
            }

            total_bytes_downloaded += CHUNK_SIZE as u64;

            // Process through the same pipeline as real streaming
            let floats = Self::bytes_to_floats(&data);
            let tensor = Self::build_tensor(floats, chunk_idx);
            let compressed = self.apply_fft_compression(&tensor);

            let filename = format!(
                "{}/{}.coda",
                self.output_dir, chunk_id
            );
            let saved_bytes = self.save_coda_file(&compressed, &filename)?;

            total_bytes_saved += saved_bytes;
            chunks_processed += 1;

            // Register chunk in cache
            self.cache.register_chunk(&chunk_id, &filename);

            let chunk_time_ms = chunk_start.elapsed().as_secs_f64() * 1000.0;
            let saved_kb = saved_bytes as f64 / 1024.0;
            println!(
                "[Streamer] Chunk {} recibido ({} bytes) → Transmutado y guardado ({:.0} KB). Memoria liberada. ({:.1} ms)",
                chunk_id, CHUNK_SIZE, saved_kb, chunk_time_ms
            );

            // Explicitly drop to free RAM (memory discipline)
            drop(data);

            // Yield to the Tokio runtime between chunks
            tokio::task::yield_now().await;
        }

        let elapsed_ms = total_start.elapsed().as_secs_f64() * 1000.0;
        let compression_ratio = if total_bytes_downloaded > 0 {
            total_bytes_saved as f64 / total_bytes_downloaded as f64
        } else {
            0.0
        };

        let stats = DistillationStats {
            chunks_processed,
            chunks_skipped,
            total_bytes_downloaded,
            total_bytes_saved,
            compression_ratio,
            elapsed_ms,
            repo_id: format!("{} (simulado)", self.hf_repo_id),
            resume_offset,
            shards_processed: 1,
            total_shards: 1,
        };

        println!();
        println!("[Streamer] ═══════════════════════════════════════════════");
        println!("[Streamer] Simulación completada");
        println!("[Streamer] Chunks procesados:    {}", stats.chunks_processed);
        println!("[Streamer] Chunks omitidos:      {} (caché)", stats.chunks_skipped);
        println!("[Streamer] Bytes procesados:     {} ({:.1} MB)",
            stats.total_bytes_downloaded,
            stats.total_bytes_downloaded as f64 / (1024.0 * 1024.0));
        println!("[Streamer] Bytes guardados:      {} ({:.1} MB)",
            stats.total_bytes_saved,
            stats.total_bytes_saved as f64 / (1024.0 * 1024.0));
        println!("[Streamer] Ratio de compresión:  {:.3}", stats.compression_ratio);
        println!("[Streamer] Tiempo total:         {:.1} ms ({:.2} s)",
            stats.elapsed_ms, stats.elapsed_ms / 1000.0);
        println!("[Streamer] ═══════════════════════════════════════════════");

        Ok(stats)
    }
}

// ═══════════════════════════════════════════════════════════════
//  Unit Tests
// ═══════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_streaming_distiller_creation() {
        let distiller = StreamingDistiller::new("gpt2");
        assert_eq!(distiller.hf_repo_id(), "gpt2");
        assert_eq!(distiller.model_file(), "model.safetensors");
    }

    #[test]
    fn test_streaming_distiller_custom_model() {
        let distiller = StreamingDistiller::with_model_file("meta-llama/Meta-Llama-3-8B", "pytorch_model.bin");
        assert_eq!(distiller.hf_repo_id(), "meta-llama/Meta-Llama-3-8B");
        assert_eq!(distiller.model_file(), "pytorch_model.bin");
    }

    #[test]
    fn test_bytes_to_floats_basic() {
        // 4 bytes → 1 f32
        let bytes: Vec<u8> = vec![0x00, 0x00, 0x80, 0x3F]; // 1.0f32 in LE
        let floats = StreamingDistiller::bytes_to_floats(&bytes);
        assert_eq!(floats.len(), 1);
        assert!((floats[0] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_bytes_to_floats_multiple() {
        // 8 bytes → 2 f32s
        let bytes: Vec<u8> = vec![
            0x00, 0x00, 0x80, 0x3F, // 1.0f32
            0x00, 0x00, 0x00, 0xC0, // -2.0f32
        ];
        let floats = StreamingDistiller::bytes_to_floats(&bytes);
        assert_eq!(floats.len(), 2);
        assert!((floats[0] - 1.0).abs() < 1e-6);
        assert!((floats[1] - (-2.0)).abs() < 1e-6);
    }

    #[test]
    fn test_bytes_to_floats_remainder() {
        // 5 bytes → 1 complete f32 + 1 padded f32
        let bytes: Vec<u8> = vec![0x00, 0x00, 0x80, 0x3F, 0xFF];
        let floats = StreamingDistiller::bytes_to_floats(&bytes);
        assert_eq!(floats.len(), 2);
        assert!((floats[0] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_bytes_to_floats_empty() {
        let floats = StreamingDistiller::bytes_to_floats(&[]);
        assert!(floats.is_empty());
    }

    #[test]
    fn test_build_tensor_dimensions() {
        let floats = vec![0.5; 100];
        let tensor = StreamingDistiller::build_tensor(floats, 0);
        assert_eq!(tensor.width, 64);
        assert_eq!(tensor.height, 64);
        assert_eq!(tensor.depth, 3);
        assert_eq!(tensor.data.len(), 64 * 64 * 3);
    }

    #[test]
    fn test_build_tensor_empty_floats() {
        let tensor = StreamingDistiller::build_tensor(vec![], 0);
        assert_eq!(tensor.data.len(), 64 * 64 * 3);
        // All zeros for empty input
        assert!(tensor.data.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn test_build_tensor_label() {
        let floats = vec![1.0; 100];
        let tensor = StreamingDistiller::build_tensor(floats, 7);
        assert_eq!(tensor.label, "stream_chunk_007");
    }

    #[test]
    fn test_coda_file_roundtrip() {
        let distiller = StreamingDistiller::new("test");
        let data: Vec<f32> = (0..TENSOR_VOLUME).map(|i| (i as f32 * 0.01).sin()).collect();

        let path = "/tmp/test_coda_roundtrip.coda";
        let save_result = distiller.save_coda_file(&data, path);
        assert!(save_result.is_ok(), "save_coda_file failed: {:?}", save_result.err());

        let load_result = StreamingDistiller::load_coda_file(path);
        assert!(load_result.is_ok(), "load_coda_file failed: {:?}", load_result.err());

        let loaded = load_result.unwrap();
        assert_eq!(loaded.len(), data.len());

        for (i, (&a, &b)) in data.iter().zip(loaded.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-6,
                "Roundtrip mismatch at index {}: {} vs {}",
                i, a, b
            );
        }

        let _ = fs::remove_file(path);
    }

    #[test]
    fn test_coda_file_invalid_magic() {
        // Create a file with wrong magic
        let path = "/tmp/test_coda_invalid.coda";
        let mut file = fs::File::create(path).unwrap();
        file.write_all(b"XODA").unwrap();
        file.write_all(&1u32.to_le_bytes()).unwrap();
        file.write_all(&64u32.to_le_bytes()).unwrap();
        file.write_all(&64u32.to_le_bytes()).unwrap();
        file.write_all(&3u32.to_le_bytes()).unwrap();
        file.write_all(&0u32.to_le_bytes()).unwrap();

        let result = StreamingDistiller::load_coda_file(path);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("magic"));

        let _ = fs::remove_file(path);
    }

    #[test]
    fn test_coda_file_too_small() {
        let path = "/tmp/test_coda_small.coda";
        fs::write(path, b"CODA").unwrap();

        let result = StreamingDistiller::load_coda_file(path);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("too small"));

        let _ = fs::remove_file(path);
    }

    #[test]
    fn test_apply_fft_compression() {
        let distiller = StreamingDistiller::new("test");
        let tensor = VisualTensor3D::new(64, 64, 3);
        let compressed = distiller.apply_fft_compression(&tensor);

        // Zero tensor should produce zero (or near-zero) compressed output
        assert_eq!(compressed.len(), 64 * 64 * 3);
    }

    #[test]
    fn test_apply_fft_compression_nonzero() {
        let distiller = StreamingDistiller::new("test");
        let mut tensor = VisualTensor3D::new(8, 8, 3);
        for (i, v) in tensor.data.iter_mut().enumerate() {
            *v = (i as f32 * 0.3).sin();
        }
        let compressed = distiller.apply_fft_compression(&tensor);

        // Non-zero input should produce non-zero output
        let non_zero = compressed.iter().filter(|&&v| v.abs() > 1e-6).count();
        assert!(non_zero > 0, "FFT compression should produce non-zero output");
    }

    #[tokio::test]
    async fn test_simulated_stream() {
        // Use a test-specific directory to avoid interfering with other tests
        let test_dir = "/tmp/test_stream_sim_cache";
        let _ = fs::remove_dir_all(test_dir);
        fs::create_dir_all(test_dir).unwrap();

        let mut distiller = StreamingDistiller::with_output_dir("gpt2", test_dir);
        let result = distiller.stream_simulated(3).await;

        assert!(result.is_ok(), "Simulated stream failed: {:?}", result.err());
        let stats = result.unwrap();
        assert_eq!(stats.chunks_processed, 3);
        assert_eq!(stats.chunks_skipped, 0);
        assert!(stats.total_bytes_downloaded > 0);
        assert!(stats.total_bytes_saved > 0);

        // Verify .coda files were created
        for i in 0..3 {
            let path = format!("{}/stream_chunk_{:03}.coda", test_dir, i);
            assert!(Path::new(&path).exists(), "Missing .coda file: {}", path);

            // Verify roundtrip
            let loaded = StreamingDistiller::load_coda_file(&path);
            assert!(loaded.is_ok(), "Failed to load .coda file {}", path);
            assert_eq!(loaded.unwrap().len(), TENSOR_VOLUME);
        }
        let _ = fs::remove_dir_all(test_dir);
    }

    #[test]
    fn test_distillation_stats_fields() {
        let stats = DistillationStats {
            chunks_processed: 5,
            chunks_skipped: 2,
            total_bytes_downloaded: 2_621_440,  // 5 × 512 KB
            total_bytes_saved: 1_310_720,
            compression_ratio: 0.5,
            elapsed_ms: 1234.5,
            repo_id: "gpt2".to_string(),
            resume_offset: 1_048_576,
            shards_processed: 1,
            total_shards: 1,
        };
        assert_eq!(stats.chunks_processed, 5);
        assert_eq!(stats.chunks_skipped, 2);
        assert!((stats.compression_ratio - 0.5).abs() < 1e-6);
        assert_eq!(stats.resume_offset, 1_048_576);
        assert_eq!(stats.shards_processed, 1);
        assert_eq!(stats.total_shards, 1);
    }

    #[test]
    fn test_distillation_stats_multishard() {
        let stats = DistillationStats {
            chunks_processed: 1200,
            chunks_skipped: 100,
            total_bytes_downloaded: 628_648_600_576,  // ~586 GB (Kimi-K3)
            total_bytes_saved: 314_324_300_288,
            compression_ratio: 0.5,
            elapsed_ms: 3600000.0,  // 1 hour
            repo_id: "moonshotai/Kimi-K3".to_string(),
            resume_offset: 0,
            shards_processed: 30,
            total_shards: 30,
        };
        assert_eq!(stats.shards_processed, 30);
        assert_eq!(stats.total_shards, 30);
        assert_eq!(stats.chunks_processed, 1200);
    }

    #[test]
    fn test_chunk_size_is_512kb() {
        // Module 42: CHUNK_SIZE reduced to 512 KB for stable slow connections
        assert_eq!(CHUNK_SIZE, 524_288);
    }

    #[test]
    fn test_max_retries_constant() {
        assert_eq!(MAX_RETRIES, 5);
    }

    #[test]
    fn test_retry_delay_constant() {
        assert_eq!(RETRY_DELAY_SECS, 5);
    }

    #[test]
    fn test_simulate_flag_default() {
        let distiller = StreamingDistiller::new("gpt2");
        assert!(!distiller.simulate());
    }

    #[test]
    fn test_simulate_flag_set() {
        let mut distiller = StreamingDistiller::new("gpt2");
        distiller.set_simulate(true);
        assert!(distiller.simulate());
        distiller.set_simulate(false);
        assert!(!distiller.simulate());
    }

    #[test]
    fn test_parse_safetensors_standard_json() {
        let json = r#"{
            "modelId": "gpt2",
            "siblings": [
                {"rfilename": "config.json"},
                {"rfilename": "model.safetensors"},
                {"rfilename": "tokenizer.json"}
            ]
        }"#;
        let result = StreamingDistiller::parse_safetensors_from_json(json);
        assert!(result.is_ok());
        let files = result.unwrap();
        assert_eq!(files.len(), 1);
        assert_eq!(files[0], "model.safetensors");
    }

    #[test]
    fn test_parse_safetensors_multishard_json() {
        let json = r#"{
            "modelId": "meta-llama/Meta-Llama-3-70B",
            "siblings": [
                {"rfilename": "config.json"},
                {"rfilename": "model-00001-of-00030.safetensors"},
                {"rfilename": "model-00002-of-00030.safetensors"},
                {"rfilename": "model-00003-of-00030.safetensors"},
                {"rfilename": "tokenizer.json"}
            ]
        }"#;
        let result = StreamingDistiller::parse_safetensors_from_json(json);
        assert!(result.is_ok());
        let files = result.unwrap();
        assert_eq!(files.len(), 3);
        assert_eq!(files[0], "model-00001-of-00030.safetensors");
        assert_eq!(files[1], "model-00002-of-00030.safetensors");
        assert_eq!(files[2], "model-00003-of-00030.safetensors");
    }

    #[test]
    fn test_parse_safetensors_nested_model_info() {
        let json = r#"{
            "model_info": {
                "siblings": [
                    {"rfilename": "model-00001-of-00005.safetensors"},
                    {"rfilename": "model-00002-of-00005.safetensors"}
                ]
            }
        }"#;
        let result = StreamingDistiller::parse_safetensors_from_json(json);
        assert!(result.is_ok());
        let files = result.unwrap();
        assert_eq!(files.len(), 2);
    }

    #[test]
    fn test_parse_safetensors_deep_scan_fallback() {
        let json = r#"{
            "data": {
                "files": ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
            }
        }"#;
        let result = StreamingDistiller::parse_safetensors_from_json(json);
        assert!(result.is_ok());
        let files = result.unwrap();
        assert_eq!(files.len(), 2);
    }

    #[test]
    fn test_parse_safetensors_empty_json() {
        let json = r#"{"modelId": "gpt2"}"#;
        let result = StreamingDistiller::parse_safetensors_from_json(json);
        assert!(result.is_ok());
        let files = result.unwrap();
        assert!(files.is_empty());
    }

    #[test]
    fn test_parse_safetensors_invalid_json() {
        let json = "not valid json";
        let result = StreamingDistiller::parse_safetensors_from_json(json);
        assert!(result.is_err());
    }

    #[test]
    fn test_hf_api_endpoint_constant() {
        assert_eq!(HF_API_ENDPOINT, "https://huggingface.co/api/models");
    }

    #[test]
    fn test_bytes_to_floats_clamping() {
        // Test that extreme f32 values are clamped
        let nan_bytes = f32::NAN.to_le_bytes();
        let inf_bytes = f32::INFINITY.to_le_bytes();
        let large_bytes = 1e10f32.to_le_bytes();

        let nan_floats = StreamingDistiller::bytes_to_floats(&nan_bytes);
        let inf_floats = StreamingDistiller::bytes_to_floats(&inf_bytes);
        let large_floats = StreamingDistiller::bytes_to_floats(&large_bytes);

        // All should produce finite values after clamping
        assert!(nan_floats.iter().all(|v| v.is_finite()));
        assert!(inf_floats.iter().all(|v| v.is_finite()));
        assert!(large_floats.iter().all(|v| v.is_finite() && v.abs() <= 1e6));
    }
}

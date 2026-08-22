//! Module 39: DaemonLogger — Background Daemon & File Logger
//!
//! Provides a rotating file logger that decouples long-running processes
//! (like model distillation) from the terminal. When `--background` is
//! active, all output is redirected to a timestamped log file with
//! automatic rotation when the file exceeds a configurable size limit.
//!
//! # Architecture
//!
//! ```text
//! ┌─────────────────────────────────────────────────────┐
//! │  distillation.log (active log, ≤ 50 MB)            │
//! │  [2026-12-08 14:30:00] Descargando chunk 42/120    │
//! │  [2026-12-08 14:30:01] FFT transmutación completa  │
//! │  ...                                               │
//! └───────────────┬─────────────────────────────────────┘
//!                 │ rotate_if_needed(50 MB)
//!                 ▼
//! ┌─────────────────────────────────────────────────────┐
//! │  distillation_1.log (rotated archive)              │
//! │  distillation_2.log (older archive)                │
//! │  distillation.log   (fresh, empty, ready)          │
//! └─────────────────────────────────────────────────────┘
//! ```
//!
//! # Usage
//!
//! ```rust,ignore
//! let mut logger = DaemonLogger::new("distillation.log").expect("log open");
//! logger.log("Iniciando destilación en segundo plano...");
//! logger.rotate_if_needed(50); // rotate if > 50 MB
//! ```
//!
//! # Safety
//!
//! - All file I/O uses `std::fs` with `Result`-based error handling.
//! - No `panic!` on disk-full — errors are silently reported via `eprintln!`
//!   so the daemon is never killed by a transient I/O failure.
//! - Flush is called after every `log()` call to ensure durability even
//!   if the process is killed (e.g. power loss during a 66-hour distillation).

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

// ═══════════════════════════════════════════════════════════════
//  DaemonLogger — Rotating File Logger
// ═══════════════════════════════════════════════════════════════

/// A file-based logger that writes timestamped entries and supports
/// automatic log rotation when the file exceeds a size threshold.
///
/// The logger opens the file in append mode, so multiple daemon
/// instances (or restarts) append to the same log without data loss.
pub struct DaemonLogger {
    /// The underlying file handle.
    file: File,
    /// Path to the active log file.
    path: PathBuf,
    /// Counter for rotated archive files (used in naming).
    rotation_counter: u32,
}

impl DaemonLogger {
    /// Create a new `DaemonLogger` that appends to the given file path.
    ///
    /// If the file does not exist, it is created. If it exists, new
    /// entries are appended (no data loss on restart).
    ///
    /// # Errors
    ///
    /// Returns `Err` if the file cannot be opened or created (e.g.
    /// directory does not exist, or permission denied).
    pub fn new(log_file_path: &str) -> Result<Self, String> {
        let path = PathBuf::from(log_file_path);

        // Ensure parent directory exists
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() && !parent.exists() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("No se pudo crear directorio de log '{}': {}", parent.display(), e))?;
            }
        }

        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .map_err(|e| format!("No se pudo abrir archivo de log '{}': {}", log_file_path, e))?;

        // Determine rotation counter by counting existing rotated files
        let rotation_counter = Self::count_rotated_files(&path);

        Ok(Self {
            file,
            path,
            rotation_counter,
        })
    }

    /// Write a timestamped log entry and flush immediately.
    ///
    /// Format: `[YYYY-MM-DD HH:MM:SS] message`
    ///
    /// If writing or flushing fails (e.g. disk full), the error is
    /// printed to stderr but **does not panic** — the daemon keeps running.
    pub fn log(&mut self, message: &str) {
        let timestamp = chrono::Local::now().format("%Y-%m-%d %H:%M:%S");
        let line = format!("[{}] {}\n", timestamp, message);

        if let Err(e) = self.file.write_all(line.as_bytes()) {
            eprintln!("[DaemonLogger] Error escribiendo en log: {}", e);
        }
        if let Err(e) = self.file.flush() {
            eprintln!("[DaemonLogger] Error haciendo flush del log: {}", e);
        }
    }

    /// Write a log entry with a custom tag/prefix.
    ///
    /// Format: `[YYYY-MM-DD HH:MM:SS] [TAG] message`
    pub fn log_tagged(&mut self, tag: &str, message: &str) {
        self.log(&format!("[{}] {}", tag, message));
    }

    /// Check the current log file size and rotate if it exceeds `max_size_mb`.
    ///
    /// Rotation renames the current file to `basename_N.ext` (where N
    /// increments), then creates a fresh log file at the original path.
    /// Up to 10 rotated archives are kept; older ones are overwritten
    /// to prevent unbounded disk usage.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// logger.rotate_if_needed(50); // rotate if > 50 MB
    /// ```
    pub fn rotate_if_needed(&mut self, max_size_mb: u64) {
        let max_size_bytes = max_size_mb * 1024 * 1024;

        // Get current file size
        let size = match std::fs::metadata(&self.path) {
            Ok(meta) => meta.len(),
            Err(_) => return, // Can't check size — skip rotation
        };

        if size <= max_size_bytes {
            return; // No rotation needed
        }

        // Compute rotated file name: distillation_1.log, distillation_2.log, etc.
        // Keep at most 10 rotated files (cycle: _1 through _10, then overwrite _1)
        let stem = self.path.file_stem().and_then(|s| s.to_str()).unwrap_or("log");
        let ext = self.path.extension().and_then(|s| s.to_str()).unwrap_or("log");
        let parent = self.path.parent().unwrap_or(Path::new("."));

        self.rotation_counter += 1;
        if self.rotation_counter > 10 {
            self.rotation_counter = 1; // Cycle back to _1
        }

        let rotated_name = format!("{}_{}.{}", stem, self.rotation_counter, ext);
        let rotated_path = parent.join(&rotated_name);

        // Close the current file handle before renaming
        drop(std::mem::replace(&mut self.file, {
            // Create a temporary dummy file — will be replaced below
            OpenOptions::new().write(true).open("/dev/null").unwrap_or_else(|_| {
                // Fallback for Windows or environments without /dev/null
                File::create(std::env::temp_dir().join("coda_dummy_log")).unwrap()
            })
        }));

        // Rename current log to rotated path
        if let Err(e) = std::fs::rename(&self.path, &rotated_path) {
            eprintln!("[DaemonLogger] Error rotando log a '{}': {}", rotated_path.display(), e);
            // Try to reopen the original file anyway
            if let Ok(file) = OpenOptions::new().create(true).append(true).open(&self.path) {
                self.file = file;
            }
            return;
        }

        // Open a fresh log file at the original path
        match OpenOptions::new().create(true).append(true).open(&self.path) {
            Ok(file) => {
                self.file = file;
                eprintln!("[DaemonLogger] Log rotado a '{}' (size was {} MB > {} MB limit)",
                    rotated_path.display(),
                    size / (1024 * 1024),
                    max_size_mb);
            }
            Err(e) => {
                eprintln!("[DaemonLogger] Error abriendo nuevo log tras rotación: {}", e);
            }
        }
    }

    /// Get the current log file size in bytes.
    pub fn file_size(&self) -> u64 {
        std::fs::metadata(&self.path).map(|m| m.len()).unwrap_or(0)
    }

    /// Get the log file path as a string.
    pub fn path_str(&self) -> String {
        self.path.display().to_string()
    }

    /// Count the number of existing rotated files for a given base path.
    fn count_rotated_files(base_path: &Path) -> u32 {
        let stem = base_path.file_stem().and_then(|s| s.to_str()).unwrap_or("log");
        let ext = base_path.extension().and_then(|s| s.to_str()).unwrap_or("log");
        let parent = base_path.parent().unwrap_or(Path::new("."));

        let mut count = 0u32;
        for i in 1..=10u32 {
            let rotated_name = format!("{}_{}.{}", stem, i, ext);
            if parent.join(&rotated_name).exists() {
                count = i; // Track the highest index found
            }
        }
        count
    }

    /// Read the last N lines from the log file.
    ///
    /// Used by the `--status` command to show recent progress without
    /// interrupting the daemon. Returns an empty vector if the file
    /// cannot be read.
    pub fn tail(n: usize, path: &str) -> Vec<String> {
        let content = match std::fs::read_to_string(path) {
            Ok(c) => c,
            Err(_) => return Vec::new(),
        };

        let lines: Vec<&str> = content.lines().collect();
        let start = if lines.len() > n { lines.len() - n } else { 0 };
        lines[start..].iter().map(|s| s.to_string()).collect()
    }

    /// Write a separator/header line to the log for visual clarity.
    pub fn log_separator(&mut self) {
        self.log("──────────────────────────────────────────────────");
    }

    /// Log the current system status (memory, CPU) via sysinfo.
    pub fn log_system_vitals(&mut self) {
        use sysinfo::System;
        let mut sys = System::new();
        sys.refresh_all();

        let cpu = sys.global_cpu_info().cpu_usage();
        let used_mem = sys.used_memory() / (1024 * 1024);
        let total_mem = sys.total_memory() / (1024 * 1024);

        self.log(&format!(
            "Vitales del sistema — CPU: {:.1}% | RAM: {}/{} MB",
            cpu, used_mem, total_mem
        ));
    }
}

// ═══════════════════════════════════════════════════════════════
//  StderrRedirector — Redirect stdout/stderr to DaemonLogger
// ═══════════════════════════════════════════════════════════════

/// A simple redirector that captures `println!`-style output and
/// sends it to a `DaemonLogger` instead of stdout.
///
/// Since Rust does not support intercepting `println!` at runtime
/// without pipe duplication, this struct provides a `capture()`
/// method that you call instead of `println!` when in background mode.
pub struct StderrRedirector {
    logger: DaemonLogger,
}

impl StderrRedirector {
    /// Create a redirector wrapping a `DaemonLogger`.
    pub fn new(logger: DaemonLogger) -> Self {
        Self { logger }
    }

    /// Log a message (equivalent to `println!` in foreground mode).
    pub fn capture(&mut self, message: &str) {
        self.logger.log(message);
    }

    /// Log a tagged message.
    pub fn capture_tagged(&mut self, tag: &str, message: &str) {
        self.logger.log_tagged(tag, message);
    }

    /// Access the underlying logger for advanced operations (rotation, etc.).
    pub fn logger(&mut self) -> &mut DaemonLogger {
        &mut self.logger
    }
}

// ═══════════════════════════════════════════════════════════════
//  Default Log Path
// ═══════════════════════════════════════════════════════════════

/// Default log file name for distillation processes.
pub const DEFAULT_LOG_FILE: &str = "distillation.log";

/// Default maximum log file size in MB before rotation.
pub const DEFAULT_MAX_LOG_SIZE_MB: u64 = 50;

/// Number of tail lines shown by `--status`.
pub const STATUS_TAIL_LINES: usize = 20;

// ═══════════════════════════════════════════════════════════════
//  Tests
// ═══════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn test_daemon_logger_new() {
        let path = "/tmp/test_coda_daemon_log_new.log";
        let _ = fs::remove_file(path);
        let logger = DaemonLogger::new(path);
        assert!(logger.is_ok());
        let _ = fs::remove_file(path);
    }

    #[test]
    fn test_daemon_logger_log_writes() {
        let path = "/tmp/test_coda_daemon_log_write.log";
        let _ = fs::remove_file(path);

        let mut logger = DaemonLogger::new(path).unwrap();
        logger.log("Primer mensaje de prueba");
        logger.log("Segundo mensaje de prueba");

        let content = fs::read_to_string(path).unwrap();
        assert!(content.contains("Primer mensaje de prueba"));
        assert!(content.contains("Segundo mensaje de prueba"));
        assert!(content.contains("[")); // Timestamp bracket

        let _ = fs::remove_file(path);
    }

    #[test]
    fn test_daemon_logger_log_tagged() {
        let path = "/tmp/test_coda_daemon_log_tagged.log";
        let _ = fs::remove_file(path);

        let mut logger = DaemonLogger::new(path).unwrap();
        logger.log_tagged("FFT", "Transformación completada");

        let content = fs::read_to_string(path).unwrap();
        assert!(content.contains("[FFT]"));
        assert!(content.contains("Transformación completada"));

        let _ = fs::remove_file(path);
    }

    #[test]
    fn test_daemon_logger_append_mode() {
        let path = "/tmp/test_coda_daemon_log_append.log";
        let _ = fs::remove_file(path);

        // First session
        let mut logger = DaemonLogger::new(path).unwrap();
        logger.log("Sesión 1");

        // Second session (append)
        let mut logger2 = DaemonLogger::new(path).unwrap();
        logger2.log("Sesión 2");

        let content = fs::read_to_string(path).unwrap();
        assert!(content.contains("Sesión 1"));
        assert!(content.contains("Sesión 2"));

        let _ = fs::remove_file(path);
    }

    #[test]
    fn test_daemon_logger_file_size() {
        let path = "/tmp/test_coda_daemon_log_size.log";
        let _ = fs::remove_file(path);

        let mut logger = DaemonLogger::new(path).unwrap();
        logger.log("Mensaje de tamaño");

        let size = logger.file_size();
        assert!(size > 0);

        let _ = fs::remove_file(path);
    }

    #[test]
    fn test_daemon_logger_tail() {
        let path = "/tmp/test_coda_daemon_log_tail.log";
        let _ = fs::remove_file(path);

        let mut logger = DaemonLogger::new(path).unwrap();
        for i in 0..30 {
            logger.log(&format!("Línea {}", i));
        }

        let tail = DaemonLogger::tail(5, path);
        assert_eq!(tail.len(), 5);
        assert!(tail[4].contains("Línea 29"));

        let _ = fs::remove_file(path);
    }

    #[test]
    fn test_daemon_logger_tail_nonexistent() {
        let tail = DaemonLogger::tail(10, "/tmp/nonexistent_coda_log_9999.log");
        assert!(tail.is_empty());
    }

    #[test]
    fn test_daemon_logger_rotate_not_needed() {
        let path = "/tmp/test_coda_daemon_log_rotate_no.log";
        let _ = fs::remove_file(path);

        let mut logger = DaemonLogger::new(path).unwrap();
        logger.log("Pequeño mensaje");
        // 50 MB threshold — won't rotate for a tiny file
        logger.rotate_if_needed(50);
        // File should still exist at the original path
        assert!(Path::new(path).exists());

        let _ = fs::remove_file(path);
    }

    #[test]
    fn test_stderr_redirector() {
        let path = "/tmp/test_coda_daemon_redirector.log";
        let _ = fs::remove_file(path);

        let logger = DaemonLogger::new(path).unwrap();
        let mut redirector = StderrRedirector::new(logger);
        redirector.capture("Mensaje capturado");
        redirector.capture_tagged("DIST", "Destilando chunk 5");

        let content = fs::read_to_string(path).unwrap();
        assert!(content.contains("Mensaje capturado"));
        assert!(content.contains("[DIST]"));

        let _ = fs::remove_file(path);
    }

    #[test]
    fn test_daemon_logger_separator() {
        let path = "/tmp/test_coda_daemon_log_sep.log";
        let _ = fs::remove_file(path);

        let mut logger = DaemonLogger::new(path).unwrap();
        logger.log_separator();

        let content = fs::read_to_string(path).unwrap();
        assert!(content.contains("────"));

        let _ = fs::remove_file(path);
    }

    #[test]
    fn test_constants() {
        assert_eq!(DEFAULT_LOG_FILE, "distillation.log");
        assert_eq!(DEFAULT_MAX_LOG_SIZE_MB, 50);
        assert_eq!(STATUS_TAIL_LINES, 20);
    }
}

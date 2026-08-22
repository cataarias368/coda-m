//! Module 35: SpectralCache — Spectral Knowledge Cache & Resume
//!
//! Maintains a local index (manifest) of all distilled `.coda` chunks,
//! enabling pause-and-resume distillation of massive models. Before
//! downloading a chunk from the internet, the distiller consults this
//! cache. If the chunk already exists, the download is skipped.
//!
//! # Architecture
//!
//! ```text
//! knowledge_base/
//! ├── cache_index.json      <- Manifest (chunk_id -> metadata)
//! ├── stream_chunk_000.coda
//! ├── stream_chunk_001.coda
//! └── ...
//! ```
//!
//! # Resume Protocol
//!
//! When resuming an interrupted distillation:
//! 1. Load `cache_index.json` from disk.
//! 2. Count existing chunks to compute byte offset.
//! 3. Issue HTTP GET with `Range: bytes=offset-` header.
//! 4. Skip chunks that already exist in cache.
//!
//! # LRU Eviction Policy
//!
//! If the total size of `knowledge_base/` exceeds the configured limit
//! (default: 5 GB), the oldest `.coda` files are deleted to free space,
//! and their entries are removed from the index.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

// =================================================================
//  Constants
// =================================================================

/// Default path for the cache index JSON file.
const CACHE_INDEX_FILE: &str = "knowledge_base/cache_index.json";

/// Default knowledge base directory.
const KNOWLEDGE_BASE_DIR: &str = "knowledge_base";

/// Streaming chunk size: 1 MB = 1,048,576 bytes (must match streaming_distiller).
const CHUNK_SIZE: u64 = 1_048_576;

/// Default LRU capacity limit: 5 GB.
const DEFAULT_CAPACITY_BYTES: u64 = 5 * 1_073_741_824;

// =================================================================
//  Chunk Metadata
// =================================================================

/// Metadata for a single distilled `.coda` chunk.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkMetadata {
    /// Unique chunk identifier (e.g., "stream_chunk_000").
    pub chunk_id: String,
    /// Path to the `.coda` file on disk.
    pub file_path: String,
    /// Size of the `.coda` file in bytes.
    pub size_bytes: u64,
    /// Timestamp when the chunk was registered (UNIX epoch seconds).
    pub timestamp: u64,
}

// =================================================================
//  CacheIndex — Serde-friendly JSON structure
// =================================================================

/// The on-disk JSON format for the cache index.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct CacheIndex {
    /// Map of chunk_id to ChunkMetadata.
    chunks: BTreeMap<String, ChunkMetadata>,
    /// Total bytes stored in the knowledge base.
    total_size_bytes: u64,
}

// =================================================================
//  SpectralCache — In-Memory Index + Disk Sync
// =================================================================

/// Spectral Knowledge Cache — maintains an in-memory index of
/// all distilled `.coda` chunks, synced with a JSON manifest on disk.
///
/// # Features
///
/// - **Resume support**: Skip already-distilled chunks and use HTTP Range
///   headers to resume from the correct byte offset.
/// - **LRU eviction**: Automatically delete oldest `.coda` files
///   when the knowledge base exceeds a configured capacity limit.
/// - **Fail-safe**: All I/O errors are handled gracefully; a corrupt
///   index is rebuilt from the actual `.coda` files on disk.
///
/// # Example
///
/// ```rust
/// use coda_matrix_core::knowledge_cache::SpectralCache;
///
/// let mut cache = SpectralCache::new();
/// if !cache.has_chunk("stream_chunk_000") {
///     // Download, transmute, save...
///     cache.register_chunk("stream_chunk_000", "knowledge_base/stream_chunk_000.coda");
/// }
/// ```
pub struct SpectralCache {
    /// In-memory set of chunk IDs for fast O(1) lookup.
    chunk_ids: HashSet<String>,
    /// Full metadata index (chunk_id to metadata).
    index: BTreeMap<String, ChunkMetadata>,
    /// Path to the cache index JSON file.
    index_file: PathBuf,
    /// Knowledge base directory for .coda files.
    kb_dir: PathBuf,
    /// LRU capacity limit in bytes.
    capacity: u64,
    /// Current total size of cached chunks.
    total_size_bytes: u64,
}

impl SpectralCache {
    /// Create a new SpectralCache, loading the index from disk if it exists.
    ///
    /// If the index file does not exist, a fresh empty cache is created.
    /// If the index file is corrupt, it is rebuilt by scanning the knowledge
    /// base directory for existing `.coda` files.
    pub fn new() -> Self {
        Self::with_paths(CACHE_INDEX_FILE, KNOWLEDGE_BASE_DIR, DEFAULT_CAPACITY_BYTES)
    }

    /// Create a SpectralCache with custom paths and capacity.
    pub fn with_paths(index_file: &str, kb_dir: &str, capacity: u64) -> Self {
        let index_path = PathBuf::from(index_file);
        let kb_path = PathBuf::from(kb_dir);

        let mut cache = Self {
            chunk_ids: HashSet::new(),
            index: BTreeMap::new(),
            index_file: index_path,
            kb_dir: kb_path,
            capacity,
            total_size_bytes: 0,
        };

        // Try to load existing index from disk
        if cache.index_file.exists() {
            if let Ok(loaded) = cache.load_from_disk() {
                cache.chunk_ids = loaded.chunks.keys().cloned().collect();
                cache.index = loaded.chunks;
                cache.total_size_bytes = loaded.total_size_bytes;
                println!("[Cache] Índice cargado: {} trozos, {:.1} MB total",
                    cache.chunk_ids.len(),
                    cache.total_size_bytes as f64 / (1024.0 * 1024.0));
            } else {
                println!("[Cache] Índice corrupto — reconstruyendo desde archivos .coda");
                cache.rebuild_from_disk();
            }
        } else {
            // No index file yet — check if there are .coda files from a previous run
            if cache.kb_dir.exists() {
                let coda_count = cache.count_coda_files();
                if coda_count > 0 {
                    println!("[Cache] Se encontraron {} archivos .coda sin índice — reconstruyendo", coda_count);
                    cache.rebuild_from_disk();
                } else {
                    println!("[Cache] Índice nuevo — caché vacío");
                }
            } else {
                println!("[Cache] Índice nuevo — caché vacío");
            }
        }

        cache
    }

    /// Check if a chunk has already been distilled.
    ///
    /// Returns `true` if the chunk exists in the index **and** its
    /// `.coda` file is present on disk.
    pub fn has_chunk(&self, chunk_id: &str) -> bool {
        if !self.chunk_ids.contains(chunk_id) {
            return false;
        }
        // Verify the file actually exists on disk (guard against manual deletion)
        if let Some(meta) = self.index.get(chunk_id) {
            Path::new(&meta.file_path).exists()
        } else {
            false
        }
    }

    /// Register a newly distilled chunk in the cache index.
    ///
    /// Adds the chunk to the in-memory index and persists the full
    /// index to disk as JSON.
    pub fn register_chunk(&mut self, chunk_id: &str, file_path: &str) {
        let size_bytes = fs::metadata(file_path)
            .map(|m| m.len())
            .unwrap_or(0);

        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_else(|_| std::time::Duration::from_secs(0))
            .as_secs();

        let metadata = ChunkMetadata {
            chunk_id: chunk_id.to_string(),
            file_path: file_path.to_string(),
            size_bytes,
            timestamp,
        };

        // If overwriting an existing entry, subtract old size
        if let Some(old) = self.index.get(chunk_id) {
            self.total_size_bytes = self.total_size_bytes.saturating_sub(old.size_bytes);
        }

        self.chunk_ids.insert(chunk_id.to_string());
        self.index.insert(chunk_id.to_string(), metadata);
        self.total_size_bytes += size_bytes;

        // Persist to disk
        if let Err(e) = self.save_to_disk() {
            println!("[Cache] Error guardando índice: {}", e);
        }

        // Check LRU eviction
        self.enforce_lru();
    }

    /// Calculate the byte offset for resuming an interrupted download.
    ///
    /// Returns the number of bytes already processed (chunk_count * CHUNK_SIZE),
    /// which can be used as the HTTP `Range: bytes=offset-` header value.
    pub fn get_resume_offset(&self) -> u64 {
        let chunk_count = self.chunk_ids.len() as u64;
        chunk_count * CHUNK_SIZE
    }

    /// Get the number of cached chunks.
    pub fn chunk_count(&self) -> usize {
        self.chunk_ids.len()
    }

    /// Get the total size of cached chunks in bytes.
    pub fn total_size(&self) -> u64 {
        self.total_size_bytes
    }

    /// Get the configured capacity limit in bytes.
    pub fn capacity(&self) -> u64 {
        self.capacity
    }

    /// Get a reference to the chunk metadata, if it exists.
    pub fn get_metadata(&self, chunk_id: &str) -> Option<&ChunkMetadata> {
        self.index.get(chunk_id)
    }

    /// Get all chunk IDs in the cache, sorted.
    pub fn all_chunk_ids(&self) -> Vec<&str> {
        let mut ids: Vec<&str> = self.chunk_ids.iter().map(|s| s.as_str()).collect();
        ids.sort();
        ids
    }

    /// Remove a specific chunk from the cache and delete its file.
    pub fn remove_chunk(&mut self, chunk_id: &str) -> bool {
        if let Some(meta) = self.index.remove(chunk_id) {
            self.chunk_ids.remove(chunk_id);
            self.total_size_bytes = self.total_size_bytes.saturating_sub(meta.size_bytes);

            // Delete the file from disk
            if Path::new(&meta.file_path).exists() {
                if let Err(e) = fs::remove_file(&meta.file_path) {
                    println!("[Cache] Error eliminando {}: {}", meta.file_path, e);
                }
            }
            let _ = self.save_to_disk();
            true
        } else {
            false
        }
    }

    // -----------------------------------------------------------------
    //  Private: Disk I/O
    // -----------------------------------------------------------------

    /// Load the cache index from the JSON file on disk.
    fn load_from_disk(&self) -> Result<CacheIndex, String> {
        let content = fs::read_to_string(&self.index_file)
            .map_err(|e| format!("Error leyendo índice: {}", e))?;

        let parsed: CacheIndex = serde_json::from_str(&content)
            .map_err(|e| format!("Error parseando JSON: {}", e))?;

        Ok(parsed)
    }

    /// Save the cache index to the JSON file on disk.
    fn save_to_disk(&self) -> Result<(), String> {
        // Ensure parent directory exists
        if let Some(parent) = self.index_file.parent() {
            if !parent.exists() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("Error creando directorio: {}", e))?;
            }
        }

        let cache_index = CacheIndex {
            chunks: self.index.clone(),
            total_size_bytes: self.total_size_bytes,
        };

        let json = serde_json::to_string_pretty(&cache_index)
            .map_err(|e| format!("Error serializando índice: {}", e))?;

        fs::write(&self.index_file, json)
            .map_err(|e| format!("Error escribiendo índice: {}", e))?;

        Ok(())
    }

    /// Rebuild the cache index by scanning the knowledge base directory
    /// for existing `.coda` files.
    fn rebuild_from_disk(&mut self) {
        self.chunk_ids.clear();
        self.index.clear();
        self.total_size_bytes = 0;

        if !self.kb_dir.exists() {
            return;
        }

        let entries = match fs::read_dir(&self.kb_dir) {
            Ok(e) => e,
            Err(_) => return,
        };

        for entry in entries.flatten() {
            let path = entry.path();
            if let Some(name) = path.file_name() {
                let name_str = name.to_string_lossy();
                if name_str.ends_with(".coda") {
                    // Extract chunk_id from filename (e.g., "stream_chunk_000.coda" -> "stream_chunk_000")
                    let chunk_id = name_str.trim_end_matches(".coda").to_string();

                    let size_bytes = fs::metadata(&path)
                        .map(|m| m.len())
                        .unwrap_or(0);

                    let timestamp = entry.metadata()
                        .ok()
                        .and_then(|m| m.modified().ok())
                        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                        .map(|d| d.as_secs())
                        .unwrap_or(0);

                    let file_path = path.to_string_lossy().to_string();

                    let metadata = ChunkMetadata {
                        chunk_id: chunk_id.clone(),
                        file_path,
                        size_bytes,
                        timestamp,
                    };

                    self.chunk_ids.insert(chunk_id.clone());
                    self.index.insert(chunk_id, metadata);
                    self.total_size_bytes += size_bytes;
                }
            }
        }

        println!("[Cache] Índice reconstruido: {} trozos, {:.1} MB total",
            self.chunk_ids.len(),
            self.total_size_bytes as f64 / (1024.0 * 1024.0));

        // Persist the rebuilt index
        let _ = self.save_to_disk();
    }

    /// Count `.coda` files in the knowledge base directory.
    fn count_coda_files(&self) -> usize {
        if !self.kb_dir.exists() {
            return 0;
        }

        fs::read_dir(&self.kb_dir)
            .ok()
            .map(|entries| {
                entries
                    .flatten()
                    .filter(|e| {
                        e.path()
                            .file_name()
                            .map(|n| n.to_string_lossy().ends_with(".coda"))
                            .unwrap_or(false)
                    })
                    .count()
            })
            .unwrap_or(0)
    }

    // -----------------------------------------------------------------
    //  Private: LRU Eviction
    // -----------------------------------------------------------------

    /// Enforce the LRU capacity limit by deleting the oldest `.coda` files
    /// if the total size exceeds the configured capacity.
    fn enforce_lru(&mut self) {
        if self.total_size_bytes <= self.capacity {
            return;
        }

        println!("[Cache] Límite de capacidad excedido: {:.1} MB / {:.1} MB — aplicando LRU",
            self.total_size_bytes as f64 / (1024.0 * 1024.0),
            self.capacity as f64 / (1024.0 * 1024.0));

        // Sort entries by timestamp (oldest first)
        let mut sorted: Vec<_> = self.index.iter().collect();
        sorted.sort_by_key(|(_, meta)| meta.timestamp);

        // Delete oldest files until we're under the capacity limit
        let mut to_delete = Vec::new();
        let mut running_size = self.total_size_bytes;

        for (chunk_id, meta) in &sorted {
            if running_size <= self.capacity {
                break;
            }
            to_delete.push((*chunk_id).clone());
            running_size = running_size.saturating_sub(meta.size_bytes);
        }

        for chunk_id in &to_delete {
            if let Some(meta) = self.index.remove(chunk_id) {
                self.chunk_ids.remove(chunk_id);
                self.total_size_bytes = self.total_size_bytes.saturating_sub(meta.size_bytes);

                if Path::new(&meta.file_path).exists() {
                    match fs::remove_file(&meta.file_path) {
                        Ok(_) => println!("[Cache] LRU eliminado: {} ({:.0} KB)",
                            chunk_id, meta.size_bytes as f64 / 1024.0),
                        Err(e) => println!("[Cache] Error eliminando {}: {}", meta.file_path, e),
                    }
                }
            }
        }

        if !to_delete.is_empty() {
            println!("[Cache] LRU completado: {} trozos eliminados, {:.1} MB liberados",
                to_delete.len(),
                (self.total_size_bytes - running_size) as f64 / (1024.0 * 1024.0));
            let _ = self.save_to_disk();
        }
    }
}

// =================================================================
//  Unit Tests
// =================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static TEST_COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn unique_test_dir() -> String {
        let id = TEST_COUNTER.fetch_add(1, Ordering::SeqCst);
        format!("/tmp/test_spectral_cache_{}", id)
    }

    fn setup() -> String {
        let dir = unique_test_dir();
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn teardown(dir: &str) {
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn test_new_cache_is_empty() {
        let dir = setup();
        let cache = SpectralCache::with_paths(
            &format!("{}/cache_index.json", dir),
            &dir,
            DEFAULT_CAPACITY_BYTES,
        );
        assert_eq!(cache.chunk_count(), 0);
        assert_eq!(cache.total_size(), 0);
        teardown(&dir);
    }

    #[test]
    fn test_register_and_check_chunk() {
        let dir = setup();

        // Create cache first (empty dir, no .coda files yet)
        let mut cache = SpectralCache::with_paths(
            &format!("{}/cache_index.json", dir),
            &dir,
            DEFAULT_CAPACITY_BYTES,
        );

        // Chunk should not exist yet
        assert!(!cache.has_chunk("stream_chunk_000"));

        // Now create the .coda file and register it
        let coda_path = format!("{}/stream_chunk_000.coda", dir);
        fs::write(&coda_path, b"CODA dummy data").unwrap();
        cache.register_chunk("stream_chunk_000", &coda_path);
        assert!(cache.has_chunk("stream_chunk_000"));
        assert_eq!(cache.chunk_count(), 1);

        teardown(&dir);
    }

    #[test]
    fn test_register_multiple_chunks() {
        let dir = setup();

        let mut cache = SpectralCache::with_paths(
            &format!("{}/cache_index.json", dir),
            &dir,
            DEFAULT_CAPACITY_BYTES,
        );

        for i in 0..5 {
            let coda_path = format!("{}/stream_chunk_{:03}.coda", dir, i);
            fs::write(&coda_path, format!("CODA chunk {}", i).as_bytes()).unwrap();
            cache.register_chunk(&format!("stream_chunk_{:03}", i), &coda_path);
        }

        assert_eq!(cache.chunk_count(), 5);
        assert!(cache.has_chunk("stream_chunk_000"));
        assert!(cache.has_chunk("stream_chunk_004"));
        assert!(!cache.has_chunk("stream_chunk_005"));

        teardown(&dir);
    }

    #[test]
    fn test_resume_offset() {
        let dir = setup();

        let mut cache = SpectralCache::with_paths(
            &format!("{}/cache_index.json", dir),
            &dir,
            DEFAULT_CAPACITY_BYTES,
        );

        assert_eq!(cache.get_resume_offset(), 0);

        // Register 3 chunks
        for i in 0..3 {
            let coda_path = format!("{}/stream_chunk_{:03}.coda", dir, i);
            fs::write(&coda_path, b"CODA").unwrap();
            cache.register_chunk(&format!("stream_chunk_{:03}", i), &coda_path);
        }

        // 3 chunks * 1MB = 3,145,728 bytes
        assert_eq!(cache.get_resume_offset(), 3 * CHUNK_SIZE);

        teardown(&dir);
    }

    #[test]
    fn test_persistence_across_reloads() {
        let dir = setup();
        let index_path = format!("{}/cache_index.json", dir);

        // Create cache and register chunks
        {
            let mut cache = SpectralCache::with_paths(
                &index_path,
                &dir,
                DEFAULT_CAPACITY_BYTES,
            );

            for i in 0..3 {
                let coda_path = format!("{}/stream_chunk_{:03}.coda", dir, i);
                fs::write(&coda_path, format!("CODA chunk {}", i).as_bytes()).unwrap();
                cache.register_chunk(&format!("stream_chunk_{:03}", i), &coda_path);
            }
        }

        // Reload cache from disk
        let cache = SpectralCache::with_paths(
            &index_path,
            &dir,
            DEFAULT_CAPACITY_BYTES,
        );

        assert_eq!(cache.chunk_count(), 3);
        assert!(cache.has_chunk("stream_chunk_000"));
        assert!(cache.has_chunk("stream_chunk_002"));

        teardown(&dir);
    }

    #[test]
    fn test_has_chunk_verifies_file_exists() {
        let dir = setup();

        let coda_path = format!("{}/stream_chunk_000.coda", dir);
        fs::write(&coda_path, b"CODA").unwrap();

        let mut cache = SpectralCache::with_paths(
            &format!("{}/cache_index.json", dir),
            &dir,
            DEFAULT_CAPACITY_BYTES,
        );

        cache.register_chunk("stream_chunk_000", &coda_path);
        assert!(cache.has_chunk("stream_chunk_000"));

        // Delete the file manually
        fs::remove_file(&coda_path).unwrap();

        // has_chunk should now return false even though index has the entry
        assert!(!cache.has_chunk("stream_chunk_000"));

        teardown(&dir);
    }

    #[test]
    fn test_remove_chunk() {
        let dir = setup();

        let coda_path = format!("{}/stream_chunk_000.coda", dir);
        fs::write(&coda_path, b"CODA").unwrap();

        let mut cache = SpectralCache::with_paths(
            &format!("{}/cache_index.json", dir),
            &dir,
            DEFAULT_CAPACITY_BYTES,
        );

        cache.register_chunk("stream_chunk_000", &coda_path);
        assert!(cache.has_chunk("stream_chunk_000"));

        let removed = cache.remove_chunk("stream_chunk_000");
        assert!(removed);
        assert!(!cache.has_chunk("stream_chunk_000"));
        assert_eq!(cache.chunk_count(), 0);

        // File should be deleted
        assert!(!Path::new(&coda_path).exists());

        teardown(&dir);
    }

    #[test]
    fn test_remove_nonexistent_chunk() {
        let dir = setup();

        let mut cache = SpectralCache::with_paths(
            &format!("{}/cache_index.json", dir),
            &dir,
            DEFAULT_CAPACITY_BYTES,
        );

        let removed = cache.remove_chunk("nonexistent");
        assert!(!removed);

        teardown(&dir);
    }

    #[test]
    fn test_get_metadata() {
        let dir = setup();

        let coda_path = format!("{}/stream_chunk_000.coda", dir);
        fs::write(&coda_path, b"CODA data here").unwrap();

        let mut cache = SpectralCache::with_paths(
            &format!("{}/cache_index.json", dir),
            &dir,
            DEFAULT_CAPACITY_BYTES,
        );

        cache.register_chunk("stream_chunk_000", &coda_path);

        let meta = cache.get_metadata("stream_chunk_000").unwrap();
        assert_eq!(meta.chunk_id, "stream_chunk_000");
        assert!(meta.size_bytes > 0);
        assert!(meta.timestamp > 0);

        teardown(&dir);
    }

    #[test]
    fn test_all_chunk_ids_sorted() {
        let dir = setup();

        let mut cache = SpectralCache::with_paths(
            &format!("{}/cache_index.json", dir),
            &dir,
            DEFAULT_CAPACITY_BYTES,
        );

        // Register in non-sorted order
        for i in [2, 0, 1] {
            let coda_path = format!("{}/stream_chunk_{:03}.coda", dir, i);
            fs::write(&coda_path, b"CODA").unwrap();
            cache.register_chunk(&format!("stream_chunk_{:03}", i), &coda_path);
        }

        let ids = cache.all_chunk_ids();
        assert_eq!(ids, vec!["stream_chunk_000", "stream_chunk_001", "stream_chunk_002"]);

        teardown(&dir);
    }

    #[test]
    fn test_lru_eviction() {
        let dir = setup();

        // Use a very small capacity (100 bytes)
        let mut cache = SpectralCache::with_paths(
            &format!("{}/cache_index.json", dir),
            &dir,
            100, // 100 byte capacity
        );

        // Register chunks that exceed capacity
        for i in 0..5 {
            let coda_path = format!("{}/stream_chunk_{:03}.coda", dir, i);
            // Each file is ~50 bytes
            fs::write(&coda_path, format!("CODA chunk data {:040}", i).as_bytes()).unwrap();
            cache.register_chunk(&format!("stream_chunk_{:03}", i), &coda_path);
        }

        // Some chunks should have been evicted
        assert!(cache.total_size() <= 100 + 50); // Allow small margin for last chunk

        teardown(&dir);
    }

    #[test]
    fn test_rebuild_from_disk() {
        let dir = setup();

        // Create .coda files without using the cache
        for i in 0..3 {
            let coda_path = format!("{}/stream_chunk_{:03}.coda", dir, i);
            fs::write(&coda_path, format!("CODA chunk {}", i).as_bytes()).unwrap();
        }

        // Create a cache pointing at the directory — should auto-rebuild
        let cache = SpectralCache::with_paths(
            &format!("{}/cache_index.json", dir),
            &dir,
            DEFAULT_CAPACITY_BYTES,
        );

        assert_eq!(cache.chunk_count(), 3);
        assert!(cache.has_chunk("stream_chunk_000"));
        assert!(cache.has_chunk("stream_chunk_002"));

        teardown(&dir);
    }

    #[test]
    fn test_corrupt_index_rebuilds() {
        let dir = setup();

        // Write a corrupt JSON index
        let index_path = format!("{}/cache_index.json", dir);
        fs::write(&index_path, "this is not valid json{{{").unwrap();

        // Create some .coda files
        for i in 0..2 {
            let coda_path = format!("{}/stream_chunk_{:03}.coda", dir, i);
            fs::write(&coda_path, b"CODA").unwrap();
        }

        // Cache should rebuild from .coda files
        let cache = SpectralCache::with_paths(
            &index_path,
            &dir,
            DEFAULT_CAPACITY_BYTES,
        );

        assert_eq!(cache.chunk_count(), 2);

        teardown(&dir);
    }

    #[test]
    fn test_capacity_default() {
        let cache = SpectralCache::new();
        assert_eq!(cache.capacity(), 5 * 1_073_741_824);
    }

    #[test]
    fn test_chunk_metadata_serialization() {
        let meta = ChunkMetadata {
            chunk_id: "stream_chunk_042".to_string(),
            file_path: "knowledge_base/stream_chunk_042.coda".to_string(),
            size_bytes: 49216,
            timestamp: 1700000000,
        };

        let json = serde_json::to_string(&meta).unwrap();
        let decoded: ChunkMetadata = serde_json::from_str(&json).unwrap();

        assert_eq!(decoded.chunk_id, "stream_chunk_042");
        assert_eq!(decoded.size_bytes, 49216);
        assert_eq!(decoded.timestamp, 1700000000);
    }
}

//! Module 38: MemoryMappedVault — Bóveda de Conocimiento Mapeada en Memoria
//!
//! Uses `mmap` (memory-mapped files) to read `.coda` knowledge files
//! directly from disk through the OS virtual memory system, without
//! loading the entire file into physical RAM.
//!
//! # Why mmap?
//!
//! When distilling a large model like Kimi-K3, the resulting `.coda`
//! file can be ~5 GB. A machine with 8–16 GB of RAM cannot load this
//! entirely. With mmap, the OS loads only the pages that are actually
//! accessed, keeping physical RAM usage bounded by the working set
//! (typically a few KB for a spectral signature, or ~50 KB for a full
//! tensor), regardless of the total file size.
//!
//! # USB RAM Disk Mode (Module 41)
//!
//! When a file path belongs to a USB mount point (detected via
//! `--usb-mount`), `open()` uses `MmapOptions::populate()` to tell
//! the OS to aggressively prefetch pages from the USB into the CPU
//! cache. This is critical for USB drives where random access latency
//! is ~10ms vs SSD ~0.1ms.
//!
//! A banner is printed at startup:
//! ```text
//! [Vault] Conocimiento cargado desde memoria USB externa.
//! [Vault] RAM del sistema protegida.
//! ```
//!
//! # Architecture
//!
//! ```text
//! ┌─────────────────────────────────────┐
//! │  .coda file on disk/USB (5 GB)      │
//! │  ┌──────┬──────┬──────┬──────┐     │
//! │  │ HDR  │ T0   │ T1   │ T2…  │     │
//! │  └──────┴──────┴──────┴──────┘     │
//! └───────────┬─────────────────────────┘
//!             │ mmap (read-only)
//!             │ USB: MmapOptions::populate()
//!             ▼
//! ┌─────────────────────────────────────┐
//! │  Virtual Memory (process address)   │
//! │  &[u8] slice — zero-copy access     │
//! │  Only accessed pages are in RAM     │
//! └───────────┬─────────────────────────┘
//!             │ read_tensor_at_offset()
//!             ▼
//! ┌─────────────────────────────────────┐
//! │  VisualTensor3D (only the slice)    │
//! │  ~50 KB in RAM, not 5 GB           │
//! └─────────────────────────────────────┘
//! ```
//!
//! # Safety
//!
//! - The mmap is opened **read-only** — no writes to the file.
//! - All offset/size accesses are bounds-checked before slicing.
//! - No `unsafe` code is exposed to callers — all operations return
//!   `Result<_, String>` with descriptive errors on out-of-bounds access.
//! - The `Mmap` handle is held inside the struct, keeping the mapping
//!   alive for the lifetime of the `MemoryMappedVault`.

use crate::visual_tensor::VisualTensor3D;

use memmap2::Mmap;
use std::fs::File;
use std::path::Path;

// ═══════════════════════════════════════════════════════════════
//  Constants
// ═══════════════════════════════════════════════════════════════

/// Size of the `.coda` file header (magic + version + width + height + depth).
const CODA_HEADER_SIZE: usize = 20;

/// Magic header bytes for a valid `.coda` file.
const CODA_MAGIC: &[u8; 4] = b"CODA";

/// Expected `.coda` format version.
const CODA_VERSION: u32 = 1;

// ═══════════════════════════════════════════════════════════════
//  MemoryMappedVault — mmap-backed Knowledge Store
// ═════════════════════════════════════════════════════════════2

/// A memory-mapped `.coda` knowledge file.
///
/// The file is mapped read-only into the process's virtual address space.
/// Only the pages actually accessed are loaded into physical RAM by the
/// OS page fault handler — the rest stays on disk.
///
/// # Example
///
/// ```rust,no_run
/// use coda_matrix_core::mmap_vault::MemoryMappedVault;
///
/// let vault = MemoryMappedVault::open("knowledge_base/stream_chunk_000.coda").unwrap();
/// println!("File size: {} bytes", vault.get_file_size());
/// let tensor = vault.read_tensor_at_offset(0, vault.get_file_size() as usize).unwrap();
/// ```
pub struct MemoryMappedVault {
    /// The underlying memory-mapped region (read-only).
    mmap: Mmap,
    /// Path of the mapped file (for error messages).
    file_path: String,
    /// Total file size in bytes.
    file_size: u64,
    /// Whether this vault was opened from a USB drive (Module 41).
    is_usb: bool,
}

impl std::fmt::Debug for MemoryMappedVault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MemoryMappedVault")
            .field("file_path", &self.file_path)
            .field("file_size", &self.file_size)
            .field("width", &self.width())
            .field("height", &self.height())
            .field("depth", &self.depth())
            .finish()
    }
}

impl MemoryMappedVault {
    /// Open a `.coda` file and memory-map it read-only.
    ///
    /// # USB Mode (Module 41)
    ///
    /// If `usb_mount` is `Some(path)`, and the file path starts with
    /// the USB mount path, the mmap is configured with
    /// `MmapOptions::populate()` which tells the OS to aggressively
    /// prefetch pages from the USB into the CPU cache. A banner is
    /// printed indicating that the knowledge is loaded from USB.
    ///
    /// # Errors
    ///
    /// Returns `Err` if:
    /// - The file does not exist
    /// - The file cannot be opened
    /// - The mmap operation fails
    /// - The file is too small to contain a valid `.coda` header
    /// - The magic header is not "CODA"
    /// - The version is not 1
    pub fn open(file_path: &str) -> Result<Self, String> {
        Self::open_with_usb(file_path, None)
    }

    /// Open a `.coda` file with optional USB mount path (Module 41).
    ///
    /// If `usb_mount` is `Some(path)` and the file is on the USB,
    /// uses `MmapOptions::populate()` for aggressive prefetching.
    ///
    /// # Parameters
    ///
    /// - `file_path`: Path to the `.coda` file
    /// - `usb_mount`: Optional USB mount point (e.g., `Some("E:\\")` or `Some("/media/usb")`)
    pub fn open_with_usb(file_path: &str, usb_mount: Option<&str>) -> Result<Self, String> {
        let path = Path::new(file_path);
        if !path.exists() {
            return Err(format!(
                "Archivo no encontrado: '{}'",
                file_path
            ));
        }

        let file = File::open(file_path)
            .map_err(|e| format!("Error abriendo '{}': {}", file_path, e))?;

        let metadata = file.metadata()
            .map_err(|e| format!("Error leyendo metadatos de '{}': {}", file_path, e))?;

        let file_size = metadata.len();

        if file_size < CODA_HEADER_SIZE as u64 {
            return Err(format!(
                "Archivo demasiado pequeño ({} bytes < {} header mínimo): '{}'",
                file_size, CODA_HEADER_SIZE, file_path
            ));
        }

        // Determine if this file is on a USB drive
        let is_usb = if let Some(ref mount) = usb_mount {
            let mount_path = Path::new(mount);
            path.starts_with(mount_path)
        } else {
            false
        };

        // Map the file read-only, with USB prefetching if applicable
        let mmap = unsafe {
            if is_usb {
                // USB mode: use MmapOptions::populate() for aggressive prefetching
                // This tells the OS to read pages from USB into CPU cache eagerly,
                // reducing the high random-access latency of USB drives (~10ms vs SSD ~0.1ms)
                let mut opts = memmap2::MmapOptions::new();
                opts.populate();
                opts.map(&file)
                    .map_err(|e| format!("Error mapeando '{}' (USB populate): {}", file_path, e))?
            } else {
                // Standard mode: regular mmap
                Mmap::map(&file)
                    .map_err(|e| format!("Error mapeando '{}': {}", file_path, e))?
            }
        };

        // Validate the magic header
        if &mmap[0..4] != CODA_MAGIC {
            return Err(format!(
                "Cabecera mágica inválida en '{}' (esperaba 'CODA')",
                file_path
            ));
        }

        // Validate the version
        let version = u32::from_le_bytes([mmap[4], mmap[5], mmap[6], mmap[7]]);
        if version != CODA_VERSION {
            return Err(format!(
                "Versión .coda no soportada en '{}': {} (esperaba {})",
                file_path, version, CODA_VERSION
            ));
        }

        // Print USB banner if knowledge is loaded from USB
        if is_usb {
            println!("[Vault] Conocimiento cargado desde memoria USB externa.");
            println!("[Vault] RAM del sistema protegida.");
            println!("[Vault] Archivo: {} ({} bytes, mmap populate activo)", file_path, file_size);
        }

        Ok(Self {
            mmap,
            file_path: file_path.to_string(),
            file_size,
            is_usb,
        })
    }

    /// Returns whether this vault was opened from a USB drive.
    pub fn is_usb(&self) -> bool {
        self.is_usb
    }

    /// Read a tensor from the mmap at a specific offset and size.
    ///
    /// This reads only the requested portion of the file — the OS
    /// loads just those pages into physical RAM via page faults.
    /// The rest of the file (potentially gigabytes) remains on disk.
    ///
    /// # Parameters
    ///
    /// - `offset`: Byte offset into the mmap where the tensor data begins.
    ///   For a standard `.coda` file, the tensor data starts at byte 20
    ///   (after the header).
    /// - `size`: Number of bytes to read starting from `offset`.
    ///
    /// # Returns
    ///
    /// A `VisualTensor3D` reconstructed from the bytes. The dimensions
    /// are read from the `.coda` header (bytes 8–19), and the f32 data
    /// is read from the `[offset, offset+size)` range.
    ///
    /// # Errors
    ///
    /// Returns `Err` if the offset/size is out of bounds, or if the
    /// data cannot be deserialized into valid f32 values.
    pub fn read_tensor_at_offset(
        &self,
        offset: usize,
        size: usize,
    ) -> Result<VisualTensor3D, String> {
        // Bounds check — prevent out-of-bounds access
        if offset >= self.mmap.len() {
            return Err(format!(
                "Offset {} excede el tamaño del archivo mapeado ({} bytes): '{}'",
                offset, self.mmap.len(), self.file_path
            ));
        }

        let end = offset.saturating_add(size);
        if end > self.mmap.len() {
            return Err(format!(
                "Rango [{}..{}) excede el archivo mapeado ({} bytes): '{}'",
                offset, end, self.mmap.len(), self.file_path
            ));
        }

        // Read dimensions from the header (always at bytes 8-19)
        let width = u32::from_le_bytes([
            self.mmap[8], self.mmap[9], self.mmap[10], self.mmap[11],
        ]) as usize;
        let height = u32::from_le_bytes([
            self.mmap[12], self.mmap[13], self.mmap[14], self.mmap[15],
        ]) as usize;
        let depth = u32::from_le_bytes([
            self.mmap[16], self.mmap[17], self.mmap[18], self.mmap[19],
        ]) as usize;

        if width == 0 || height == 0 || depth == 0 {
            return Err(format!(
                "Dimensiones inválidas en '{}': {}×{}×{}",
                self.file_path, width, height, depth
            ));
        }

        let expected_floats = width * height * depth;

        // Slice the mmap at the requested range — this triggers page faults
        // only for the accessed pages, not the entire file
        let slice = &self.mmap[offset..end];

        // Deserialize f32 values from the slice
        let available_floats = slice.len() / 4;
        let n = available_floats.min(expected_floats);
        let mut data = Vec::with_capacity(expected_floats);

        for i in 0..n {
            let byte_offset = i * 4;
            if byte_offset + 4 <= slice.len() {
                let value = f32::from_le_bytes([
                    slice[byte_offset],
                    slice[byte_offset + 1],
                    slice[byte_offset + 2],
                    slice[byte_offset + 3],
                ]);
                data.push(value);
            }
        }

        // Pad with zeros if fewer floats than expected
        data.resize(expected_floats, 0.0);

        Ok(VisualTensor3D::from_data(data, width, height, depth))
    }

    /// Read only the spectral signature (first 192 floats = 768 bytes)
    /// from the mmap, without loading the full tensor.
    ///
    /// This is used by the RAG engine for scoring chunks — it reads
    /// only the lightweight 8×8×3 signature from each `.coda` file.
    ///
    /// # Parameters
    ///
    /// - `sig_floats`: Number of floats in the signature (typically 192 = 8×8×3).
    pub fn read_spectral_signature(&self, sig_floats: usize) -> Result<Vec<f32>, String> {
        let data_start = CODA_HEADER_SIZE;
        let sig_bytes = sig_floats * 4;

        let end = data_start.saturating_add(sig_bytes);
        if end > self.mmap.len() {
            // File doesn't have enough data — read what we can
            let available = self.mmap.len().saturating_sub(data_start);
            let available_floats = available / 4;
            if available_floats < 16 {
                return Err(format!(
                    "Muy pocos datos en '{}' ({} floats < 16 mínimo)",
                    self.file_path, available_floats
                ));
            }
            return self.read_floats_from_mmap(data_start, available_floats.min(sig_floats));
        }

        self.read_floats_from_mmap(data_start, sig_floats)
    }

    /// Internal: read `n` f32 values starting at `offset` from the mmap.
    fn read_floats_from_mmap(
        &self,
        offset: usize,
        n: usize,
    ) -> Result<Vec<f32>, String> {
        let mut result = Vec::with_capacity(n);

        for i in 0..n {
            let byte_offset = offset + i * 4;
            if byte_offset + 4 <= self.mmap.len() {
                let value = f32::from_le_bytes([
                    self.mmap[byte_offset],
                    self.mmap[byte_offset + 1],
                    self.mmap[byte_offset + 2],
                    self.mmap[byte_offset + 3],
                ]);
                result.push(value);
            }
        }

        Ok(result)
    }

    /// Read the full tensor data from the mmap (all f32 values after the header).
    ///
    /// This is equivalent to `read_tensor_at_offset(CODA_HEADER_SIZE, data_size)`.
    pub fn read_full_tensor(&self) -> Result<VisualTensor3D, String> {
        let data_size = self.mmap.len().saturating_sub(CODA_HEADER_SIZE);
        self.read_tensor_at_offset(CODA_HEADER_SIZE, data_size)
    }

    /// Get the total file size in bytes.
    pub fn get_file_size(&self) -> u64 {
        self.file_size
    }

    /// Get the file path.
    pub fn file_path(&self) -> &str {
        &self.file_path
    }

    /// Get the width dimension from the header.
    pub fn width(&self) -> usize {
        u32::from_le_bytes([
            self.mmap[8], self.mmap[9], self.mmap[10], self.mmap[11],
        ]) as usize
    }

    /// Get the height dimension from the header.
    pub fn height(&self) -> usize {
        u32::from_le_bytes([
            self.mmap[12], self.mmap[13], self.mmap[14], self.mmap[15],
        ]) as usize
    }

    /// Get the depth dimension from the header.
    pub fn depth(&self) -> usize {
        u32::from_le_bytes([
            self.mmap[16], self.mmap[17], self.mmap[18], self.mmap[19],
        ]) as usize
    }

    /// Get the number of f32 data elements (width × height × depth).
    pub fn tensor_volume(&self) -> usize {
        self.width() * self.height() * self.depth()
    }

    /// Get a reference to the raw mmap bytes (for advanced use).
    pub fn as_bytes(&self) -> &[u8] {
        &self.mmap
    }
}

// ═══════════════════════════════════════════════════════════════
//  Tests
// ═══════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write as IoWrite;

    /// Helper: create a valid `.coda` file with the given f32 data.
    fn create_test_coda(path: &str, width: u32, height: u32, depth: u32, data: &[f32]) {
        let mut file = std::fs::File::create(path).unwrap();
        file.write_all(b"CODA").unwrap();
        file.write_all(&1u32.to_le_bytes()).unwrap();
        file.write_all(&width.to_le_bytes()).unwrap();
        file.write_all(&height.to_le_bytes()).unwrap();
        file.write_all(&depth.to_le_bytes()).unwrap();
        for &val in data {
            file.write_all(&val.to_le_bytes()).unwrap();
        }
    }

    #[test]
    fn test_mmap_vault_open_valid() {
        let dir = "/tmp/test_mmap_vault_open";
        let _ = std::fs::remove_dir_all(dir);
        std::fs::create_dir_all(dir).unwrap();

        let path = format!("{}/test.coda", dir);
        let volume = 64 * 64 * 3;
        let data: Vec<f32> = (0..volume).map(|i| (i as f32 * 0.01).sin()).collect();
        create_test_coda(&path, 64, 64, 3, &data);

        let vault = MemoryMappedVault::open(&path);
        assert!(vault.is_ok(), "Failed to open: {:?}", vault.err());

        let vault = vault.unwrap();
        assert_eq!(vault.width(), 64);
        assert_eq!(vault.height(), 64);
        assert_eq!(vault.depth(), 3);
        assert_eq!(vault.tensor_volume(), volume);
        assert!(vault.get_file_size() > 0);

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_mmap_vault_open_nonexistent() {
        let result = MemoryMappedVault::open("/nonexistent_file_12345.coda");
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("no encontrado"));
    }

    #[test]
    fn test_mmap_vault_open_invalid_magic() {
        let dir = "/tmp/test_mmap_bad_magic";
        let _ = std::fs::remove_dir_all(dir);
        std::fs::create_dir_all(dir).unwrap();

        let path = format!("{}/bad.coda", dir);
        let mut file = std::fs::File::create(&path).unwrap();
        file.write_all(b"XODA").unwrap(); // wrong magic
        file.write_all(&1u32.to_le_bytes()).unwrap();
        file.write_all(&64u32.to_le_bytes()).unwrap();
        file.write_all(&64u32.to_le_bytes()).unwrap();
        file.write_all(&3u32.to_le_bytes()).unwrap();

        let result = MemoryMappedVault::open(&path);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("inválida"));

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_mmap_vault_open_invalid_version() {
        let dir = "/tmp/test_mmap_bad_ver";
        let _ = std::fs::remove_dir_all(dir);
        std::fs::create_dir_all(dir).unwrap();

        let path = format!("{}/badver.coda", dir);
        let mut file = std::fs::File::create(&path).unwrap();
        file.write_all(b"CODA").unwrap();
        file.write_all(&99u32.to_le_bytes()).unwrap(); // wrong version
        file.write_all(&64u32.to_le_bytes()).unwrap();
        file.write_all(&64u32.to_le_bytes()).unwrap();
        file.write_all(&3u32.to_le_bytes()).unwrap();

        let result = MemoryMappedVault::open(&path);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("no soportada"));

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_mmap_vault_read_tensor_at_offset() {
        let dir = "/tmp/test_mmap_read_offset";
        let _ = std::fs::remove_dir_all(dir);
        std::fs::create_dir_all(dir).unwrap();

        let path = format!("{}/test.coda", dir);
        let volume = 64 * 64 * 3;
        let data: Vec<f32> = (0..volume).map(|i| (i as f32 * 0.01).cos()).collect();
        create_test_coda(&path, 64, 64, 3, &data);

        let vault = MemoryMappedVault::open(&path).unwrap();

        // Read the full tensor (data starts at offset 20 = CODA_HEADER_SIZE)
        let data_size = vault.get_file_size() as usize - CODA_HEADER_SIZE;
        let tensor = vault.read_tensor_at_offset(CODA_HEADER_SIZE, data_size);
        assert!(tensor.is_ok(), "Failed to read tensor: {:?}", tensor.err());

        let tensor = tensor.unwrap();
        assert_eq!(tensor.width, 64);
        assert_eq!(tensor.height, 64);
        assert_eq!(tensor.depth, 3);
        assert_eq!(tensor.data.len(), volume);

        // Verify first few values
        for i in 0..10.min(data.len()) {
            assert!((tensor.data[i] - data[i]).abs() < 1e-6,
                "Mismatch at {}: expected {}, got {}",
                i, data[i], tensor.data[i]);
        }

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_mmap_vault_read_out_of_bounds() {
        let dir = "/tmp/test_mmap_oob";
        let _ = std::fs::remove_dir_all(dir);
        std::fs::create_dir_all(dir).unwrap();

        let path = format!("{}/test.coda", dir);
        let volume = 64 * 64 * 3;
        let data: Vec<f32> = (0..volume).map(|i| i as f32).collect();
        create_test_coda(&path, 64, 64, 3, &data);

        let vault = MemoryMappedVault::open(&path).unwrap();

        // Offset beyond file size
        let result = vault.read_tensor_at_offset(vault.get_file_size() as usize + 100, 10);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("excede"));

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_mmap_vault_read_spectral_signature() {
        let dir = "/tmp/test_mmap_sig";
        let _ = std::fs::remove_dir_all(dir);
        std::fs::create_dir_all(dir).unwrap();

        let path = format!("{}/test.coda", dir);
        let volume = 64 * 64 * 3;
        let data: Vec<f32> = (0..volume).map(|i| (i as f32 * 0.001).sin()).collect();
        create_test_coda(&path, 64, 64, 3, &data);

        let vault = MemoryMappedVault::open(&path).unwrap();

        let sig = vault.read_spectral_signature(192);
        assert!(sig.is_ok(), "Failed to read signature: {:?}", sig.err());

        let sig = sig.unwrap();
        assert_eq!(sig.len(), 192);

        // Verify first few values match
        for i in 0..10.min(data.len()) {
            assert!((sig[i] - data[i]).abs() < 1e-6,
                "Signature mismatch at {}: expected {}, got {}",
                i, data[i], sig[i]);
        }

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_mmap_vault_read_full_tensor() {
        let dir = "/tmp/test_mmap_full";
        let _ = std::fs::remove_dir_all(dir);
        std::fs::create_dir_all(dir).unwrap();

        let path = format!("{}/test.coda", dir);
        let volume = 64 * 64 * 3;
        let data: Vec<f32> = (0..volume).map(|i| (i as f32 * 0.01).sin()).collect();
        create_test_coda(&path, 64, 64, 3, &data);

        let vault = MemoryMappedVault::open(&path).unwrap();
        let tensor = vault.read_full_tensor();
        assert!(tensor.is_ok());

        let tensor = tensor.unwrap();
        assert_eq!(tensor.data.len(), volume);

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_mmap_vault_as_bytes() {
        let dir = "/tmp/test_mmap_bytes";
        let _ = std::fs::remove_dir_all(dir);
        std::fs::create_dir_all(dir).unwrap();

        let path = format!("{}/test.coda", dir);
        let volume = 64 * 64 * 3;
        let data: Vec<f32> = vec![0.5; volume];
        create_test_coda(&path, 64, 64, 3, &data);

        let vault = MemoryMappedVault::open(&path).unwrap();
        let bytes = vault.as_bytes();

        // Check magic
        assert_eq!(&bytes[0..4], b"CODA");
        assert_eq!(bytes.len(), vault.get_file_size() as usize);

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_mmap_vault_file_path() {
        let dir = "/tmp/test_mmap_path";
        let _ = std::fs::remove_dir_all(dir);
        std::fs::create_dir_all(dir).unwrap();

        let path = format!("{}/test.coda", dir);
        let volume = 64 * 64 * 3;
        let data: Vec<f32> = vec![0.0; volume];
        create_test_coda(&path, 64, 64, 3, &data);

        let vault = MemoryMappedVault::open(&path).unwrap();
        assert!(vault.file_path().contains("test.coda"));

        let _ = std::fs::remove_dir_all(dir);
    }
}

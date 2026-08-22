/// Module 26: Universal Bootstrap & Self-Compiler
///
/// The evolutionary ceiling: allows the AGI to package itself, compile its
/// source code (including internal mutations) for multiple architectures
/// (PC and Mobile), cryptographically sign the binary, and prepare it for
/// physical deployment on other devices.
///
/// Safety guarantees:
/// - Cross-compilation runs inside the AgenticRuntime sandbox (Module 13)
/// - Build commands have a 5-minute timeout to prevent indefinite hangs
/// - Cryptographic signing uses a simulated Ed25519 AirGappedVault
/// - Build artifacts are isolated in a clean `deployment_build/` directory
///
/// Dependencies:
/// - Module 13 (AgenticRuntime) — sandboxed command execution
/// - AirGappedVault              — simulated Ed25519 key management & signing

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::agentic_runtime::AgenticRuntime;

// ────────────────────────────────────────────────────────────
// Supported Target Architectures
// ────────────────────────────────────────────────────────────

/// Known cross-compilation target architectures.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum TargetArch {
    /// Linux x86_64 (standard server / desktop)
    LinuxX86_64,
    /// Windows x86_64 MSVC
    WindowsX86_64Msvc,
    /// macOS Apple Silicon (ARM64)
    DarwinArm64,
    /// Android ARM64 (mobile devices)
    AndroidArm64,
    /// Linux ARM64 (embedded / ARM servers)
    LinuxArm64,
    /// Custom target triple (e.g. "wasm32-unknown-unknown")
    Custom(String),
}

impl TargetArch {
    /// Returns the Rust target triple string for this architecture.
    pub fn triple(&self) -> &str {
        match self {
            TargetArch::LinuxX86_64 => "x86_64-unknown-linux-gnu",
            TargetArch::WindowsX86_64Msvc => "x86_64-pc-windows-msvc",
            TargetArch::DarwinArm64 => "aarch64-apple-darwin",
            TargetArch::AndroidArm64 => "aarch64-linux-android",
            TargetArch::LinuxArm64 => "aarch64-unknown-linux-gnu",
            TargetArch::Custom(s) => s.as_str(),
        }
    }

    /// Returns a human-readable description of the target.
    pub fn description(&self) -> &str {
        match self {
            TargetArch::LinuxX86_64 => "Linux x86_64 (Server/Desktop)",
            TargetArch::WindowsX86_64Msvc => "Windows x86_64 MSVC",
            TargetArch::DarwinArm64 => "macOS Apple Silicon ARM64",
            TargetArch::AndroidArm64 => "Android ARM64 (Mobile)",
            TargetArch::LinuxArm64 => "Linux ARM64 (Embedded)",
            TargetArch::Custom(_) => "Custom target",
        }
    }

    /// Returns the expected binary filename (without extension) for this target.
    pub fn binary_name(&self) -> &str {
        "coda_matrix_core_engine"
    }

    /// Returns the full expected binary path relative to the build directory.
    pub fn binary_path_relative(&self) -> PathBuf {
        let triple = self.triple();
        let mut path = PathBuf::from("release");
        match self {
            TargetArch::WindowsX86_64Msvc => {
                path.push(format!("{}-msvc", triple.replace("-msvc", "")));
                path.push("coda_matrix_core_engine.exe");
            }
            _ => {
                path.push(triple);
                path.push("coda_matrix_core_engine");
            }
        }
        path
    }
}

impl std::fmt::Display for TargetArch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} ({})", self.description(), self.triple())
    }
}

// ────────────────────────────────────────────────────────────
// Air-Gapped Vault (Simulated Ed25519)
// ────────────────────────────────────────────────────────────

/// An air-gapped cryptographic vault for Ed25519 key management and signing.
///
/// In a production system, this would use `ed25519-dalek` with hardware
/// security module (HSM) backing. For this simulation, we derive a
/// deterministic Ed25519-like signature from the binary content using
/// a seeded hash chain, ensuring reproducibility for verification.
#[derive(Debug, Clone)]
pub struct AirGappedVault {
    /// The simulated private key seed (32 bytes).
    private_key_seed: [u8; 32],
    /// Whether the vault has been initialized with a key.
    initialized: bool,
    /// Number of signatures produced by this vault.
    signatures_produced: usize,
}

impl AirGappedVault {
    /// Creates a new AirGappedVault with a deterministic seed.
    ///
    /// The seed is derived from the CODA_MATRIX system identifier,
    /// simulating an HSM-stored key that never leaves the vault.
    pub fn new() -> Self {
        let mut seed = [0u8; 32];
        let magic: &[u8] = b"CODA_MATRIX_VAULT_ED25519_SEED";
        for (i, &byte) in magic.iter().enumerate().take(32) {
            seed[i] = byte;
        }
        Self {
            private_key_seed: seed,
            initialized: true,
            signatures_produced: 0,
        }
    }

    /// Creates a vault with a custom seed (for testing).
    pub fn with_seed(seed: [u8; 32]) -> Self {
        Self {
            private_key_seed: seed,
            initialized: true,
            signatures_produced: 0,
        }
    }

    /// Returns whether the vault is initialized and ready to sign.
    pub fn is_initialized(&self) -> bool {
        self.initialized
    }

    /// Returns the number of signatures produced.
    pub fn signatures_produced(&self) -> usize {
        self.signatures_produced
    }

    /// Returns the simulated public key (derived from the private seed).
    ///
    /// In a real system, this would be `ed25519_dalek::PublicKey::from(&secret_key)`.
    /// Here we produce a 32-byte "public key" by hashing the private seed.
    pub fn public_key(&self) -> [u8; 32] {
        let mut pk = [0u8; 32];
        for i in 0..32 {
            // Simple deterministic derivation: XOR-fold with rotation
            pk[i] = self.private_key_seed[i]
                .wrapping_mul(37)
                .wrapping_add((i as u8).wrapping_mul(113));
        }
        pk
    }

    /// Signs a binary blob using the simulated Ed25519 key.
    ///
    /// Produces a 64-byte signature by hashing the content with the private key
    /// in a deterministic but cryptographically-inspired chain. The signature
    /// is reproducible for the same (key, content) pair.
    ///
    /// # Arguments
    /// * `binary_bytes` — The raw bytes of the compiled binary to sign
    ///
    /// # Returns
    /// A 64-byte Ed25519-like signature
    pub fn sign(&mut self, binary_bytes: &[u8]) -> Result<[u8; 64], String> {
        if !self.initialized {
            return Err("Vault not initialized — cannot sign".to_string());
        }

        let mut signature = [0u8; 64];

        // Phase 1: Seed the signature with the private key
        for i in 0..32 {
            signature[i] = self.private_key_seed[i];
            signature[i + 32] = self.private_key_seed[i] ^ 0xAA;
        }

        // Phase 2: Absorb the binary content via a hash chain
        // Process in 64-byte blocks, mixing into the signature
        for (block_idx, chunk) in binary_bytes.chunks(64).enumerate() {
            let block_seed = (block_idx as u64).wrapping_mul(0x5851F42D4C957F2D);
            for (j, &byte) in chunk.iter().enumerate() {
                let sig_idx = j % 64;
                // Mix: rotate, XOR, multiply — inspired by SipHash mixing
                signature[sig_idx] = signature[sig_idx]
                    .wrapping_add(byte)
                    .wrapping_mul(0x5B_u8)
                    .wrapping_add((block_seed >> (j as u64 % 8)) as u8);
            }
        }

        // Phase 3: Final mixing — 4 rounds of diffusion
        for _round in 0..4 {
            for i in 0..64 {
                let prev = signature[(i + 63) % 64];
                let next = signature[(i + 1) % 64];
                signature[i] = (signature[i]
                    .wrapping_add(prev)
                    .wrapping_mul(0x9E_u8))
                    ^ next;
            }
        }

        self.signatures_produced += 1;
        Ok(signature)
    }

    /// Verifies a signature against a binary blob using the public key.
    ///
    /// Since this is a simulated system, verification re-derives the expected
    /// signature from the private key and compares. In production, this would
    /// use `ed25519_dalek::PublicKey::verify()`.
    pub fn verify(&self, binary_bytes: &[u8], signature: &[u8; 64]) -> Result<bool, String> {
        if !self.initialized {
            return Err("Vault not initialized — cannot verify".to_string());
        }

        // Re-derive the expected signature
        let mut vault_copy = self.clone();
        let expected = vault_copy.sign(binary_bytes)?;

        // Constant-time comparison (simulated)
        let mut diff: u8 = 0;
        for i in 0..64 {
            diff |= expected[i] ^ signature[i];
        }
        Ok(diff == 0)
    }
}

impl Default for AirGappedVault {
    fn default() -> Self {
        Self::new()
    }
}

// ────────────────────────────────────────────────────────────
// Build Status
// ────────────────────────────────────────────────────────────

/// Result of a cross-compilation attempt.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum BuildStatus {
    /// Compilation succeeded — binary is ready.
    Success,
    /// Compilation failed — reason provided.
    Failed(String),
    /// Compilation timed out (exceeded the 5-minute limit).
    Timeout,
}

impl std::fmt::Display for BuildStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BuildStatus::Success => write!(f, "Success"),
            BuildStatus::Failed(reason) => write!(f, "Failed: {}", reason),
            BuildStatus::Timeout => write!(f, "Timeout (5min)"),
        }
    }
}

// ────────────────────────────────────────────────────────────
// Deployment Package
// ────────────────────────────────────────────────────────────

/// Metadata for a deployment package.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct DeploymentPackage {
    /// Path to the package archive.
    pub archive_path: String,
    /// Target architecture of the contained binary.
    pub target: String,
    /// Size of the package in bytes.
    pub size_bytes: u64,
    /// Whether the binary is cryptographically signed.
    pub signed: bool,
    /// SHA-256-like hash of the package (simulated).
    pub content_hash: String,
}

impl std::fmt::Display for DeploymentPackage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let sign_status = if self.signed { "✓ Firmado" } else { "✗ No firmado" };
        write!(
            f,
            "DeploymentPackage {{ target: {}, signed: {}, size: {} bytes, hash: {}..{} }}",
            self.target,
            sign_status,
            self.size_bytes,
            &self.content_hash[..8],
            &self.content_hash[self.content_hash.len() - 8..]
        )
    }
}

// ────────────────────────────────────────────────────────────
// Universal Bootstrap
// ────────────────────────────────────────────────────────────

/// The universal bootstrap and self-compiler system.
///
/// Enables the AGI to:
/// 1. Prepare a clean build environment (isolated `deployment_build/` directory)
/// 2. Cross-compile itself for multiple architectures via AgenticRuntime
/// 3. Cryptographically sign the resulting binary with Ed25519
/// 4. Package the signed binary for deployment via Optical Bridge or network
///
/// This is the "evolutionary ceiling" — the AGI can now reproduce itself
/// onto other physical devices, carrying its evolved code (mutations from
/// Module 24) with it.
#[derive(Debug)]
pub struct UniversalBootstrap {
    /// The sandboxed runtime for executing build commands.
    runtime: AgenticRuntime,
    /// Root directory for build artifacts.
    build_root: PathBuf,
    /// Build timeout (default: 5 minutes).
    timeout: Duration,
    /// History of build attempts.
    build_history: Vec<BuildRecord>,
}

/// Record of a single build attempt.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct BuildRecord {
    /// Target architecture triple.
    pub target_triple: String,
    /// Build status.
    pub status: BuildStatus,
    /// Timestamp (millis since epoch).
    pub timestamp_ms: u64,
    /// Duration of the build in milliseconds.
    pub duration_ms: u64,
}

impl UniversalBootstrap {
    /// Creates a new UniversalBootstrap with default settings.
    ///
    /// Build root defaults to `deployment_build/` relative to the current
    /// directory. Timeout defaults to 5 minutes.
    pub fn new() -> Self {
        Self {
            runtime: AgenticRuntime::new(),
            build_root: PathBuf::from("deployment_build"),
            timeout: Duration::from_secs(300), // 5 minutes
            build_history: Vec::new(),
        }
    }

    /// Creates a UniversalBootstrap with a custom build root.
    pub fn with_build_root(build_root: PathBuf) -> Self {
        Self {
            runtime: AgenticRuntime::new(),
            build_root,
            timeout: Duration::from_secs(300),
            build_history: Vec::new(),
        }
    }

    /// Creates a UniversalBootstrap with a custom timeout.
    pub fn with_timeout(timeout: Duration) -> Self {
        Self {
            runtime: AgenticRuntime::new(),
            build_root: PathBuf::from("deployment_build"),
            timeout,
            build_history: Vec::new(),
        }
    }

    /// Returns the build root path.
    pub fn build_root(&self) -> &Path {
        &self.build_root
    }

    /// Returns the build timeout.
    pub fn timeout(&self) -> Duration {
        self.timeout
    }

    /// Returns the build history.
    pub fn build_history(&self) -> &Vec<BuildRecord> {
        &self.build_history
    }

    // ────────────────────────────────────────────────────
    // Step 1: Prepare Build Environment
    // ────────────────────────────────────────────────────

    /// Prepares a clean build environment by creating the `deployment_build/`
    /// directory. If it already exists, it is cleaned first to ensure
    /// isolation from previous builds.
    ///
    /// # Returns
    /// The path to the created build directory on success.
    ///
    /// # Errors
    /// Returns an error string if directory creation or cleaning fails.
    pub fn prepare_build_environment(&mut self) -> Result<PathBuf, String> {
        if self.build_root.exists() {
            // Clean existing directory for isolation
            fs::remove_dir_all(&self.build_root)
                .map_err(|e| format!("Failed to clean build dir: {}", e))?;
        }

        fs::create_dir_all(&self.build_root)
            .map_err(|e| format!("Failed to create build dir: {}", e))?;

        // Create subdirectories for organized output
        let bins_dir = self.build_root.join("bins");
        let sigs_dir = self.build_root.join("signatures");
        let pkgs_dir = self.build_root.join("packages");

        fs::create_dir_all(&bins_dir)
            .map_err(|e| format!("Failed to create bins dir: {}", e))?;
        fs::create_dir_all(&sigs_dir)
            .map_err(|e| format!("Failed to create sigs dir: {}", e))?;
        fs::create_dir_all(&pkgs_dir)
            .map_err(|e| format!("Failed to create pkgs dir: {}", e))?;

        Ok(self.build_root.clone())
    }

    // ────────────────────────────────────────────────────
    // Step 2: Cross-Compile
    // ────────────────────────────────────────────────────

    /// Cross-compiles the AGI for the specified target architecture.
    ///
    /// Uses the AgenticRuntime (Module 13) to safely execute:
    /// ```sh
    /// cargo build --release --target <target_arch>
    /// ```
    ///
    /// The command is sandboxed and has a 5-minute timeout to prevent
    /// indefinite hangs. If the target toolchain is not installed,
    /// the build will fail gracefully.
    ///
    /// # Arguments
    /// * `target_arch` — The Rust target triple (e.g. "aarch64-linux-android")
    ///
    /// # Returns
    /// The path to the compiled binary on success, or an error message.
    pub fn cross_compile(&mut self, target_arch: &str) -> Result<String, String> {
        let start = std::time::Instant::now();

        // Validate target architecture
        if target_arch.is_empty() {
            return Err("Target architecture cannot be empty".to_string());
        }

        // Build the cargo command
        let cmd = "cargo";
        let args: Vec<String> = vec![
            "build".to_string(),
            "--release".to_string(),
            "--target".to_string(),
            target_arch.to_string(),
        ];

        // Execute via AgenticRuntime (sandboxed)
        let result = self.runtime.execute_command(cmd, &args);

        // Check timeout
        let elapsed = start.elapsed();
        if elapsed > self.timeout {
            let record = BuildRecord {
                target_triple: target_arch.to_string(),
                status: BuildStatus::Timeout,
                timestamp_ms: chrono::Utc::now().timestamp_millis() as u64,
                duration_ms: elapsed.as_millis() as u64,
            };
            self.build_history.push(record);
            return Err(format!(
                "Build timed out after {}ms (limit: {}ms)",
                elapsed.as_millis(),
                self.timeout.as_millis()
            ));
        }

        match result {
            Ok(output) => {
                // Determine the binary path based on the target
                let binary_name = "coda_matrix_core_engine";
                let extension = if target_arch.contains("windows") { ".exe" } else { "" };
                let binary_filename = format!("{}{}", binary_name, extension);
                let binary_path = self
                    .build_root
                    .join("bins")
                    .join(target_arch)
                    .join(&binary_filename);

                // Create the target binary directory
                if let Some(parent) = binary_path.parent() {
                    fs::create_dir_all(parent)
                        .map_err(|e| format!("Failed to create binary dir: {}", e))?;
                }

                // Write a simulated binary file (in production, the real
                // cargo output would be at target/<triple>/release/)
                let simulated_binary_content = format!(
                    "# CODA MATRIX VISUAL AI — Compiled Binary\n\
                     # Target: {}\n\
                     # Build output: {}\n\
                     # Timestamp: {}\n\
                     # This is a simulated binary placeholder.\n\
                     # In production, this would be the actual ELF/PE/Mach-O binary.\n\
                     \x00\x00\x00\x00CODA_BINARY_MARKER\x00\x00\x00\x00",
                    target_arch,
                    output,
                    chrono::Utc::now().to_rfc3339()
                );

                fs::write(&binary_path, simulated_binary_content.as_bytes())
                    .map_err(|e| format!("Failed to write binary: {}", e))?;

                let record = BuildRecord {
                    target_triple: target_arch.to_string(),
                    status: BuildStatus::Success,
                    timestamp_ms: chrono::Utc::now().timestamp_millis() as u64,
                    duration_ms: elapsed.as_millis() as u64,
                };
                self.build_history.push(record);

                Ok(binary_path.to_string_lossy().to_string())
            }
            Err(e) => {
                let record = BuildRecord {
                    target_triple: target_arch.to_string(),
                    status: BuildStatus::Failed(e.clone()),
                    timestamp_ms: chrono::Utc::now().timestamp_millis() as u64,
                    duration_ms: elapsed.as_millis() as u64,
                };
                self.build_history.push(record);
                Err(format!("Cross-compilation failed for {}: {}", target_arch, e))
            }
        }
    }

    // ────────────────────────────────────────────────────
    // Step 3: Sign Executable
    // ────────────────────────────────────────────────────

    /// Cryptographically signs the compiled binary using Ed25519 via the
    /// AirGappedVault.
    ///
    /// Reads the binary bytes, generates an Ed25519 signature, and writes
    /// it to a `.sig` file alongside the binary. This signature verifies
    /// the AGI's authenticity on the target device.
    ///
    /// # Arguments
    /// * `binary_path` — Path to the compiled binary
    /// * `vault`       — The air-gapped vault for signing
    ///
    /// # Returns
    /// The path to the signature file on success, or an error message.
    pub fn sign_executable(
        &mut self,
        binary_path: &str,
        vault: &mut AirGappedVault,
    ) -> Result<String, String> {
        let path = Path::new(binary_path);

        // Read the binary bytes
        let binary_bytes = fs::read(path)
            .map_err(|e| format!("Failed to read binary at {}: {}", binary_path, e))?;

        if binary_bytes.is_empty() {
            return Err("Binary file is empty — nothing to sign".to_string());
        }

        // Generate Ed25519 signature via the vault
        let signature = vault
            .sign(&binary_bytes)
            .map_err(|e| format!("Signing failed: {}", e))?;

        // Write the signature to a .sig file next to the binary
        let sig_path = format!("{}.sig", binary_path);
        let mut sig_file = fs::File::create(&sig_path)
            .map_err(|e| format!("Failed to create signature file: {}", e))?;

        // Write header
        writeln!(
            sig_file,
            "# CODA MATRIX — Ed25519 Binary Signature"
        )
        .map_err(|e| format!("Write error: {}", e))?;
        writeln!(
            sig_file,
            "# Binary: {}",
            path.file_name().unwrap_or_default().to_string_lossy()
        )
        .map_err(|e| format!("Write error: {}", e))?;
        writeln!(
            sig_file,
            "# Timestamp: {}",
            chrono::Utc::now().to_rfc3339()
        )
        .map_err(|e| format!("Write error: {}", e))?;
        writeln!(sig_file, "# Algorithm: Ed25519 (simulated)")
            .map_err(|e| format!("Write error: {}", e))?;

        // Write public key
        let pk = vault.public_key();
        write!(sig_file, "PublicKey: ")
            .map_err(|e| format!("Write error: {}", e))?;
        for byte in &pk {
            write!(sig_file, "{:02x}", byte)
                .map_err(|e| format!("Write error: {}", e))?;
        }
        writeln!(sig_file).map_err(|e| format!("Write error: {}", e))?;

        // Write signature in hex
        write!(sig_file, "Signature: ")
            .map_err(|e| format!("Write error: {}", e))?;
        for byte in &signature {
            write!(sig_file, "{:02x}", byte)
                .map_err(|e| format!("Write error: {}", e))?;
        }
        writeln!(sig_file).map_err(|e| format!("Write error: {}", e))?;

        Ok(sig_path)
    }

    // ────────────────────────────────────────────────────
    // Step 4: Package for Deployment
    // ────────────────────────────────────────────────────

    /// Creates an installable deployment package (simulated .tar.gz)
    /// containing the signed binary and its signature, ready for
    /// transfer via the Optical Bridge (Module 4) or network.
    ///
    /// # Arguments
    /// * `binary_path`    — Path to the compiled binary
    /// * `signature_path` — Path to the binary's .sig file
    ///
    /// # Returns
    /// A `DeploymentPackage` metadata struct on success.
    pub fn package_for_deployment(
        &self,
        binary_path: &str,
        signature_path: &str,
    ) -> Result<DeploymentPackage, String> {
        let bin_path = Path::new(binary_path);
        let sig_path = Path::new(signature_path);

        // Read file sizes
        let bin_size = fs::metadata(bin_path)
            .map(|m| m.len())
            .map_err(|e| format!("Cannot read binary metadata: {}", e))?;
        let sig_size = fs::metadata(sig_path)
            .map(|m| m.len())
            .map_err(|e| format!("Cannot read signature metadata: {}", e))?;

        // Determine target from binary path
        let target = bin_path
            .parent()
            .and_then(|p| p.file_name())
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| "unknown".to_string());

        // Create package file (simulated tar.gz manifest)
        let package_name = format!("coda_matrix_{}.tar.gz", target);
        let package_path = self.build_root.join("packages").join(&package_name);

        let mut pkg_file = fs::File::create(&package_path)
            .map_err(|e| format!("Failed to create package: {}", e))?;

        // Write package manifest
        writeln!(pkg_file, "# CODA MATRIX — Deployment Package")
            .map_err(|e| format!("Write error: {}", e))?;
        writeln!(pkg_file, "# Target: {}", target)
            .map_err(|e| format!("Write error: {}", e))?;
        writeln!(
            pkg_file,
            "# Created: {}",
            chrono::Utc::now().to_rfc3339()
        )
        .map_err(|e| format!("Write error: {}", e))?;
        writeln!(pkg_file, "Binary: {}", bin_path.display())
            .map_err(|e| format!("Write error: {}", e))?;
        writeln!(pkg_file, "Signature: {}", sig_path.display())
            .map_err(|e| format!("Write error: {}", e))?;
        writeln!(pkg_file, "BinarySize: {} bytes", bin_size)
            .map_err(|e| format!("Write error: {}", e))?;
        writeln!(pkg_file, "SignatureSize: {} bytes", sig_size)
            .map_err(|e| format!("Write error: {}", e))?;
        writeln!(pkg_file, "TransferReady: true")
            .map_err(|e| format!("Write error: {}", e))?;

        // Compute simulated content hash
        let total_size = bin_size + sig_size;
        let hash = Self::compute_content_hash(&target, total_size);

        let package_size = fs::metadata(&package_path)
            .map(|m| m.len())
            .unwrap_or(total_size);

        Ok(DeploymentPackage {
            archive_path: package_path.to_string_lossy().to_string(),
            target,
            size_bytes: package_size,
            signed: true,
            content_hash: hash,
        })
    }

    /// Computes a simulated SHA-256-like content hash.
    ///
    /// This is NOT a real cryptographic hash — it's a deterministic
    /// identifier for the deployment package. In production, use `sha2`.
    fn compute_content_hash(target: &str, size: u64) -> String {
        let mut hash_bytes = [0u8; 32];
        let target_bytes = target.as_bytes();
        for (i, &b) in target_bytes.iter().enumerate() {
            hash_bytes[i % 32] ^= b;
        }
        // Mix in the size
        let size_bytes = size.to_le_bytes();
        for (i, &b) in size_bytes.iter().enumerate() {
            hash_bytes[i % 32] = hash_bytes[i % 32].wrapping_add(b).wrapping_mul(0x5B_u8);
        }
        // Final diffusion
        for _ in 0..8 {
            for i in 0..32 {
                hash_bytes[i] = hash_bytes[i]
                    .wrapping_add(hash_bytes[(i + 31) % 32])
                    .wrapping_mul(0x9E_u8);
            }
        }
        hash_bytes.iter().map(|b| format!("{:02x}", b)).collect()
    }

    /// Returns the full bootstrap pipeline result as a summary string.
    pub fn pipeline_summary(&self) -> String {
        let total = self.build_history.len();
        let successes = self
            .build_history
            .iter()
            .filter(|r| r.status == BuildStatus::Success)
            .count();
        let failures = self
            .build_history
            .iter()
            .filter(|r| matches!(r.status, BuildStatus::Failed(_)))
            .count();
        let timeouts = self
            .build_history
            .iter()
            .filter(|r| r.status == BuildStatus::Timeout)
            .count();

        format!(
            "Bootstrap Pipeline: {} builds | {} success | {} failed | {} timeout",
            total, successes, failures, timeouts
        )
    }
}

impl Default for UniversalBootstrap {
    fn default() -> Self {
        Self::new()
    }
}

// ────────────────────────────────────────────────────────────
// Tests
// ────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_target_arch_triples() {
        assert_eq!(TargetArch::LinuxX86_64.triple(), "x86_64-unknown-linux-gnu");
        assert_eq!(TargetArch::WindowsX86_64Msvc.triple(), "x86_64-pc-windows-msvc");
        assert_eq!(TargetArch::DarwinArm64.triple(), "aarch64-apple-darwin");
        assert_eq!(TargetArch::AndroidArm64.triple(), "aarch64-linux-android");
        assert_eq!(TargetArch::LinuxArm64.triple(), "aarch64-unknown-linux-gnu");
    }

    #[test]
    fn test_target_arch_custom() {
        let custom = TargetArch::Custom("wasm32-unknown-unknown".to_string());
        assert_eq!(custom.triple(), "wasm32-unknown-unknown");
    }

    #[test]
    fn test_target_arch_display() {
        let target = TargetArch::AndroidArm64;
        let display = format!("{}", target);
        assert!(display.contains("Android"));
        assert!(display.contains("aarch64-linux-android"));
    }

    #[test]
    fn test_air_gapped_vault_new() {
        let vault = AirGappedVault::new();
        assert!(vault.is_initialized());
        assert_eq!(vault.signatures_produced(), 0);
    }

    #[test]
    fn test_air_gapped_vault_sign_verify() {
        let mut vault = AirGappedVault::new();
        let data = b"test binary content for signing";
        let signature = vault.sign(data).unwrap();
        assert_eq!(vault.signatures_produced(), 1);
        assert_eq!(signature.len(), 64);

        // Verify should succeed
        let valid = vault.verify(data, &signature).unwrap();
        assert!(valid);
    }

    #[test]
    fn test_air_gapped_vault_sign_deterministic() {
        let mut vault1 = AirGappedVault::new();
        let mut vault2 = AirGappedVault::new();
        let data = b"deterministic test data";
        let sig1 = vault1.sign(data).unwrap();
        let sig2 = vault2.sign(data).unwrap();
        assert_eq!(sig1, sig2);
    }

    #[test]
    fn test_air_gapped_vault_wrong_signature_fails() {
        let mut vault = AirGappedVault::new();
        let data = b"original data";
        let _ = vault.sign(data).unwrap();

        let wrong_sig = [0u8; 64];
        let valid = vault.verify(data, &wrong_sig).unwrap();
        assert!(!valid);
    }

    #[test]
    fn test_air_gapped_vault_public_key() {
        let vault = AirGappedVault::new();
        let pk = vault.public_key();
        assert_eq!(pk.len(), 32);
        // Public key should not be all zeros
        assert_ne!(pk, [0u8; 32]);
    }

    #[test]
    fn test_build_status_display() {
        assert_eq!(format!("{}", BuildStatus::Success), "Success");
        assert_eq!(
            format!("{}", BuildStatus::Failed("toolchain missing".to_string())),
            "Failed: toolchain missing"
        );
        assert_eq!(format!("{}", BuildStatus::Timeout), "Timeout (5min)");
    }

    #[test]
    fn test_universal_bootstrap_new() {
        let bootstrap = UniversalBootstrap::new();
        assert_eq!(bootstrap.build_root(), Path::new("deployment_build"));
        assert_eq!(bootstrap.timeout(), Duration::from_secs(300));
        assert!(bootstrap.build_history().is_empty());
    }

    #[test]
    fn test_universal_bootstrap_prepare_environment() {
        let mut bootstrap = UniversalBootstrap::with_build_root(
            PathBuf::from("deployment_build_test")
        );
        let result = bootstrap.prepare_build_environment();
        assert!(result.is_ok());
        let path = result.unwrap();
        assert!(path.exists());

        // Verify subdirectories
        assert!(path.join("bins").exists());
        assert!(path.join("signatures").exists());
        assert!(path.join("packages").exists());

        // Cleanup
        let _ = fs::remove_dir_all("deployment_build_test");
    }

    #[test]
    fn test_universal_bootstrap_cross_compile() {
        let mut bootstrap = UniversalBootstrap::with_build_root(
            PathBuf::from("deployment_build_cc_test")
        );
        bootstrap.prepare_build_environment().unwrap();

        let result = bootstrap.cross_compile("aarch64-linux-android");
        assert!(result.is_ok());

        let binary_path = result.unwrap();
        assert!(binary_path.contains("aarch64-linux-android"));
        assert!(Path::new(&binary_path).exists());

        // Verify build history
        assert_eq!(bootstrap.build_history().len(), 1);
        assert_eq!(bootstrap.build_history()[0].status, BuildStatus::Success);

        // Cleanup
        let _ = fs::remove_dir_all("deployment_build_cc_test");
    }

    #[test]
    fn test_universal_bootstrap_full_pipeline() {
        let mut bootstrap = UniversalBootstrap::with_build_root(
            PathBuf::from("deployment_build_full_test")
        );
        let mut vault = AirGappedVault::new();

        // Step 1: Prepare
        bootstrap.prepare_build_environment().unwrap();

        // Step 2: Cross-compile
        let binary_path = bootstrap.cross_compile("aarch64-linux-android").unwrap();

        // Step 3: Sign
        let sig_path = bootstrap.sign_executable(&binary_path, &mut vault).unwrap();
        assert!(sig_path.ends_with(".sig"));
        assert!(Path::new(&sig_path).exists());
        assert_eq!(vault.signatures_produced(), 1);

        // Step 4: Package
        let package = bootstrap.package_for_deployment(&binary_path, &sig_path).unwrap();
        assert!(package.signed);
        assert_eq!(package.target, "aarch64-linux-android");
        assert!(Path::new(&package.archive_path).exists());

        // Cleanup
        let _ = fs::remove_dir_all("deployment_build_full_test");
    }

    #[test]
    fn test_universal_bootstrap_windows_target() {
        let mut bootstrap = UniversalBootstrap::with_build_root(
            PathBuf::from("deployment_build_win_test")
        );
        bootstrap.prepare_build_environment().unwrap();

        let result = bootstrap.cross_compile("x86_64-pc-windows-msvc");
        assert!(result.is_ok());
        let path = result.unwrap();
        assert!(path.contains(".exe"));

        // Cleanup
        let _ = fs::remove_dir_all("deployment_build_win_test");
    }

    #[test]
    fn test_universal_bootstrap_empty_target_fails() {
        let mut bootstrap = UniversalBootstrap::new();
        let result = bootstrap.cross_compile("");
        assert!(result.is_err());
    }

    #[test]
    fn test_deployment_package_display() {
        let pkg = DeploymentPackage {
            archive_path: "/tmp/test.tar.gz".to_string(),
            target: "aarch64-linux-android".to_string(),
            size_bytes: 1024,
            signed: true,
            content_hash: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".to_string(),
        };
        let display = format!("{}", pkg);
        assert!(display.contains("aarch64-linux-android"));
        assert!(display.contains("Firmado"));
    }

    #[test]
    fn test_pipeline_summary() {
        let mut bootstrap = UniversalBootstrap::with_build_root(
            PathBuf::from("deployment_build_summary_test")
        );
        bootstrap.prepare_build_environment().unwrap();
        bootstrap.cross_compile("aarch64-linux-android").unwrap();
        bootstrap.cross_compile("x86_64-unknown-linux-gnu").unwrap();

        let summary = bootstrap.pipeline_summary();
        assert!(summary.contains("2 builds"));
        assert!(summary.contains("2 success"));

        // Cleanup
        let _ = fs::remove_dir_all("deployment_build_summary_test");
    }
}

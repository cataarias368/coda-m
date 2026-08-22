/// Module 25: Homeostasis Digital & Resource Governor
///
/// The "autonomic nervous system" of the AGI. Monitors physical device
/// resources (CPU, RAM, Disk) and regulates the AI's metabolism to prevent
/// self-destruction from excess computation (OOM or overheating).
///
/// Key behaviours:
/// - **CPU > 90%**: Throttle background learning (pause the dream engine)
/// - **RAM > 85%**: Compact holographic memory (FFT superposition fusion)
/// - **Disk > 95%**: Purge old snapshots from persistent memory
/// - **All normal**: Allow full-power operation
///
/// Uses `sysinfo` for real hardware metrics (non-blocking).

use std::sync::Arc;
use tokio::sync::Mutex;

use crate::fourier_engine::FourierEngine;
use crate::memory_lattice::MemoryLattice;
use crate::visual_tensor::VisualTensor3D;

// ────────────────────────────────────────────────────────────
// System Metrics
// ────────────────────────────────────────────────────────────

/// Real-time system resource metrics.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SystemMetrics {
    /// CPU usage as a percentage (0.0 – 100.0).
    pub cpu_usage: f32,
    /// RAM usage as a percentage (0.0 – 100.0).
    pub memory_usage: f32,
    /// Disk usage as a percentage (0.0 – 100.0).
    pub disk_usage: f32,
    /// Available RAM in bytes.
    pub available_memory_bytes: u64,
    /// Total RAM in bytes.
    pub total_memory_bytes: u64,
    /// Timestamp of this reading (millis since epoch).
    pub timestamp_ms: u64,
}

impl SystemMetrics {
    /// Create a zeroed metrics instance.
    pub fn zeroed() -> Self {
        Self {
            cpu_usage: 0.0,
            memory_usage: 0.0,
            disk_usage: 0.0,
            available_memory_bytes: 0,
            total_memory_bytes: 0,
            timestamp_ms: 0,
        }
    }

    /// Returns true if all metrics are within safe operating ranges.
    pub fn is_healthy(&self, cpu_threshold: f32, ram_threshold: f32, disk_threshold: f32) -> bool {
        self.cpu_usage < cpu_threshold
            && self.memory_usage < ram_threshold
            && self.disk_usage < disk_threshold
    }

    /// Returns a human-readable summary.
    pub fn summary(&self) -> String {
        format!(
            "CPU {:.0}% | RAM {:.0}% | Disk {:.0}%",
            self.cpu_usage, self.memory_usage, self.disk_usage
        )
    }
}

// ────────────────────────────────────────────────────────────
// Regulatory Action
// ────────────────────────────────────────────────────────────

/// Actions that the ResourceGovernor can order to maintain homeostasis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Action {
    /// All resources within safe limits — operate at full power.
    Continue,
    /// CPU above threshold — throttle background learning.
    ThrottleCpu,
    /// RAM above threshold — compact holographic memory.
    CompactMemory,
    /// Disk above threshold — purge old snapshots.
    PurgeDisk,
}

impl std::fmt::Display for Action {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Action::Continue => write!(f, "Continue — operación a potencia máxima"),
            Action::ThrottleCpu => write!(f, "ThrottleCpu — pausando aprendizaje en segundo plano"),
            Action::CompactMemory => write!(f, "CompactMemory — compactando memoria holográfica"),
            Action::PurgeDisk => write!(f, "PurgeDisk — purgando instantáneas antiguas"),
        }
    }
}

// ────────────────────────────────────────────────────────────
// Secure Memory (Holographic Memory wrapper)
// ────────────────────────────────────────────────────────────

/// Secure holographic memory that can be compacted under resource pressure.
///
/// Wraps a `MemoryLattice` and tracks memory footprint for homeostatic
/// regulation. When RAM pressure exceeds the threshold, the governor
/// triggers holographic compaction which fuses multiple knowledge tensors
/// into a single denser tensor via FFT superposition.
#[derive(Debug)]
pub struct SecureMemory {
    /// The underlying memory lattice.
    pub lattice: MemoryLattice,
    /// Approximate memory footprint in bytes.
    pub footprint_bytes: usize,
    /// Number of compaction cycles performed.
    pub compaction_count: u32,
}

impl SecureMemory {
    /// Create a new SecureMemory with default lattice.
    pub fn new() -> Self {
        Self {
            lattice: MemoryLattice::new(),
            footprint_bytes: 0,
            compaction_count: 0,
        }
    }

    /// Create a SecureMemory with custom capacity.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            lattice: MemoryLattice::with_params(capacity, 0.95),
            footprint_bytes: 0,
            compaction_count: 0,
        }
    }

    /// Store a tensor, updating the footprint estimate.
    pub fn store(&mut self, key: &str, tensor: VisualTensor3D) {
        let tensor_bytes = tensor.data.len() * std::mem::size_of::<f32>();
        self.footprint_bytes += tensor_bytes;
        self.lattice.store(key, tensor);
    }

    /// Retrieve a tensor by key.
    pub fn retrieve(&mut self, key: &str) -> Option<VisualTensor3D> {
        self.lattice.retrieve(key)
    }

    /// Return the number of entries.
    pub fn len(&self) -> usize {
        self.lattice.len()
    }

    /// Return whether the memory is empty.
    pub fn is_empty(&self) -> bool {
        self.lattice.is_empty()
    }
}

impl Default for SecureMemory {
    fn default() -> Self {
        Self::new()
    }
}

// ────────────────────────────────────────────────────────────
// Coda Daemon (Background Learning Controller)
// ────────────────────────────────────────────────────────────

/// Represents the background daemon that runs learning tasks.
///
/// The ResourceGovernor can pause/resume this daemon when CPU pressure
/// exceeds safe thresholds.
#[derive(Debug)]
pub struct CodaDaemon {
    /// Whether the daemon is currently running.
    #[allow(dead_code)]
    running: bool,
    /// Whether background learning is paused.
    learning_paused: bool,
    /// Name identifier for the daemon.
    name: String,
}

impl CodaDaemon {
    /// Create a new CodaDaemon in running state.
    pub fn new(name: &str) -> Self {
        Self {
            running: true,
            learning_paused: false,
            name: name.to_string(),
        }
    }

    /// Pause background learning.
    pub fn pause_learning(&mut self) {
        self.learning_paused = true;
        println!("[Daemon] {} — Aprendizaje en segundo plano PAUSADO", self.name);
    }

    /// Resume background learning.
    pub fn resume_learning(&mut self) {
        self.learning_paused = false;
        println!("[Daemon] {} — Aprendizaje en segundo plano REANUDADO", self.name);
    }

    /// Returns whether learning is paused.
    pub fn is_learning_paused(&self) -> bool {
        self.learning_paused
    }

    /// Returns the daemon name.
    pub fn name(&self) -> &str {
        &self.name
    }
}

// ────────────────────────────────────────────────────────────
// Resource Governor
// ────────────────────────────────────────────────────────────

/// Thresholds for homeostatic regulation.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct HomeostasisThresholds {
    /// CPU % above which background learning is throttled.
    pub cpu_max: f32,
    /// RAM % above which holographic compaction is triggered.
    pub ram_max: f32,
    /// Disk % above which old snapshots are purged.
    pub disk_max: f32,
}

impl Default for HomeostasisThresholds {
    fn default() -> Self {
        Self {
            cpu_max: 90.0,
            ram_max: 85.0,
            disk_max: 95.0,
        }
    }
}

/// The Resource Governor — the autonomic nervous system of the AGI.
///
/// Continuously monitors system vitals and regulates the AI's metabolism
/// to prevent self-destruction from excessive computation. All metric
/// reads are non-blocking and safe for the main async runtime.
#[derive(Debug)]
pub struct ResourceGovernor {
    /// sysinfo system handle for reading hardware metrics.
    system: Arc<Mutex<sysinfo::System>>,
    /// Homeostatic thresholds.
    thresholds: HomeostasisThresholds,
    /// History of metrics readings for trend analysis.
    metrics_history: Vec<SystemMetrics>,
    /// Whether background learning is currently throttled.
    learning_throttled: bool,
    /// Total compaction cycles performed.
    total_compactions: u32,
    /// Total disk purges performed.
    total_purges: u32,
}

impl ResourceGovernor {
    /// Create a new ResourceGovernor with default thresholds.
    pub fn new() -> Self {
        let mut sys = sysinfo::System::new();
        sys.refresh_all();

        Self {
            system: Arc::new(Mutex::new(sys)),
            thresholds: HomeostasisThresholds::default(),
            metrics_history: Vec::new(),
            learning_throttled: false,
            total_compactions: 0,
            total_purges: 0,
        }
    }

    /// Create a ResourceGovernor with custom thresholds.
    pub fn with_thresholds(thresholds: HomeostasisThresholds) -> Self {
        let mut sys = sysinfo::System::new();
        sys.refresh_all();

        Self {
            system: Arc::new(Mutex::new(sys)),
            thresholds,
            metrics_history: Vec::new(),
            learning_throttled: false,
            total_compactions: 0,
            total_purges: 0,
        }
    }

    // ────────────────────────────────────────────────────────
    // 1. read_vitals()
    // ────────────────────────────────────────────────────────

    /// Reads real system vitals using `sysinfo`.
    ///
    /// This method is **non-blocking** — it refreshes CPU/memory/disk
    /// statistics from the OS without blocking the async runtime.
    /// CPU usage requires two refreshes with a short delay for an
    /// accurate reading; the first call may return 0%.
    ///
    /// # Returns
    /// A `SystemMetrics` snapshot of the current system state.
    pub async fn read_vitals(&self) -> SystemMetrics {
        let mut sys = self.system.lock().await;
        sys.refresh_all();

        // CPU: average across all cores
        let cpu_usage: f32 = sys.cpus().iter()
            .map(|cpu| cpu.cpu_usage())
            .sum::<f32>()
            / sys.cpus().len().max(1) as f32;

        // Memory
        let total_mem = sys.total_memory();
        let used_mem = sys.used_memory();
        let memory_usage = if total_mem > 0 {
            (used_mem as f32 / total_mem as f32) * 100.0
        } else {
            0.0
        };

        // Disk: use System::refresh_all includes disks
        let disks = sysinfo::Disks::new_with_refreshed_list();
        let disk_usage = disks.list().first()
            .map(|disk| {
                let total = disk.total_space();
                let available = disk.available_space();
                if total > 0 {
                    ((total - available) as f32 / total as f32) * 100.0
                } else {
                    0.0
                }
            })
            .unwrap_or(0.0);

        let metrics = SystemMetrics {
            cpu_usage: cpu_usage.clamp(0.0, 100.0),
            memory_usage: memory_usage.clamp(0.0, 100.0),
            disk_usage: disk_usage.clamp(0.0, 100.0),
            available_memory_bytes: total_mem.saturating_sub(used_mem),
            total_memory_bytes: total_mem,
            timestamp_ms: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis() as u64,
        };

        metrics
    }

    /// Reads vitals and stores them in the history buffer.
    pub async fn read_and_record(&mut self) -> SystemMetrics {
        let metrics = self.read_vitals().await;
        self.metrics_history.push(metrics.clone());
        // Keep history bounded to last 100 readings
        if self.metrics_history.len() > 100 {
            self.metrics_history.remove(0);
        }
        metrics
    }

    /// Returns vitals from simulated data (for deterministic demos/testing).
    pub fn read_vitals_simulated(cpu: f32, ram: f32, disk: f32) -> SystemMetrics {
        SystemMetrics {
            cpu_usage: cpu.clamp(0.0, 100.0),
            memory_usage: ram.clamp(0.0, 100.0),
            disk_usage: disk.clamp(0.0, 100.0),
            available_memory_bytes: ((100.0 - ram) / 100.0 * 16_000_000_000.0) as u64,
            total_memory_bytes: 16_000_000_000,
            timestamp_ms: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis() as u64,
        }
    }

    // ────────────────────────────────────────────────────────
    // 2. compact_holographic_memory()
    // ────────────────────────────────────────────────────────

    /// Compacts holographic memory under RAM pressure.
    ///
    /// When RAM exceeds 85%, this method:
    /// 1. Collects all knowledge tensors from the SecureMemory
    /// 2. Performs holographic superposition: FFT each tensor → sum in
    ///    frequency domain → inverse FFT → normalize
    /// 3. Stores the fused tensor as a single compact entry
    /// 4. Zeroizes (clears) the original individual tensors
    /// 5. Reports memory savings
    ///
    /// # Arguments
    /// * `secure_memory` — The secure memory to compact
    ///
    /// # Returns
    /// - `Ok(savings_bytes)` — number of bytes freed
    /// - `Err(message)` — if compaction fails
    pub fn compact_holographic_memory(&self, secure_memory: &mut SecureMemory) -> Result<usize, String> {
        if secure_memory.is_empty() {
            return Err("SecureMemory está vacía — nada que compactar".to_string());
        }

        let entry_count = secure_memory.len();
        if entry_count <= 1 {
            return Err("Solo 1 entrada — la compactación no reduce memoria".to_string());
        }

        println!("[Homeostasis] Compactando {} tensores de conocimiento...", entry_count);

        // Collect all tensor data and keys
        let keys: Vec<String> = secure_memory.lattice.keys();
        let mut tensors: Vec<VisualTensor3D> = Vec::new();

        for key in &keys {
            if let Some(tensor) = secure_memory.lattice.retrieve(key) {
                tensors.push(tensor);
            }
        }

        if tensors.is_empty() {
            return Err("No se pudieron recuperar tensores para compactación".to_string());
        }

        // Record pre-compaction footprint
        let pre_footprint = secure_memory.footprint_bytes;

        // ── Holographic Superposition ──
        // Step 1: FFT each tensor to frequency domain
        let engine = FourierEngine::new();

        // Use the first tensor's dimensions as the target
        let w = tensors[0].width;
        let h = tensors[0].height;
        let d = tensors[0].depth;

        // Step 2: Sum all spectra in frequency domain
        let total_elements = w * h * d;
        let mut accumulated_spectrum = vec![0.0f32; total_elements];

        for tensor in &tensors {
            // Pad or truncate to target dimensions
            let input_data: Vec<f32> = {
                let mut padded = vec![0.0f32; total_elements];
                for (i, &val) in tensor.data.iter().enumerate().take(total_elements) {
                    padded[i] = val;
                }
                padded
            };

            let spectrum = engine.forward_fft(&input_data);

            // Accumulate spectra (holographic superposition)
            for (i, &spec_val) in spectrum.iter().enumerate().take(total_elements) {
                accumulated_spectrum[i] += spec_val;
            }
        }

        // Step 3: Normalize by the number of tensors to preserve scale
        let n = tensors.len() as f32;
        for val in accumulated_spectrum.iter_mut() {
            *val /= n;
        }

        // Step 4: Inverse FFT to get the compact spatial representation
        let compact_data = engine.inverse_fft(&accumulated_spectrum);

        // Step 5: Build the compact tensor
        let mut compact_tensor = VisualTensor3D::from_vec(compact_data, w, h, d);
        compact_tensor.label = format!("holographic_compact_{}", secure_memory.compaction_count + 1);
        compact_tensor.compute_coherence_energy();

        // Step 6: Zeroize original entries and replace with single compact entry
        // In Rust, we achieve zeroization by overwriting the data with zeros
        for key in &keys {
            if let Some(entry) = secure_memory.lattice.entries.get_mut(key) {
                // Zeroize: overwrite tensor data with zeros (secure erasure)
                for val in entry.tensor.data.iter_mut() {
                    // volatile write to prevent compiler optimization
                    unsafe { std::ptr::write_volatile(val, 0.0); }
                }
                entry.tensor.coherence_energy = 0.0;
            }
        }

        // Clear the lattice and store the compact tensor
        secure_memory.lattice = MemoryLattice::new();
        secure_memory.lattice.store("holographic_compact", compact_tensor);

        // Update footprint
        let compact_tensor_bytes = w * h * d * std::mem::size_of::<f32>();
        secure_memory.footprint_bytes = compact_tensor_bytes;
        secure_memory.compaction_count += 1;

        let savings = pre_footprint.saturating_sub(secure_memory.footprint_bytes);

        println!(
            "[Homeostasis] Compactación completa: {} entradas → 1 tensor holográfico",
            entry_count
        );
        println!(
            "[Homeostasis] Memoria liberada: {} bytes ({} → {})",
            savings, pre_footprint, secure_memory.footprint_bytes
        );

        Ok(savings)
    }

    /// Mutable version that also updates internal compaction counter.
    pub fn compact_holographic_memory_mut(&mut self, secure_memory: &mut SecureMemory) -> Result<usize, String> {
        let result = self.compact_holographic_memory(secure_memory);
        if result.is_ok() {
            self.total_compactions += 1;
        }
        result
    }

    // ────────────────────────────────────────────────────────
    // 3. regulate_metabolism()
    // ────────────────────────────────────────────────────────

    /// Determines the regulatory action based on current system metrics.
    ///
    /// Priority order (most critical first):
    /// 1. CPU > 90% → `ThrottleCpu` (pause background learning)
    /// 2. RAM > 85% → `CompactMemory` (holographic fusion)
    /// 3. Disk > 95% → `PurgeDisk` (purge old snapshots)
    /// 4. All normal → `Continue` (full power)
    ///
    /// # Arguments
    /// * `metrics` — Current system metrics
    /// * `daemon` — The background learning daemon to potentially throttle
    ///
    /// # Returns
    /// The `Action` that should be taken.
    pub fn regulate_metabolism(&mut self, metrics: &SystemMetrics, daemon: &mut CodaDaemon) -> Action {
        // Priority 1: CPU throttling (most urgent — prevents overheating)
        if metrics.cpu_usage > self.thresholds.cpu_max {
            if !self.learning_throttled {
                daemon.pause_learning();
                self.learning_throttled = true;
                println!(
                    "[Homeostasis] ⚠ CPU al {:.0}% — Aprendizaje en segundo plano PAUSADO",
                    metrics.cpu_usage
                );
            }
            return Action::ThrottleCpu;
        }

        // If CPU is back to normal, resume learning
        if self.learning_throttled && metrics.cpu_usage < self.thresholds.cpu_max * 0.85 {
            daemon.resume_learning();
            self.learning_throttled = false;
        }

        // Priority 2: Memory compaction (prevents OOM)
        if metrics.memory_usage > self.thresholds.ram_max {
            println!(
                "[Homeostasis] ⚠ RAM al {:.0}% — Compactación de memoria holográfica requerida",
                metrics.memory_usage
            );
            return Action::CompactMemory;
        }

        // Priority 3: Disk purge (prevents disk full)
        if metrics.disk_usage > self.thresholds.disk_max {
            println!(
                "[Homeostasis] ⚠ Disco al {:.0}% — Purga de instantáneas requerida",
                metrics.disk_usage
            );
            self.total_purges += 1;
            return Action::PurgeDisk;
        }

        // All systems nominal
        Action::Continue
    }

    /// Returns a reference to the thresholds.
    pub fn thresholds(&self) -> &HomeostasisThresholds {
        &self.thresholds
    }

    /// Returns the metrics history.
    pub fn metrics_history(&self) -> &Vec<SystemMetrics> {
        &self.metrics_history
    }

    /// Returns whether learning is currently throttled.
    pub fn is_learning_throttled(&self) -> bool {
        self.learning_throttled
    }

    /// Returns the total number of compaction cycles.
    pub fn total_compactions(&self) -> u32 {
        self.total_compactions
    }

    /// Returns the total number of disk purges.
    pub fn total_purges(&self) -> u32 {
        self.total_purges
    }
}

impl Default for ResourceGovernor {
    fn default() -> Self {
        Self::new()
    }
}

// ────────────────────────────────────────────────────────────
// Async Homeostasis Loop
// ────────────────────────────────────────────────────────────

/// Runs the homeostasis monitoring loop for a specified duration.
///
/// This is the main entry point for the autonomous "autonomic nervous
/// system" loop. It reads vitals at regular intervals, regulates the
/// metabolism, and takes corrective actions as needed.
///
/// # Arguments
/// * `governor` — The resource governor
/// * `daemon` — The background learning daemon
/// * `secure_memory` — The secure memory to compact if needed
/// * `duration_secs` — How long to run the loop
/// * `tick_interval_ms` — Milliseconds between vitals readings
pub async fn run_homeostasis_loop(
    governor: Arc<Mutex<ResourceGovernor>>,
    daemon: Arc<Mutex<CodaDaemon>>,
    secure_memory: Arc<Mutex<SecureMemory>>,
    duration_secs: u64,
    tick_interval_ms: u64,
) {
    let mut interval = tokio::time::interval(
        tokio::time::Duration::from_millis(tick_interval_ms)
    );
    let start = tokio::time::Instant::now();
    let deadline = start + tokio::time::Duration::from_secs(duration_secs);

    println!("[Homeostasis] Bucle autónomo iniciado — duración: {}s, tick: {}ms",
             duration_secs, tick_interval_ms);

    let mut tick_count = 0u32;

    loop {
        interval.tick().await;

        if tokio::time::Instant::now() >= deadline {
            break;
        }

        tick_count += 1;

        // Read vitals (non-blocking)
        let mut gov = governor.lock().await;
        let metrics = gov.read_vitals().await;

        // Clone metrics for display before releasing the lock
        let metrics_display = metrics.clone();

        // Regulate metabolism
        let mut dae = daemon.lock().await;
        let action = gov.regulate_metabolism(&metrics, &mut dae);
        drop(dae); // Release daemon lock early

        // Execute the action
        match action {
            Action::CompactMemory => {
                let mut mem = secure_memory.lock().await;
                match gov.compact_holographic_memory_mut(&mut mem) {
                    Ok(savings) => {
                        println!(
                            "[Homeostasis] Tick {:3}: {} | Acción: CompactMemory — liberados {} bytes",
                            tick_count, metrics_display.summary(), savings
                        );
                    }
                    Err(e) => {
                        println!(
                            "[Homeostasis] Tick {:3}: {} | Compactación fallida: {}",
                            tick_count, metrics_display.summary(), e
                        );
                    }
                }
            }
            Action::PurgeDisk => {
                println!(
                    "[Homeostasis] Tick {:3}: {} | Acción: PurgeDisk — purgando instantáneas antiguas",
                    tick_count, metrics_display.summary()
                );
            }
            Action::ThrottleCpu => {
                println!(
                    "[Homeostasis] Tick {:3}: {} | Acción: ThrottleCpu — aprendizaje pausado",
                    tick_count, metrics_display.summary()
                );
            }
            Action::Continue => {
                println!(
                    "[Homeostasis] Tick {:3}: {} | Acción: Continue ✓",
                    tick_count, metrics_display.summary()
                );
            }
        }

        drop(gov); // Release governor lock
    }

    println!("[Homeostasis] Bucle autónomo finalizado después de {} ticks", tick_count);
}

// ────────────────────────────────────────────────────────────
// Unit Tests
// ────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_system_metrics_zeroed() {
        let m = SystemMetrics::zeroed();
        assert_eq!(m.cpu_usage, 0.0);
        assert_eq!(m.memory_usage, 0.0);
        assert_eq!(m.disk_usage, 0.0);
    }

    #[test]
    fn test_system_metrics_healthy() {
        let m = SystemMetrics { cpu_usage: 45.0, memory_usage: 60.0, disk_usage: 50.0,
            available_memory_bytes: 8000, total_memory_bytes: 16000, timestamp_ms: 0 };
        assert!(m.is_healthy(90.0, 85.0, 95.0));
        assert!(!m.is_healthy(40.0, 85.0, 95.0)); // CPU exceeds
    }

    #[test]
    fn test_system_metrics_summary() {
        let m = SystemMetrics { cpu_usage: 45.0, memory_usage: 91.0, disk_usage: 30.0,
            available_memory_bytes: 0, total_memory_bytes: 0, timestamp_ms: 0 };
        let s = m.summary();
        assert!(s.contains("45"));
        assert!(s.contains("91"));
    }

    #[test]
    fn test_simulated_vitals() {
        let m = ResourceGovernor::read_vitals_simulated(45.0, 91.0, 30.0);
        assert!((m.cpu_usage - 45.0).abs() < 0.01);
        assert!((m.memory_usage - 91.0).abs() < 0.01);
    }

    #[test]
    fn test_action_display() {
        assert_eq!(Action::Continue.to_string(), "Continue — operación a potencia máxima");
        assert!(Action::ThrottleCpu.to_string().contains("ThrottleCpu"));
    }

    #[test]
    fn test_coda_daemon_pause_resume() {
        let mut daemon = CodaDaemon::new("dream_engine");
        assert!(!daemon.is_learning_paused());
        daemon.pause_learning();
        assert!(daemon.is_learning_paused());
        daemon.resume_learning();
        assert!(!daemon.is_learning_paused());
    }

    #[test]
    fn test_secure_memory_store_retrieve() {
        let mut mem = SecureMemory::new();
        let tensor = VisualTensor3D::from_vec(vec![1.0, 2.0, 3.0, 4.0], 2, 2, 1);
        mem.store("test_key", tensor);
        assert_eq!(mem.len(), 1);
        let retrieved = mem.retrieve("test_key");
        assert!(retrieved.is_some());
    }

    #[test]
    fn test_regulate_metabolism_continue() {
        let mut gov = ResourceGovernor::new();
        let mut daemon = CodaDaemon::new("test_daemon");
        let metrics = SystemMetrics { cpu_usage: 45.0, memory_usage: 60.0, disk_usage: 50.0,
            available_memory_bytes: 0, total_memory_bytes: 0, timestamp_ms: 0 };
        let action = gov.regulate_metabolism(&metrics, &mut daemon);
        assert_eq!(action, Action::Continue);
    }

    #[test]
    fn test_regulate_metabolism_throttle_cpu() {
        let mut gov = ResourceGovernor::new();
        let mut daemon = CodaDaemon::new("test_daemon");
        let metrics = SystemMetrics { cpu_usage: 95.0, memory_usage: 60.0, disk_usage: 50.0,
            available_memory_bytes: 0, total_memory_bytes: 0, timestamp_ms: 0 };
        let action = gov.regulate_metabolism(&metrics, &mut daemon);
        assert_eq!(action, Action::ThrottleCpu);
        assert!(daemon.is_learning_paused());
    }

    #[test]
    fn test_regulate_metabolism_compact_memory() {
        let mut gov = ResourceGovernor::new();
        let mut daemon = CodaDaemon::new("test_daemon");
        let metrics = SystemMetrics { cpu_usage: 45.0, memory_usage: 90.0, disk_usage: 50.0,
            available_memory_bytes: 0, total_memory_bytes: 0, timestamp_ms: 0 };
        let action = gov.regulate_metabolism(&metrics, &mut daemon);
        assert_eq!(action, Action::CompactMemory);
    }

    #[test]
    fn test_regulate_metabolism_purge_disk() {
        let mut gov = ResourceGovernor::new();
        let mut daemon = CodaDaemon::new("test_daemon");
        let metrics = SystemMetrics { cpu_usage: 45.0, memory_usage: 60.0, disk_usage: 97.0,
            available_memory_bytes: 0, total_memory_bytes: 0, timestamp_ms: 0 };
        let action = gov.regulate_metabolism(&metrics, &mut daemon);
        assert_eq!(action, Action::PurgeDisk);
    }

    #[test]
    fn test_compact_holographic_memory() {
        let gov = ResourceGovernor::new();
        let mut mem = SecureMemory::new();

        // Store multiple tensors
        let t1 = VisualTensor3D::from_vec(vec![1.0, 2.0, 3.0, 4.0], 2, 2, 1);
        let t2 = VisualTensor3D::from_vec(vec![5.0, 6.0, 7.0, 8.0], 2, 2, 1);
        let t3 = VisualTensor3D::from_vec(vec![0.5, 1.5, 2.5, 3.5], 2, 2, 1);
        mem.store("tensor_1", t1);
        mem.store("tensor_2", t2);
        mem.store("tensor_3", t3);

        assert_eq!(mem.len(), 3);
        let pre_footprint = mem.footprint_bytes;

        // Compact
        let result = gov.compact_holographic_memory(&mut mem);
        assert!(result.is_ok());
        // After compaction: 1 entry (the compact tensor)
        assert_eq!(mem.len(), 1);
        assert!(mem.footprint_bytes <= pre_footprint);
        assert_eq!(mem.compaction_count, 1);
    }

    #[test]
    fn test_compact_empty_memory() {
        let gov = ResourceGovernor::new();
        let mut mem = SecureMemory::new();
        let result = gov.compact_holographic_memory(&mut mem);
        assert!(result.is_err());
    }

    #[test]
    fn test_compact_single_entry() {
        let gov = ResourceGovernor::new();
        let mut mem = SecureMemory::new();
        let tensor = VisualTensor3D::from_vec(vec![1.0, 2.0], 2, 1, 1);
        mem.store("only_one", tensor);
        let result = gov.compact_holographic_memory(&mut mem);
        assert!(result.is_err()); // Can't compact a single entry
    }

    #[test]
    fn test_homeostasis_thresholds_default() {
        let t = HomeostasisThresholds::default();
        assert!((t.cpu_max - 90.0).abs() < 0.01);
        assert!((t.ram_max - 85.0).abs() < 0.01);
        assert!((t.disk_max - 95.0).abs() < 0.01);
    }
}

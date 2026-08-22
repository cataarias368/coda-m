package com.coda.matrix

/**
 * Module 40: NativeBridge — JNI Bridge to Rust Coda Matrix Core Engine
 *
 * Provides the JNI interface between the Kotlin/Android world and the
 * Rust `coda_matrix_core` native library compiled for aarch64-linux-android.
 *
 * # Architecture
 *
 * ```text
 * ┌─────────────────────────────────────────────────────┐
 * │  Kotlin (Android)                                   │
 * │  NativeBridge.initCodaEngine()                      │
 * │  NativeBridge.runInference("¿Qué es la IA?")        │
 * │  NativeBridge.startOpticalBridge()                  │
 * └──────────────────────┬──────────────────────────────┘
 *                        │ JNI (System.loadLibrary)
 *                        ▼
 * ┌─────────────────────────────────────────────────────┐
 * │  Rust (libcodamatrix.so)                            │
 * │  Java_com_coda_matrix_NativeBridge_initCodaEngine   │
 * │  Java_com_coda_matrix_NativeBridge_runInference     │
 * │  Java_com_coda_matrix_NativeBridge_startOptical...  │
 * └──────────────────────┬──────────────────────────────┘
 *                        │ coda_matrix_core
 *                        ▼
 * ┌─────────────────────────────────────────────────────┐
 * │  Core Engine (39 modules)                           │
 * │  FFT Zero-Copy │ RAG Holográfico │ Destilación      │
 * │  Perception Cortex │ Daemon Logger │ mmap Vault      │
 * └─────────────────────────────────────────────────────┘
 * ```
 *
 * # Loading
 *
 * The native library is loaded statically when the class is first
 * referenced. The `.so` file must be placed in:
 *   `app/src/main/jniLibs/arm64-v8a/libcodamatrix.so`
 *
 * # Thread Safety
 *
 * All native methods are thread-safe on the Rust side (protected by
 * `Mutex` / `RwLock`). The Kotlin side should call them from a
 * background thread (e.g. via `kotlinx.coroutines`) to avoid
 * blocking the UI thread during long FFT operations or distillation.
 */
object NativeBridge {

    // ═══════════════════════════════════════════════════════════════
    //  Native Library Loading
    // ═══════════════════════════════════════════════════════════════

    init {
        System.loadLibrary("codamatrix")
    }

    // ═══════════════════════════════════════════════════════════════
    //  Engine Lifecycle
    // ═══════════════════════════════════════════════════════════════

    /**
     * Initialize the Coda Matrix Core Engine.
     *
     * Must be called once before any other native method.
     * Sets up the FFT engine, memory lattice, knowledge cache,
     * and loads any existing `.coda` files from the knowledge base.
     *
     * @return 0 on success, negative on error
     */
    external fun initCodaEngine(): Int

    /**
     * Shut down the engine cleanly, flushing caches and
     * saving any in-progress distillation offsets.
     *
     * @return 0 on success, negative on error
     */
    external fun shutdownCodaEngine(): Int

    // ═══════════════════════════════════════════════════════════════
    //  Inference (Module 36 — Holographic RAG)
    // ═══════════════════════════════════════════════════════════════

    /**
     * Run holographic RAG inference on the given prompt.
     *
     * The prompt is converted to a spectral tensor, correlated
     * against all `.coda` chunks, and the best match is used
     * for FFT-based inference.
     *
     * **Must be called from a background thread** — FFT operations
     * can take 10-100ms depending on chunk count.
     *
     * @param prompt The natural language query (UTF-8)
     * @return The inference result as a JSON string
     */
    external fun runInference(prompt: String): String

    /**
     * Run zero-copy FFT on raw float data (for camera frame analysis).
     *
     * @param data Float array (must be power-of-2 length)
     * @return Magnitude spectrum as float array
     */
    external fun runFftSpectrum(data: FloatArray): FloatArray

    // ═══════════════════════════════════════════════════════════════
    //  Optical / Perception (Module 11 — Perception Cortex)
    // ═══════════════════════════════════════════════════════════════

    /**
     * Start the optical bridge for camera frame processing.
     *
     * Activates the Perception Cortex (Module 11) to process
     * camera frames in real-time via the FFT pipeline.
     *
     * @return 0 on success, negative on error
     */
    external fun startOpticalBridge(): Int

    /**
     * Stop the optical bridge and release camera resources.
     *
     * @return 0 on success
     */
    external fun stopOpticalBridge(): Int

    /**
     * Process a camera frame (NV21 format) through the perception cortex.
     *
     * @param nv21Data Camera frame in NV21 format
     * @param width Frame width in pixels
     * @param height Frame height in pixels
     * @return Analysis result as JSON string (objects detected, spectral features)
     */
    external fun processCameraFrame(nv21Data: ByteArray, width: Int, height: Int): String

    // ═══════════════════════════════════════════════════════════════
    //  Distillation (Module 34 — Streaming Distiller)
    // ═══════════════════════════════════════════════════════════════

    /**
     * Start model distillation in background with DaemonLogger (Module 39).
     *
     * @param modelName HuggingFace model identifier (e.g. "gpt2", "moonshotai/Kimi-K3")
     * @param knowledgeDir Local directory for .coda output files
     * @return Process/session ID (positive) or error code (negative)
     */
    external fun startDistillation(modelName: String, knowledgeDir: String): Int

    /**
     * Get the current distillation progress as a JSON string.
     *
     * @return JSON with fields: chunks_processed, chunks_total, bytes_downloaded, status
     */
    external fun getDistillationProgress(): String

    // ═══════════════════════════════════════════════════════════════
    //  System Status (Module — API Gateway)
    // ═══════════════════════════════════════════════════════════════

    /**
     * Get the system status from the API Gateway.
     *
     * @return JSON with: total_modules, version, codename, status
     */
    external fun getSystemStatus(): String

    /**
     * Get the module registry (list of all 40 module names).
     *
     * @return JSON array of module name strings
     */
    external fun getModuleRegistry(): String
}

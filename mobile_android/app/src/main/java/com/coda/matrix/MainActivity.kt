package com.coda.matrix

import android.os.Bundle
import android.widget.Button
import android.widget.TextView
import android.widget.ScrollView
import androidx.appcompat.app.AppCompatActivity
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * Module 40: MainActivity — Coda Matrix Visual AI Android Entry Point
 *
 * The main activity that initializes the Rust core engine and
 * provides the holographic AI interface on mobile.
 *
 * # Lifecycle
 *
 * 1. `onCreate` → Initialize Rust engine via `NativeBridge.initCodaEngine()`
 * 2. User taps "Infer" → `NativeBridge.runInference(prompt)` on IO thread
 * 3. User taps "Scan" → `NativeBridge.startOpticalBridge()` for camera
 * 4. `onDestroy` → `NativeBridge.shutdownCodaEngine()` for clean exit
 *
 * # Thread Safety
 *
 * All JNI calls are dispatched to `Dispatchers.IO` to avoid blocking
 * the main (UI) thread. Results are posted back to `Dispatchers.Main`.
 */
class MainActivity : AppCompatActivity() {

    private val scope = CoroutineScope(Dispatchers.Main)
    private var engineInitialized = false

    // ═══════════════════════════════════════════════════════════════
    //  UI Elements
    // ═══════════════════════════════════════════════════════════════

    private lateinit var statusText: TextView
    private lateinit var outputText: TextView
    private lateinit var outputScroll: ScrollView
    private lateinit var promptInput: TextView
    private lateinit var btnInfer: Button
    private lateinit var btnScan: Button
    private lateinit var btnStatus: Button

    // ═══════════════════════════════════════════════════════════════
    //  Lifecycle
    // ═══════════════════════════════════════════════════════════════

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        // Bind UI elements
        statusText = findViewById(R.id.statusText)
        outputText = findViewById(R.id.outputText)
        outputScroll = findViewById(R.id.outputScroll)
        promptInput = findViewById(R.id.promptInput)
        btnInfer = findViewById(R.id.btnInfer)
        btnScan = findViewById(R.id.btnScan)
        btnStatus = findViewById(R.id.btnStatus)

        // Initialize the Rust engine on a background thread
        scope.launch {
            val result = withContext(Dispatchers.IO) {
                NativeBridge.initCodaEngine()
            }
            engineInitialized = (result == 0)
            statusText.text = if (engineInitialized) {
                "◈ Coda Matrix v0.40.0 — Engine OK (40 módulos)"
            } else {
                "✗ Error inicializando engine (código: $result)"
            }
        }

        // ═══ Button Handlers ═══

        btnInfer.setOnClickListener {
            if (!engineInitialized) {
                outputText.text = "Engine no inicializado."
                return@setOnClickListener
            }
            val prompt = promptInput.text.toString().ifBlank { "¿Qué es la inteligencia artificial?" }
            scope.launch {
                outputText.text = "Procesando: \"$prompt\"..."
                val result = withContext(Dispatchers.IO) {
                    NativeBridge.runInference(prompt)
                }
                outputText.text = result
                outputScroll.post { outputScroll.fullScroll(ScrollView.FOCUS_DOWN) }
            }
        }

        btnScan.setOnClickListener {
            if (!engineInitialized) {
                outputText.text = "Engine no inicializado."
                return@setOnClickListener
            }
            scope.launch {
                val result = withContext(Dispatchers.IO) {
                    NativeBridge.startOpticalBridge()
                }
                outputText.text = if (result == 0) {
                    "◈ Optical Bridge activo — Perception Cortex (Mód. 11) escaneando..."
                } else {
                    "✗ Error activando Optical Bridge (código: $result)"
                }
            }
        }

        btnStatus.setOnClickListener {
            scope.launch {
                val status = withContext(Dispatchers.IO) {
                    NativeBridge.getSystemStatus()
                }
                outputText.text = status
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        if (engineInitialized) {
            scope.launch {
                withContext(Dispatchers.IO) {
                    NativeBridge.shutdownCodaEngine()
                }
            }
        }
    }
}

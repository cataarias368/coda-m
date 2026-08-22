package com.coda.matrix

import android.os.Bundle
import android.view.WindowManager
import androidx.appcompat.app.AppCompatActivity

/**
 * Module 40: DRMActivity — Anti-Capture / DRM Protection
 *
 * Applies `FLAG_SECURE` to the window to prevent screenshots,
 * screen recording, and content mirroring on external displays.
 *
 * This is the mobile counterpart of Module 2 (DRM Studio) —
 * when the user is viewing proprietary distilled model content
 * or holographic inference results that should not be captured.
 *
 * # Usage
 *
 * ```kotlin
 * // Launch with DRM protection
 * val intent = Intent(this, DRMActivity::class.java)
 * intent.putExtra("content", inferenceResult)
 * startActivity(intent)
 * ```
 *
 * # How It Works
 *
 * `FLAG_SECURE` tells the system compositor (SurfaceFlinger) to
 * treat this window's content as secure. On most devices:
 * - Screenshots return a black rectangle
 * - Screen recording shows a black rectangle
 * - External display mirroring is blocked
 *
 * **Note**: This is a software-level DRM. Rooted devices or
 * custom ROMs may bypass it. For stronger protection, combine
 * with Module 2's holographic codec (content is meaningless
 * without the spectral decoder).
 */
class DRMActivity : AppCompatActivity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        // ═══ FLAG_SECURE — Prevent screen capture ═══
        window.setFlags(
            WindowManager.LayoutParams.FLAG_SECURE,
            WindowManager.LayoutParams.FLAG_SECURE
        )

        // The content to display (passed from MainActivity)
        val content = intent.getStringExtra("content") ?: "Contenido protegido por DRM"

        // Simple protected display
        val textView = android.widget.TextView(this).apply {
            text = content
            textSize = 16f
            setPadding(32, 32, 32, 32)
        }
        setContentView(textView)
    }

    override fun onResume() {
        super.onResume()
        // Re-apply FLAG_SECURE in case it was cleared
        window.setFlags(
            WindowManager.LayoutParams.FLAG_SECURE,
            WindowManager.LayoutParams.FLAG_SECURE
        )
    }
}

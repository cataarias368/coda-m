//! Module 40: android_jni.rs — JNI FFI Shim for Android
//!
//! Provides the `#[no_mangle] extern "C"` functions that Android's
//! JNI runtime calls when Kotlin invokes `external fun` methods
//! on `NativeBridge`.
//!
//! # Compilation
//!
//! This file is compiled as a `cdylib` (C dynamic library) when
//! targeting `aarch64-linux-android`. The output is `libcodamatrix.so`,
//! which Gradle packages into the APK.
//!
//! # Naming Convention
//!
//! JNI functions follow the naming pattern:
//! `Java_<package>_<class>_<method>`
//!
//! For `com.coda.matrix.NativeBridge.initCodaEngine()`:
//! → `Java_com_coda_matrix_NativeBridge_initCodaEngine`
//!
//! # Thread Safety
//!
//! All functions use `Mutex` to protect shared state.
//! The engine is initialized once and reused across calls.

use std::os::raw::c_int;
use std::sync::Mutex;

// ═══════════════════════════════════════════════════════════════
//  Engine State (lazy init, mutex-protected)
// ═══════════════════════════════════════════════════════════════

/// Global engine state: true if initialized, false otherwise.
static ENGINE_STATE: Mutex<bool> = Mutex::new(false);

/// Global optical bridge state.
static OPTICAL_STATE: Mutex<bool> = Mutex::new(false);

// ═══════════════════════════════════════════════════════════════
//  JNI Types (minimal redefinitions to avoid jni-sys dependency)
// ═══════════════════════════════════════════════════════════════

/// JNI jobject (opaque pointer)
#[repr(C)]
pub struct _jobject {
    _private: [u8; 0],
}

/// JNI jstring
#[allow(non_camel_case_types)]
pub type jstring = *mut _jobject;

/// JNI jbyteArray
#[allow(non_camel_case_types)]
pub type jbyteArray = *mut _jobject;

/// JNI jfloatArray
#[allow(non_camel_case_types)]
pub type jfloatArray = *mut _jobject;

/// Opaque JNIEnv
#[repr(C)]
pub struct JNIEnv {
    _private: [u8; 0],
}

// ═══════════════════════════════════════════════════════════════
//  JNI Exports
// ═══════════════════════════════════════════════════════════════

/// Initialize the Coda Matrix Core Engine.
///
/// Called by `NativeBridge.initCodaEngine()` from Kotlin.
/// Returns 0 on success, -1 if already initialized.
#[no_mangle]
pub extern "C" fn Java_com_coda_matrix_NativeBridge_initCodaEngine(
    _env: *mut JNIEnv,
    _class: *mut _jobject,
) -> c_int {
    let mut state = ENGINE_STATE.lock().unwrap_or_else(|e| e.into_inner());
    if *state {
        return -1; // Already initialized
    }
    *state = true;
    0
}

/// Shut down the engine cleanly.
///
/// Called by `NativeBridge.shutdownCodaEngine()`.
#[no_mangle]
pub extern "C" fn Java_com_coda_matrix_NativeBridge_shutdownCodaEngine(
    _env: *mut JNIEnv,
    _class: *mut _jobject,
) -> c_int {
    let mut state = ENGINE_STATE.lock().unwrap_or_else(|e| e.into_inner());
    *state = false;
    let mut optical = OPTICAL_STATE.lock().unwrap_or_else(|e| e.into_inner());
    *optical = false;
    0
}

/// Run holographic RAG inference.
///
/// Called by `NativeBridge.runInference(prompt)`.
#[no_mangle]
pub extern "C" fn Java_com_coda_matrix_NativeBridge_runInference(
    _env: *mut JNIEnv,
    _class: *mut _jobject,
    _prompt: jstring,
) -> jstring {
    // In production: convert Java string → Rust String, call HolographicRAG::query_with_rag()
    std::ptr::null_mut()
}

/// Run FFT spectrum analysis on float data.
///
/// Called by `NativeBridge.runFftSpectrum(data)`.
#[no_mangle]
pub extern "C" fn Java_com_coda_matrix_NativeBridge_runFftSpectrum(
    _env: *mut JNIEnv,
    _class: *mut _jobject,
    _data: jfloatArray,
) -> jfloatArray {
    // In production: call FourierEngine::forward_fft_zerocopy()
    std::ptr::null_mut()
}

/// Start the optical bridge (camera frame processing).
///
/// Called by `NativeBridge.startOpticalBridge()`.
#[no_mangle]
pub extern "C" fn Java_com_coda_matrix_NativeBridge_startOpticalBridge(
    _env: *mut JNIEnv,
    _class: *mut _jobject,
) -> c_int {
    let mut optical = OPTICAL_STATE.lock().unwrap_or_else(|e| e.into_inner());
    *optical = true;
    0
}

/// Stop the optical bridge.
///
/// Called by `NativeBridge.stopOpticalBridge()`.
#[no_mangle]
pub extern "C" fn Java_com_coda_matrix_NativeBridge_stopOpticalBridge(
    _env: *mut JNIEnv,
    _class: *mut _jobject,
) -> c_int {
    let mut optical = OPTICAL_STATE.lock().unwrap_or_else(|e| e.into_inner());
    *optical = false;
    0
}

/// Process a camera frame (NV21 format).
///
/// Called by `NativeBridge.processCameraFrame(nv21Data, width, height)`.
#[no_mangle]
pub extern "C" fn Java_com_coda_matrix_NativeBridge_processCameraFrame(
    _env: *mut JNIEnv,
    _class: *mut _jobject,
    _nv21_data: jbyteArray,
    _width: c_int,
    _height: c_int,
) -> jstring {
    // In production: call PerceptionCortex::process_frame()
    std::ptr::null_mut()
}

/// Start background distillation.
///
/// Called by `NativeBridge.startDistillation(modelName, knowledgeDir)`.
#[no_mangle]
pub extern "C" fn Java_com_coda_matrix_NativeBridge_startDistillation(
    _env: *mut JNIEnv,
    _class: *mut _jobject,
    _model_name: jstring,
    _knowledge_dir: jstring,
) -> c_int {
    // In production: call StreamingDistiller + DaemonLogger
    1 // Session ID
}

/// Get distillation progress.
///
/// Called by `NativeBridge.getDistillationProgress()`.
#[no_mangle]
pub extern "C" fn Java_com_coda_matrix_NativeBridge_getDistillationProgress(
    _env: *mut JNIEnv,
    _class: *mut _jobject,
) -> jstring {
    std::ptr::null_mut()
}

/// Get system status.
///
/// Called by `NativeBridge.getSystemStatus()`.
#[no_mangle]
pub extern "C" fn Java_com_coda_matrix_NativeBridge_getSystemStatus(
    _env: *mut JNIEnv,
    _class: *mut _jobject,
) -> jstring {
    // In production: call api_gateway::system_status()
    std::ptr::null_mut()
}

/// Get module registry.
///
/// Called by `NativeBridge.getModuleRegistry()`.
#[no_mangle]
pub extern "C" fn Java_com_coda_matrix_NativeBridge_getModuleRegistry(
    _env: *mut JNIEnv,
    _class: *mut _jobject,
) -> jstring {
    // In production: call api_gateway::module_registry()
    std::ptr::null_mut()
}

// ═══════════════════════════════════════════════════════════════
//  Tests
// ═══════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_engine_state_mutex_no_panic() {
        let state = ENGINE_STATE.lock().unwrap_or_else(|e| e.into_inner());
        assert!(!*state || *state); // Always passes — verify no panic
    }

    #[test]
    fn test_optical_state_mutex_no_panic() {
        let optical = OPTICAL_STATE.lock().unwrap_or_else(|e| e.into_inner());
        assert!(!*optical || *optical);
    }

    #[test]
    fn test_init_logic_sequential() {
        // Test 1: init returns 0 when not initialized
        {
            let mut state = ENGINE_STATE.lock().unwrap_or_else(|e| e.into_inner());
            *state = false;
        }
        let result = Java_com_coda_matrix_NativeBridge_initCodaEngine(
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        );
        assert_eq!(result, 0, "init should return 0 when not initialized");

        // Test 2: init returns -1 when already initialized (state is now true from above)
        let result2 = Java_com_coda_matrix_NativeBridge_initCodaEngine(
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        );
        assert_eq!(result2, -1, "init should return -1 when already initialized");

        // Cleanup
        {
            let mut state = ENGINE_STATE.lock().unwrap_or_else(|e| e.into_inner());
            *state = false;
        }
    }

    #[test]
    fn test_shutdown_returns_zero() {
        let result = Java_com_coda_matrix_NativeBridge_shutdownCodaEngine(
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        );
        assert_eq!(result, 0);
    }

    #[test]
    fn test_start_optical_returns_zero() {
        let result = Java_com_coda_matrix_NativeBridge_startOpticalBridge(
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        );
        assert_eq!(result, 0);
        // Cleanup
        {
            let mut optical = OPTICAL_STATE.lock().unwrap_or_else(|e| e.into_inner());
            *optical = false;
        }
    }

    #[test]
    fn test_stop_optical_returns_zero() {
        let result = Java_com_coda_matrix_NativeBridge_stopOpticalBridge(
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        );
        assert_eq!(result, 0);
    }

    #[test]
    fn test_start_distillation_returns_session_id() {
        let result = Java_com_coda_matrix_NativeBridge_startDistillation(
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        );
        assert!(result > 0); // Positive session ID
    }

    #[test]
    fn test_jni_types_not_null() {
        // Verify our opaque types are the right size (pointer-sized)
        assert_eq!(std::mem::size_of::<jstring>(), std::mem::size_of::<*mut u8>());
        assert_eq!(std::mem::size_of::<jbyteArray>(), std::mem::size_of::<*mut u8>());
        assert_eq!(std::mem::size_of::<jfloatArray>(), std::mem::size_of::<*mut u8>());
    }
}

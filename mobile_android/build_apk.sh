#!/usr/bin/env bash
# ═══════════════════════════════════════════════════════════════════
# Module 40: build_apk.sh — Build Coda Matrix APK with Rust JNI
# ═══════════════════════════════════════════════════════════════════
#
# This script:
#   1. Takes the Rust binary compiled by Module 26 (Bootstrap Compiler)
#      from deployment_build/bins/aarch64-linux-android/
#   2. Renames it to libcodamatrix.so (Android JNI naming convention)
#   3. Places it in app/src/main/jniLibs/arm64-v8a/ for Gradle
#   4. Runs the Gradle build to produce the APK
#
# Prerequisites:
#   - Android SDK (ANDROID_HOME set)
#   - Rust cross-compiler for aarch64-linux-android (Module 26)
#   - The core engine compiled and ready
#
# Usage:
#   ./build_apk.sh           # Debug build
#   ./build_apk.sh release   # Release build (minified, signed)
#
# ═══════════════════════════════════════════════════════════════════

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
CORE_ENGINE_DIR="$REPO_ROOT/core_engine"
MOBILE_DIR="$REPO_ROOT/mobile_android"
JNI_DIR="$MOBILE_DIR/app/src/main/jniLibs/arm64-v8a"

# Rust binary source (compiled by Module 26 Bootstrap Compiler)
DEPLOYMENT_BIN="$REPO_ROOT/deployment_build/bins/aarch64-linux-android/coda_matrix_core_engine"

# Target .so name (Android JNI convention: lib<name>.so)
JNI_LIB_NAME="libcodamatrix.so"

# Build variant
VARIANT="${1:-debug}"

echo "╔══════════════════════════════════════════════════════════════╗"
echo "║  Coda Matrix — APK Build Script (Module 40)                 ║"
echo "╚══════════════════════════════════════════════════════════════╝"
echo ""

# ─── Step 1: Compile Rust for aarch64-linux-android ───────────────
echo "[1/5] Compilando Rust core engine para aarch64-linux-android..."

if command -v rustup &>/dev/null; then
    # Check if target is installed
    if ! rustup target list | grep -q "aarch64-linux-android (installed)"; then
        echo "[1/5] Instalando target aarch64-linux-android..."
        rustup target add aarch64-linux-android
    fi
fi

# Try to cross-compile the Rust library as a cdylib
echo "[1/5] Cross-compiling coda_matrix_core..."
(cd "$CORE_ENGINE_DIR" && cargo build --release --target aarch64-linux-android) || {
    echo ""
    echo "⚠ No se pudo compilar para aarch64-linux-android."
    echo "  Intentando usar binario precompilado del Módulo 26..."
}

# ─── Step 2: Locate the Rust .so binary ───────────────────────────
echo "[2/5] Buscando binario Rust compilado..."

SO_SOURCE=""

# Option A: From cargo build output
CARGO_SO="$CORE_ENGINE_DIR/target/aarch64-linux-android/release/libcoda_matrix_core.so"
if [[ -f "$CARGO_SO" ]]; then
    SO_SOURCE="$CARGO_SO"
    echo "[2/5] Encontrado en: $CARGO_SO"
fi

# Option B: From Module 26 deployment build
if [[ -z "$SO_SOURCE" ]] && [[ -f "$DEPLOYMENT_BIN" ]]; then
    SO_SOURCE="$DEPLOYMENT_BIN"
    echo "[2/5] Encontrado en deployment_build (Módulo 26): $DEPLOYMENT_BIN"
fi

# Option C: From cargo cdylib with different name
CARGO_SO_ALT="$CORE_ENGINE_DIR/target/aarch64-linux-android/release/libcodamatrix.so"
if [[ -z "$SO_SOURCE" ]] && [[ -f "$CARGO_SO_ALT" ]]; then
    SO_SOURCE="$CARGO_SO_ALT"
    echo "[2/5] Encontrado en: $CARGO_SO_ALT"
fi

if [[ -z "$SO_SOURCE" ]]; then
    echo ""
    echo "✗ No se encontró el binario Rust para ARM64."
    echo "  Compila primero con:"
    echo "    cd core_engine && cargo build --release --target aarch64-linux-android"
    echo "  O usa el Módulo 26 (Bootstrap Compiler) para generar el binario."
    exit 1
fi

# ─── Step 3: Copy and rename to JNI convention ───────────────────
echo "[3/5] Copiando a JNI directory..."

mkdir -p "$JNI_DIR"
cp "$SO_SOURCE" "$JNI_DIR/$JNI_LIB_NAME"

SO_SIZE=$(stat -f%z "$JNI_DIR/$JNI_LIB_NAME" 2>/dev/null || stat -c%s "$JNI_DIR/$JNI_LIB_NAME" 2>/dev/null || echo "?")
SO_SIZE_MB=$((SO_SIZE / 1024 / 1024))

echo "[3/5] Copiado: $JNI_DIR/$JNI_LIB_NAME ($SO_SIZE_MB MB)"

# ─── Step 4: Verify NDK/SDK ──────────────────────────────────────
echo "[4/5] Verificando Android SDK..."

if [[ -z "${ANDROID_HOME:-}" ]]; then
    if [[ -d "$HOME/Android/Sdk" ]]; then
        export ANDROID_HOME="$HOME/Android/Sdk"
    elif [[ -d "$HOME/Library/Android/sdk" ]]; then
        export ANDROID_HOME="$HOME/Library/Android/sdk"  # macOS
    else
        echo "⚠ ANDROID_HOME no está configurado."
        echo "  Instala Android SDK y configura ANDROID_HOME."
        echo "  Continuando de todas formas..."
    fi
fi

if [[ -n "${ANDROID_HOME:-}" ]]; then
    echo "[4/5] ANDROID_HOME=$ANDROID_HOME"
fi

# ─── Step 5: Build APK with Gradle ────────────────────────────────
echo "[5/5] Construyendo APK con Gradle..."

cd "$MOBILE_DIR"

# Check for gradlew
if [[ ! -f "gradlew" ]]; then
    echo "[5/5] Generando Gradle wrapper..."
    if command -v gradle &>/dev/null; then
        gradle wrapper --gradle-version=8.5
    else
        echo "✗ Gradle no encontrado. Instala Gradle o usa Android Studio."
        exit 1
    fi
fi

chmod +x gradlew

if [[ "$VARIANT" == "release" ]]; then
    echo "[5/5] Building RELEASE APK..."
    ./gradlew assembleRelease
    APK_PATH="$MOBILE_DIR/app/build/outputs/apk/release/app-release.apk"
else
    echo "[5/5] Building DEBUG APK..."
    ./gradlew assembleDebug
    APK_PATH="$MOBILE_DIR/app/build/outputs/apk/debug/app-debug.apk"
fi

# ─── Result ───────────────────────────────────────────────────────
echo ""
if [[ -f "$APK_PATH" ]]; then
    APK_SIZE=$(stat -f%z "$APK_PATH" 2>/dev/null || stat -c%s "$APK_PATH" 2>/dev/null || echo "?")
    APK_SIZE_MB=$((APK_SIZE / 1024 / 1024))
    echo "╔══════════════════════════════════════════════════════════════╗"
    echo "║  ✓ APK GENERADO EXITOSAMENTE                                ║"
    echo "╠══════════════════════════════════════════════════════════════╣"
    echo "║  Archivo: $APK_PATH"
    echo "║  Tamaño:  $APK_SIZE_MB MB"
    echo "║  Variante: $VARIANT"
    echo "║  ABI:      arm64-v8a (aarch64)"
    echo "║  Rust .so: $JNI_LIB_NAME ($SO_SIZE_MB MB)"
    echo "╚══════════════════════════════════════════════════════════════╝"
    echo ""
    echo "  Para instalar en un dispositivo conectado:"
    echo "    adb install -r $APK_PATH"
else
    echo "⚠ Gradle build completado pero no se encontró el APK."
    echo "  Verifica los logs de Gradle arriba."
fi

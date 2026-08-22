# ═══════════════════════════════════════════════════════════════════════
#  build_portable_exe.ps1
#  Coda Matrix Visual AI — Portable Executable Build Script (Module 41)
#
#  Compiles the Rust engine in release mode with maximum optimizations,
#  applies UPX compression (if available), and creates a portable
#  distribution folder ready for deployment on USB or download.
#
#  Usage:
#    .\build_portable_exe.ps1
#    .\build_portable_exe.ps1 -SkipUpx
#    .\build_portable_exe.ps1 -Target x86_64-pc-windows-msvc
#
#  The release profile in Cargo.toml is configured as:
#    opt-level = 3        (maximum performance)
#    lto = true           (link-time optimization across all crates)
#    codegen-units = 1    (best optimization, slower build)
#    panic = "abort"      (smaller binary, no unwind tables)
#    strip = true         (remove debug symbols — anti-reverse-engineering)
# ═══════════════════════════════════════════════════════════════════════

param(
    [switch]$SkipUpx = $false,
    [string]$Target = "x86_64-pc-windows-msvc",
    [string]$OutputDir = "Coda_Matrix_Portable",
    [string]$ProjectDir = "."
)

$ErrorActionPreference = "Stop"

Write-Host ""
Write-Host "╔══════════════════════════════════════════════════════════════╗"
Write-Host "║  Coda Matrix Visual AI — Portable Build Script              ║"
Write-Host "║  Module 41: Ejecutable Portátil & Disco RAM USB             ║"
Write-Host "╚══════════════════════════════════════════════════════════════╝"
Write-Host ""

# ── Step 1: Clean previous build artifacts ──────────────────────────────
Write-Host "[Build] Limpiando artefactos anteriores..."
Set-Location $ProjectDir
cargo clean --release 2>$null
Write-Host "[Build] ✓ Limpieza completada"
Write-Host ""

# ── Step 2: Compile in release mode ─────────────────────────────────────
Write-Host "[Build] Compilando en modo release (opt-level=3, LTO, strip)..."
Write-Host "[Build] Target: $Target"
Write-Host "[Build] Esto puede tardar varios minutos con LTO y codegen-units=1..."
Write-Host ""

$buildTimer = [System.Diagnostics.Stopwatch]::StartNew()

if ($Target -eq "x86_64-pc-windows-msvc") {
    cargo build --release 2>&1 | ForEach-Object { Write-Host $_ }
} else {
    cargo build --release --target $Target 2>&1 | ForEach-Object { Write-Host $_ }
}

$buildTimer.Stop()

if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "[Build] ✗ Error en la compilación. Abortando."
    exit 1
}

Write-Host ""
Write-Host "[Build] ✓ Compilación completada en $($buildTimer.Elapsed.ToString('mm\:ss'))"
Write-Host ""

# ── Step 3: Locate the binary ───────────────────────────────────────────
$binaryPath = if ($Target -eq "x86_64-pc-windows-msvc") {
    "target\release\coda-matrix-core.exe"
} else {
    "target\$Target\release\coda-matrix-core"
}

if (-not (Test-Path $binaryPath)) {
    # Try alternative name
    $binaryPath = if ($Target -eq "x86_64-pc-windows-msvc") {
        "target\release\coda-matrix-core.exe"
    } else {
        "target\$Target\release\coda-matrix-core"
    }
    
    if (-not (Test-Path $binaryPath)) {
        Write-Host "[Build] ✗ No se encontró el binario en: $binaryPath"
        Write-Host "[Build]   Buscando en target/release/..."
        
        $found = Get-ChildItem -Path "target\release" -Filter "coda-matrix*" -File | Select-Object -First 1
        if ($found) {
            $binaryPath = $found.FullName
            Write-Host "[Build]   Encontrado: $binaryPath"
        } else {
            Write-Host "[Build] ✗ No se encontró ningún binario. Abortando."
            exit 1
        }
    }
}

$binarySize = (Get-Item $binaryPath).Length
$binarySizeMB = [math]::Round($binarySize / 1MB, 2)
Write-Host "[Build] Binario: $binaryPath"
Write-Host "[Build] Tamaño:  $binarySizeMB MB"
Write-Host ""

# ── Step 4: Apply UPX compression (optional) ───────────────────────────
$finalBinary = $binaryPath
$upxApplied = $false

if (-not $SkipUpx) {
    # Check if UPX is installed
    $upxPath = Get-Command "upx" -ErrorAction SilentlyContinue
    
    if ($upxPath) {
        Write-Host "[Build] Aplicando compresión UPX (--best --lzma)..."
        Write-Host "[Build]   Esto reduce el tamaño del ejecutable y ofusca el código."
        Write-Host ""
        
        upx --best --lzma $binaryPath 2>&1 | ForEach-Object { Write-Host $_ }
        
        if ($LASTEXITCODE -eq 0) {
            $upxApplied = $true
            $compressedSize = (Get-Item $binaryPath).Length
            $compressedSizeMB = [math]::Round($compressedSize / 1MB, 2)
            $compressionRatio = [math]::Round((1 - $compressedSize / $binarySize) * 100, 1)
            
            Write-Host ""
            Write-Host "[Build] ✓ UPX aplicado exitosamente"
            Write-Host "[Build]   Original:   $binarySizeMB MB"
            Write-Host "[Build]   Comprimido: $compressedSizeMB MB"
            Write-Host "[Build]   Ratio:      $compressionRatio% reducción"
        } else {
            Write-Host "[Build] ⚠ UPX falló. Continuando sin compresión."
        }
    } else {
        Write-Host "[Build] ⚠ UPX no encontrado. Instale desde https://upx.github.io/"
        Write-Host "[Build]   Continuando sin compresión UPX."
        Write-Host "   Use -SkipUpx para omitir este mensaje."
    }
} else {
    Write-Host "[Build] Compresión UPX omitida (-SkipUpx)"
}

Write-Host ""

# ── Step 5: Create portable distribution folder ─────────────────────────
Write-Host "[Build] Creando distribución portátil: $OutputDir/"

# Remove previous distribution
if (Test-Path $OutputDir) {
    Remove-Item -Recurse -Force $OutputDir
}

New-Item -ItemType Directory -Path $OutputDir -Force | Out-Null
New-Item -ItemType Directory -Path "$OutputDir\knowledge_base" -Force | Out-Null

# Copy the binary
Copy-Item $binaryPath "$OutputDir\" -Force

Write-Host "[Build] ✓ Carpeta $OutputDir/ creada"
Write-Host "[Build] ✓ knowledge_base/ (vacía — para archivos .coda o USB)"
Write-Host ""

# ── Step 6: Create README for portable distribution ─────────────────────
$readmeContent = @"
# Coda Matrix Visual AI — Edición Portátil

## Ejecución

1. Conocimiento en disco local:
   ``````bash
   coda-matrix-core.exe --serve --knowledge-dir knowledge_base
   ``````

2. Conocimiento en memoria USB (RAM extendida):
   ``````bash
   coda-matrix-core.exe --serve --usb-mount E:\
   ``````

3. Inicializar USB como bóveda de conocimiento:
   ``````bash
   coda-matrix-core.exe --usb-mount E:\ --usb-init
   ``````

4. Destilar modelo a USB:
   ``````bash
   coda-matrix-core.exe --distill gpt2 --knowledge-dir E:\knowledge_base
   ``````

5. Inferencia RAG con conocimiento en USB:
   ``````bash
   coda-matrix-core.exe --infer "¿Qué es la IA?" --usb-mount E:\
   ``````

## Estructura

- ``coda-matrix-core.exe``  — Motor AGI compilado en modo release
- ``knowledge_base/``       — Carpeta para archivos .coda (o conectar USB)

## Build Info

- Optimización:     opt-level=3 (máximo rendimiento)
- LTO:              Sí (optimización inter-módulo)
- Codegen units:    1 (máxima optimización)
- Strip:            Sí (símbolos de depuración removidos)
- Panic:            abort (binary más pequeño)
- UPX:              $(if ($upxApplied) { "Sí (--best --lzma)" } else { "No" })

## Módulos

41 módulos operativos incluyendo:
- FFT Zero-Copy (Mód. 30)
- RAG Holográfico (Mód. 36)
- Streaming Distiller (Mód. 34)
- Daemon Logger (Mód. 39)
- USB RAM Disk (Mód. 41)
"@

Set-Content -Path "$OutputDir\README.txt" -Value $readmeContent -Encoding UTF8
Write-Host "[Build] ✓ README.txt creado"

# ── Step 7: Summary ─────────────────────────────────────────────────────
Write-Host ""
Write-Host "╔══════════════════════════════════════════════════════════════╗"
Write-Host "║  BUILD COMPLETADO                                          ║"
Write-Host "╚══════════════════════════════════════════════════════════════╝"
Write-Host ""
Write-Host "  Binario:       $binaryPath"
Write-Host "  Distribución:  $OutputDir/"
Write-Host "  Tamaño:        $binarySizeMB MB"
Write-Host "  UPX:           $(if ($upxApplied) { 'Sí' } else { 'No' })"
Write-Host "  Target:        $Target"
Write-Host "  Tiempo build:  $($buildTimer.Elapsed.ToString('mm\:ss'))"
Write-Host ""
Write-Host "  Para ejecutar:"
Write-Host "    cd $OutputDir"
Write-Host "    .\coda-matrix-core.exe --serve"
Write-Host "    .\coda-matrix-core.exe --serve --usb-mount E:\"
Write-Host ""

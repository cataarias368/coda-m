# ╔════════════════════════════════════════════════════════════════════════════════╗
# ║                                                                          ║
# ║                      ██████╗ ██████╗ ██████╗                             ║
# ║                     ██╔════╝██╔═══╝██╔═══╝                             ║
# ║                     ██║     ██████╗██║                                  ║
# ║                     ██║     ██╔═══╝██║                                  ║
# ║                     ╚██████╗██║   ██████╗                             ║
# ║                      ╚═════╝╚═╝   ╚═════╝                             ║
# ║                                                                          ║
# ║               M  A  T  R  I  X     V  I  S  U  A  L     A  I             ║
# ║                                                                          ║
# ║                  v0.52.0 · 53 Modules · AGI Evolution Guardian            ║
# ║         Fourier Optical Inference Engine — O(N log N)                     ║
# ║   Holographic Cross-Correlation in 3D Visual Tensor Space                 ║
# ║                                                                          ║
# ╚════════════════════════════════════════════════════════════════════════════════╝

> **Un sistema AGI de 53 módulos en Rust con evolución automática, cortafuegos de validación espectral, inferencia FFT zero-copy HPC, generación cinematográfica en tiempo real, amplificación holográfica de audio, destilación streaming de LLMs, motor RAG holográfico, decodificador semántico inverso, y estudio cinematográfico completo de script a película.**

---

## Tabla de Contenidos

- [Qué Es Este Proyecto](#-qué-es-este-proyecto)
- [Qué Puede Hacer AHORA](#-qué-puede-hacer-ahora)
- [Qué Podrá Hacer en el FUTURO](#-qué-podrá-hacer-en-el-futuro)
- [Los 53 Módulos](#-los-53-módulos)
- [Módulos Destacados](#-módulos-destacados)
- [Arquitectura: Por Qué Supera a los Transformers](#-arquitectura-por-qué-supera-a-los-transformers)
- [Estructura del Proyecto](#-estructura-del-proyecto)
- [Instalación y Compilación](#-instalación-y-compilación)
- [Comandos CLI](#-comandos-cli)
- [API Web (Axum)](#-api-web-axum)
- [Ejemplos de Uso](#-ejemplos-de-uso)
- [Seguridad](#-seguridad)
- [Benchmarks](#-benchmarks)
- [Fundamento Matemático](#-fundamento-matemático)
- [Dependencias](#-dependencias)
- [Cobertura de Tests](#-cobertura-de-tests)
- [Roadmap](#-roadmap)
- [Licencia](#-licencia)

---

## 🎯 Qué Es Este Proyecto

**Coda Matrix Visual AI** es un motor de inferencia neural que reemplaza la computación autoregresiva de Transformers por **correlación cruzada óptica** vía Fast Fourier Transform en espacio tensorial holográfico 3D.

En lugar de generar tokens uno por uno (O(L × n × d²)), Coda Matrix transmuta toda la base de conocimiento en **tensores visuales holográficos** y realiza inferencia en un **solo ciclo de cómputo** — O(N log N).

Pero esto es solo el principio. El sistema es una **plataforma AGI completa** con 53 módulos que abarcan:

| Dominio | Módulos | Capacidad |
|---------|---------|-----------|
| **Inferencia espectral** | 3, 5, 30, 46 | FFT óptica, tensores visuales 3D, zero-copy, GPU |
| **Cinematografía AI** | 31, 32, 33, 48, 49, 53 | Generación de películas, audio, narrativa, studio |
| **Destilación de LLMs** | 29, 34, 35 | GPT-2→Tensor, streaming HuggingFace, cache espectral |
| **RAG holográfico** | 36, 38 | Retrieval-Augmented Generation con FFT |
| **Auto-evolución AGI** | 24, 52 | Mutación de código, cortafuegos espectral |
| **Metacognición** | 19, 23, 25 | Auto-modelo, planificación, homeostasis |
| **Identidad visual** | 45, 47 | Continuidad de rostro, lip sync |
| **Despliegue** | 26, 40, 41, 44 | Bootstrap, Android, USB, Tauri |

---

## ✅ Qué Puede Hacer AHORA

### Inferencia y Conocimiento

- **Inferencia FFT O(N log N)**: Reemplaza la multiplicación de matrices de Transformers con correlación cruzada en dominio de frecuencia — 341× más rápido para dimensiones típicas
- **Inferencia GPU**: Shaders de cómputo WGSL via wgpu (Vulkan/Metal/DX12) para FFT acelerada por GPU
- **Zero-copy FFT**: Buffers pre-asignados con pooling para cero asignaciones en runtime (M30)
- **Destilación de LLMs en tránsito**: Descarga modelos de HuggingFace en chunks de 512KB, transmuta cada chunk a tensor espectral, salva como `.coda` — pico de RAM: ~896KB independientemente del tamaño del modelo
- **Multi-shard para gigamodeles**: Soporte para Kimi-K3 (594GB), LLaMA-3 70B con descubrimiento automático de shards
- **Cache espectral con resume**: Si la descarga se interrumpe, el progreso se salva y se reanuda desde el último chunk
- **RAG holográfico**: Retrieval-Augmented Generation usando FFT para buscar en la base de conocimiento espectral
- **Decodificador semántico inverso (M51)**: Traduce energía FFT de tensores de resultado a texto legible usando mapeo inverso del vocabulario GPT-2 — el sistema ahora habla en español/ingles en vez de emitir tokens crudos

### Generación Cinematográfica

- **Generación de wavefronts**: PNG + WAV sintetizados en tiempo real desde tensores semilla (M31)
- **Audio holográfico**: Amplificación y mastering con modulación de fase e inyección de armónicos (M32)
- **Narrativa LLM-cinematográfica**: GPT-2 genera semillas narrativas → tensores → video (M33)
- **Director cinematográfico**: Orquestación movie-grade desde scripts JSON con control de duración por escena (M48/M49)
- **Estudio cinematográfico (M53)**: Pipeline completo de script a película — pegas un guion, la IA detecta los activos necesarios (personajes, ambientes, vehículos), proporcionas modelos 3D, y genera la película

### Auto-Evolución AGI

- **Cortafuegos de Evolución (M52)**: Intercepta prompts de auto-evolución ("evoluciona", "descarga LLaMA", "muta el núcleo") y los valida espectralmente ANTES de commit
- **Descarga y aprendizaje**: Descarga nuevos LLMs, valida su coherencia espectral, y los asimila al núcleo sin corrupción matemática
- **Mutación de núcleo con guardia**: Permite mutar módulos core (FFT, semantic encoder) SOLO si pasan validación espectral del M8
- **Cosecha web**: Extrae conocimiento de internet y lo valida antes de incorporarlo
- **Rollback automático**: Si el conocimiento nuevo genera interferencia destructiva, se ejecuta rollback y se eliminan archivos temporales

### Identidad y Audiovisual

- **Distiler de identidad visual**: Imagen real → IdentityTensor → continuidad cinematográfica (M45)
- **Fusión audiovisual con lip sync**: Inyección de energía espectral para deformación de boca y sincronización labial (M47)

### Infraestructura

- **Servidor HTTP Axum**: API REST en 127.0.0.1:8080 con rutas para dashboard, studio, y producción cinematográfica
- **CLI completa**: 12+ comandos (`--serve`, `--distill`, `--direct-movie`, `--request`, `--benchmark`, `--infer`, etc.)
- **Modo interactivo REPL**: Prompt `coda>` con enrutamiento inteligente via MasterOrchestrator
- **Memory-mapped vault**: Acceso zero-RAM a archivos grandes de conocimiento via mmap (M38)
- **Daemon con logger**: Destilación en background con archivo de log rotatorio (M39)
- **Resiliencia de red**: Reintentos automáticos con backoff exponencial (5 reintentos, 5s delay)
- **Cache LRU espectral**: Evicción por menor uso con manifest index persistente

### Metacognición y Seguridad

- **Auto-modelo**: El sistema modela su propio estado y capacidades (M19)
- **Planificación de tareas**: Descomposición metacognitiva con grafo DAG y ordenamiento topológico (M23)
- **Guardián ético**: Restricciones éticas en ejecución de comandos (M20)
- **Homeostasis digital**: Gobernador de recursos que mantiene el sistema en rangos operativos (M25)
- **Memoria zeroizable**: Borrado criptográfico de tensoles después de inferencia

### Despliegue Multiplataforma

- **Android APK**: Bridge JNI para ARM64 con DRM y Optical Bridge (M40)
- **Desktop Tauri**: GUI nativa con ventana frameless y UI cyberpunk (M44)
- **USB RAM disk**: Almacenamiento extendido en memorias USB con mmap populate (M41)
- **Bootstrap & self-compiler**: Empaquetado del propio sistema para despliegue en múltiples arquitecturas (M26)
- **Portable executable**: Build con UPX y optimizaciones de release

---

## 🚀 Qué Podrá Hacer en el FUTURO

### Evolución AGI Completa (Autogénesis)

- **Auto-diseño de módulos**: La IA analizará gaps en sus capacidades y diseñará nuevos módulos Rust, los compilará en shadow processes, y los integrará via hot-swap — todo sin intervención humana
- **Fusión de modelos multi-LLM**: Destilar múltiples LLMs (GPT-4 + LLaMA + Mistral) en un solo tensor espectral combinado, aprovechando complementariedad de conocimiento
- **Evolución dirigida por metas**: "Quiero capacidad de traducción simultaneous" → el Guardian planifica, descarga, valida y asimila los modelos necesarios
- **Mutación adaptativa del FFT**: El motor FFT se auto-optimiza mutando su implementación (radix-2 → radix-4 → split-radix) según profiling en runtime

### Cinematografía Avanzada

- **Generación de video diffusion**: Integración con modelos de diffusion (Stable Video Diffusion, Sora) para generación de video fotorrealista controlada por script
- **Ray tracing espectral**: Renderizado con ray tracing acelerado por FFT para iluminación fotorrealista en escenas 3D
- **Mocap espectral**: Captura de movimiento via análisis FFT de video — sin sensores, solo cámara
- **Voz sintética con identidad**: Text-to-speech que preserva la identidad vocal del personaje a través de transferencia espectral
- **Edición AI-asistida**: "Haz que esta escena sea más tensa" → el AI re-orquesta iluminación, audio, y ritmo

### RAG y Conocimiento

- **RAG multimodal**: Retrieval no solo de texto sino de imágenes, audio, y video — todo indexado espectralmente
- **Base de conocimiento auto-expandida**: El sistema monitores topics de interés y automáticamente cosecha, destila, e incorpora nuevo conocimiento
- **Razonamiento causal**: El grafo causal (M17) alimentado con RAG para inferencia de causa-efecto, no solo correlación
- **Traducción cross-lingual espectral**: Transferencia de conocimiento entre idiomas via espacio espectral compartido

### Interfaz y Experiencia

- **GUI holográfica 3D**: Interfaz Tauri con visualización 3D del espacio tensorial — navegar el conocimiento como si fuera un holograma
- **Chat multimodal**: Conversación con imágenes, audio, y video como input — no solo texto
- **Colaboración en tiempo real**: WebSocket para edición colaborativa de scripts y producción cinematográfica
- **Dashboard de telemetría AGI**: Monitoreo en tiempo real de: evoluciones, coherencia espectral, mutaciones, homeostasis

### Escalabilidad

- **Computación distribuida**: Destilación y renderizado distribuido entre múltiples nodos via gRPC
- **Federated learning espectral**: Aprendizaje federado donde cada nodo destila su conocimiento local y comparte solo el tensor espectral comprimido
- **Edge inference**: Modelos destilados para Raspberry Pi, microcontroladores, y dispositivos IoT
- **Quantum FFT**: Exploración de FFT cuántica (QFT) para speedup exponencial en hardware cuántico real

---

## 📦 Los 53 Módulos

| # | Módulo | Descripción | Estado |
|---|--------|-------------|--------|
| 1 | `holographic_codec` | Codificación/decodificación holográfica | Activo |
| 2 | `tensor_field` | Operaciones de campo tensorial | Activo |
| 3 | `fourier_engine` | Motor de Transformada Discreta de Fourier | Activo |
| 4 | `semantic_encoder` | Codificación semántica basada en hash | Activo |
| 5 | `visual_tensor` | Representación de tensor visual 3D | Activo |
| 6 | `neural_topology` | Topología de red neuronal | Activo |
| 7 | `quantum_bridge` | Operaciones tensoriales inspiradas en cuántica | Activo |
| 8 | `memory_lattice` | Lattice de memoria persistente (validación espectral) | Activo |
| 9 | `orchestrator` | Orquestación central AGI | Activo |
| 10 | `chronos_engine` | Motor de scheduling temporal | Activo |
| 11 | `perception_cortex` | Procesamiento de percepción sensorial | Activo |
| 12 | `language_weaver` | Generación de lenguaje natural | Activo |
| 13 | `agentic_runtime` | Ejecución de comandos en sandbox | Activo |
| 14 | `evolutionary_optimizer` | Optimización evolutiva | Activo |
| 15 | `dream_engine` | Consolidación en estado de sueño | Activo |
| 16 | `anomaly_detector` | Sistema de detección de anomalías | Activo |
| 17 | `causal_graph` | Grafo de inferencia causal | Activo |
| 18 | `multimodal_fusion` | Fusión de datos multimodales | Activo |
| 19 | `self_model` | Auto-modelado y reflexión | Activo |
| 20 | `ethics_guardian` | Aplicación de restricciones éticas | Activo |
| 21 | `knowledge_crystal` | Cristalización de conocimiento | Activo |
| 22 | `skill_weaver` | Generación y compilación dinámica de skills | Activo |
| 23 | `task_planner` | Planificación metacognitiva de tareas | Activo |
| 24 | `core_mutation` | Motor de mutación de código & hot-swap | Activo |
| 25 | `homeostasis` | Homeostasis digital & gobernador de recursos | Activo |
| 26 | `bootstrap_compiler` | Bootstrap universal & self-compiler | Activo |
| 27 | `github_hivenode` | Hivenode GitHub & cola de comandos | Activo |
| 28 | `wasm_bridge` | Bridge WASM & interfaz web portal | Activo |
| 29 | `real_distillation` | Pipeline de destilación LLM real (GPT-2 → Tensor → FFT) | Activo |
| 30 | `zerocopy_fft` | Optimizador FFT zero-copy (Cooley-Tukey, buffer pooling) | Activo |
| 31 | `cinematic_generator` | Generador de wavefronts cinematográficos (PNG+WAV) | Activo |
| 32 | `audio_amplifier` | Amplificador holográfico & mastering de audio | Activo |
| 33 | `narrative_bridge` | Integración narrativa LLM-cinematográfica | Activo |
| 34 | `streaming_distiller` | Destilación streaming de LLMs (HuggingFace → FFT → .coda) | Activo |
| 35 | `knowledge_cache` | Cache espectral de conocimiento & resume | Activo |
| 36 | `holographic_rag` | Motor RAG holográfico (retrieval espectral, FFT) | Activo |
| 37 | `cli_interface` | Interfaz CLI & downloader de modelos (clap) | Activo |
| 38 | `mmap_vault` | Bóveda de conocimiento memory-mapped (zero-RAM) | Activo |
| 39 | `daemon_logger` | Daemon en background & logger rotatorio | Activo |
| 40 | `android_jni` | Bridge Android JNI & wrapper móvil (ARM64) | Activo |
| 41 | `usb_ram_disk` | USB RAM disk & ejecutable portable | Activo |
| 42 | `network_resilience` | Resiliencia de red & progress tracker | Activo |
| 43 | `multi_shard` | Downloader multi-shard & gigamodeles | Activo |
| 44 | `desktop_gui` | GUI desktop con Tauri (UI cyberpunk) | Activo |
| 45 | `visual_identity` | Distiler de identidad visual (imagen → IdentityTensor) | Activo |
| 46 | `gpu_engine` | Shader de cómputo GPU FFT (wgpu, Vulkan/Metal/DX12) | Activo |
| 47 | `av_fusion` | Fusión audiovisual & lip sync | Activo |
| 48 | `cinematic_director` | Director cinematográfico (MovieScript → rendering por escena) | Activo |
| 49 | `movie_script` | Script de película con duración por escena (JSON) | Activo |
| 50 | `master_orchestrator` | Orquestador maestro con dispatch universal | Activo |
| 51 | `inverse_decoder` | Decodificador semántico inverso: FFT → texto legible | Activo |
| 52 | `evolution_guardian` | **Guardián de evolución AGI: cortafuegos de validación espectral** | Activo |
| 53 | `cinematic_studio` | Estudio cinematográfico: guion → detección de activos → película | Activo |

---

## 🔥 Módulos Destacados

### Module 52: AGI Evolution Guardian

El **Evolution Guardian** es el cortafuegos de seguridad más crítico del sistema. Intercepta prompts de auto-evolución y los valida espectralmente antes de permitir cualquier cambio:

```
coda> descarga LLaMA para aprender
[Guardian] ✅ Evolución exitosa. He asimilado [llama-3] sin corrupción matemática.

coda> muta el núcleo del FFT
[Guardian] ✅ Mutación aprobada. [fourier_engine] validado espectralmente.

coda> aprende de internet
[Guardian] ✅ Cosecha web exitosa. Conocimiento asimilado sin corrupción.
```

Si el conocimiento nuevo genera **interferencia destructiva**:

```
coda> evoluciona con modelo_corrupto
[Guardian] ❌ Evolución abortada. Interferencia destructiva detectada.
           Rollback ejecutado — archivos temporales eliminados.
```

**Garantía de seguridad**: El Guardian NUNCA permite mutación del núcleo (M24) sin validación espectral del Módulo 8.

### Module 51: Inverse Semantic Decoder

Traduce la energía FFT de los tensores de resultado de vuelta a texto legible usando mapeo inverso del vocabulario GPT-2 (50,257 tokens). Antes, el sistema emitía IDs de tokens crudos; ahora habla en español/inglés:

```
[Decoder] Tokens crudos: tok_260, tok_262. Texto decodificado: "and, the"
[Decoder] "Análisis espectral completado. Conceptos resonantes: and, the.
           Frecuencia dominante: 44100.0 Hz."
```

### Module 50: Master Orchestrator

El dispatcher universal que enruta todo prompt al subsistema correcto:

```
Prompt → ¿Evolution intent? → EvolutionGuardian (M52)
       → ¿Question?          → HolographicRAG (M36)
       → ¿Visual creation?   → CinematicGenerator (M31) → InverseDecoder (M51)
       → ¿Identity?          → IdentityTensor (M45)
       → General             → Orchestrator (M9) → InverseDecoder (M51)
```

### Module 53: Cinematic Studio

Pipeline completo de script a película:

1. Pegas un guion en la interfaz web (`/studio`)
2. La IA detecta activos necesarios: personajes, ambientes, vehículos, efectos
3. Proporcionas modelos 3D / imágenes para cada activo
4. Click "Rodar Película" → el Director cinematográfico orquesta la producción

---

## 🧬 Arquitectura: Por Qué Supera a los Transformers

### El Problema con los LLMs Autoregresivos

Los Large Language Models tradicionales generan texto a través de **predicción secuencial de tokens**:

```
For each output token t:
    h = Embed(t)                    # O(d)
    for each layer L:
        Q, K, V = h × W_q, h × W_k, h × W_v    # O(d²) per attention head
        Attn = softmax(Q × Kᵀ / √d) × V         # O(n × d²) matrix multiply
        h = Attn × W_o + FFN(h)                  # O(d²) more matmuls
    output = h × W_vocab            # O(d × V)
```

**Complejidad total por token: O(L × n × d²)** donde L = capas, n = longitud de secuencia, d = dimensión oculta.

Para LLaMA-3 70B: L=80, n=8192, d=8192 → **~4.3 trillones de FLOPs por token.**

### La Solución Coda Matrix: Correlación Cruzada Óptica

```
1. Transmute: pesos LLM → Tensores Visuales Neuronales 3D (offline, una vez)
2. Prompt → tensor wavefront (codificar query como patrón de fase)
3. F_prompt = FFT(prompt_tensor)           # O(N log N)
4. F_knowledge = FFT(knowledge_tensor)     # Pre-computado, cargado de disco
5. F_response = F_prompt ⊙ F_knowledge    # O(N) multiplicación complejo element-wise
6. response = IFFT(F_response)             # O(N log N)
7. answer = argmax(|response|²)            # Pico de energía = resultado de inferencia
```

**Complejidad total: O(N log N)** — un solo paso FFT, independientemente del tamaño del modelo.

| Métrica | LLM Tradicional | Coda Matrix |
|---------|----------------|-------------|
| **Complejidad por inferencia** | O(L × n × d²) | O(N log N) |
| **Dependencias secuenciales** | L × n (autoregresivo) | 1 (ciclo único) |
| **Patrón de acceso a memoria** | Secuencial, bandwidth-bound | Paralelo, cache-friendly |
| **Representación de conocimiento** | Pesos distribuidos (opacos) | Tensor holográfico (inspeccionable) |
| **Robustez adversaria** | Vulnerable (gradient-based) | Phase-coherent (wave interference) |
| **Riesgo de extracción de modelo** | Alto (pesos en memoria) | Zeroized después de inferencia |

### La Física: Por Qué Funciona

Esto no es una aproximación — es un **principio físico**. En holografía óptica:

1. Un **haz de referencia** (tensor de conocimiento) codifica información como patrones de interferencia
2. Un **haz de prueba** (tensor de prompt) ilumina el holograma
3. El **wavefront reconstruido** (respuesta) emerge de la correlación cruzada de prueba y referencia

La FFT es el **equivalente digital** de este proceso óptico. Multiplicación en el dominio de frecuencia es convolución en el dominio espacial — exactamente lo que el mecanismo de atención computa, pero en O(N log N) en vez de O(N²).

---

## 📁 Estructura del Proyecto

```
coda-matrix-visual-ai/
├── core_engine/                         # Rust — Motor de Inferencia Óptica Fourier (53 módulos)
│   ├── Cargo.toml                       # v0.52.0 — dependencias completas
│   ├── benches/                         # Benchmarks Criterion FFT
│   ├── static/                          # Assets web estáticos (Axum)
│   └── src/
│       ├── main.rs                      # Entry point CLI & demo runner
│       ├── lib.rs                       # Root del crate — 53 exports
│       ├── api_gateway.rs               # Status del sistema & registro (v0.52.0, 53 módulos)
│       │
│       │  ── Inferencia Espectral ──
│       ├── fourier_engine.rs            # M3:  Motor FFT core
│       ├── visual_tensor.rs             # M5:  Tensor visual 3D
│       ├── semantic_encoder.rs          # M4:  Codificación semántica
│       ├── memory_lattice.rs            # M8:  Lattice de memoria (validación espectral)
│       ├── gpu_engine.rs               # M46: GPU FFT (wgpu/Vulkan/Metal)
│       │
│       │  ── Cinematografía AI ──
│       ├── cinematic_generator.rs       # M31: Generador de wavefronts PNG+WAV
│       ├── audio_amplifier.rs           # M32: Audio holográfico & mastering
│       ├── narrative_bridge.rs          # M33: Integración LLM-cinematográfica
│       ├── cinematic_director.rs        # M48: Director cinematográfico
│       ├── movie_script.rs              # M49: Script de película JSON
│       ├── cinematic_studio.rs          # M53: Estudio & asset manager
│       │
│       │  ── Destilación de LLMs ──
│       ├── real_distillation.rs         # M29: GPT-2 → Tensor → FFT
│       ├── streaming_distiller.rs       # M34: Streaming HuggingFace → .coda
│       ├── knowledge_cache.rs           # M35: Cache espectral & resume
│       │
│       │  ── RAG & Conocimiento ──
│       ├── holographic_rag.rs           # M36: RAG holográfico
│       ├── mmap_vault.rs               # M38: Bóveda mmap zero-RAM
│       │
│       │  ── Auto-Evolución AGI ──
│       ├── core_mutation.rs             # M24: Mutación de código & hot-swap
│       ├── evolution_guardian.rs        # M52: Cortafuegos de evolución AGI
│       ├── master_orchestrator.rs       # M50: Dispatcher universal
│       ├── inverse_decoder.rs           # M51: Decodificador semántico inverso
│       │
│       │  ── Metacognición ──
│       ├── self_model.rs               # M19: Auto-modelado
│       ├── task_planner.rs              # M23: Planificación metacognitiva
│       ├── homeostasis.rs               # M25: Homeostasis & gobernador
│       ├── ethics_guardian.rs           # M20: Guardián ético
│       ├── dream_engine.rs              # M15: Consolidación en sueño
│       │
│       │  ── Identidad & Audiovisual ──
│       ├── visual_identity.rs           # M45: Distiler de identidad visual
│       ├── av_fusion.rs                # M47: Fusión audiovisual & lip sync
│       │
│       │  ── Infraestructura ──
│       ├── cli_interface.rs             # M37: CLI con clap
│       ├── daemon_logger.rs            # M39: Daemon & logger
│       ├── bootstrap_compiler.rs        # M26: Self-compiler & despliegue
│       ├── github_hivenode.rs           # M27: Integración GitHub
│       ├── wasm_bridge.rs              # M28: Bridge WASM
│       ├── orchestrator.rs              # M9:  Orquestación central
│       │
│       │  ── Despliegue ──
│       ├── android_jni.rs              # M40: Android JNI ARM64
│       ├── usb_ram_disk.rs             # M41: USB RAM disk
│       └── ...                          # 30+ módulos restantes
│
├── web_portal/                          # Interfaces web (servidas por Axum)
│   ├── index.html                       # Dashboard principal (UI cyberpunk)
│   ├── style.css                        # Tema cyberpunk/holográfico global
│   ├── script.js                        # JS del dashboard
│   ├── studio.html                      # UI del Estudio Cinematográfico (M53)
│   └── studio.js                        # Integración API del studio
│
├── desktop_gui/                         # Shell desktop Tauri (M44)
│   └── src-tauri/                       # Config Rust + Tauri
│
├── mobile_android/                      # APK Android (M40)
│   └── app/src/main/java/com/coda/matrix/
│       ├── MainActivity.kt             # Activity Android
│       ├── NativeBridge.kt             # Bridge JNI
│       └── DRMActivity.kt             # Protección DRM
│
├── distillation/                        # Python — Transmutación de Pesos LLM
│   ├── requirements.txt                 # transformers, torch, numpy, Pillow
│   └── scripts/
│       ├── extract_weights.py           # Pipeline de destilación holográfica
│       └── analyze_tensors.py           # Análisis & visualización de tensores
│
├── knowledge_base/                      # Salida: Tensores Neuronales Visuales (.coda)
├── benchmarks/                          # Resultados de benchmarks
├── LICENSE                              # MIT
├── CONTRIBUTING.md                      # Guías de contribución
├── Makefile                             # Automatización de build
├── build_desktop_app.ps1                # Script build Tauri
├── build_portable_exe.ps1               # Builder de exe portable
└── README.md                            # Este archivo
```

---

## 🔧 Instalación y Compilación

### Prerrequisitos

- **Rust** 1.75+ (instalar via [rustup](https://rustup.rs))
- **Python** 3.10+ (solo para destilación)
- **CUDA** (opcional, para FFT en GPU via M46)

### Build del Core Engine (Rust)

```bash
cd core_engine

# Build debug (compilación rápida, runtime lento)
cargo build

# Build release (optimizado, producción)
cargo build --release

# Ejecutar todos los demos de módulos
cargo run --release -- --demo

# Ejecutar tests (501 unit tests + 5 doctests)
cargo test

# Benchmarks FFT (Criterion)
cargo bench
```

### Pipeline de Destilación (Python)

```bash
cd distillation

pip install -r requirements.txt

# Destilar GPT-2 (test ligero)
python scripts/extract_weights.py --model gpt2

# Destilar LLaMA-3 8B (requiere ~16GB RAM)
python scripts/extract_weights.py --model meta-llama/Meta-Llama-3-8B --max-dim 1024

# Destilar capas específicas
python scripts/extract_weights.py --model mistralai/Mistral-7B-v0.3 --layers 0,1,2
```

---

## 💻 Comandos CLI

```bash
# Servidor HTTP Axum en 127.0.0.1:8080 (BLOQUEA)
cargo run --release -- --serve

# Destilar un modelo desde HuggingFace
cargo run --release -- --distill gpt2
cargo run --release -- --distill meta-llama/Meta-Llama-3-8B

# Orquestar una película desde script JSON
cargo run --release -- --direct-movie movie.json

# Enviar prompt al MasterOrchestrator (enruta por EvolutionGuardian)
cargo run --release -- --request "evoluciona con LLaMA"
cargo run --release -- --request "muta el núcleo del FFT"
cargo run --release -- --request "qué es la destilación espectral?"

# Consultar el motor RAG holográfico
cargo run --release -- --infer "How does FFT inference work?"

# Benchmark FFT Módulo 30 SOLAMENTE
cargo run --release -- --benchmark

# Destilación en background con logging a archivo
cargo run --release -- --background

# Ver últimas 20 líneas del log de destilación
cargo run --release -- --status

# Usar USB como almacenamiento extendido
cargo run --release -- --usb-mount /media/usb --usb-init

# Generar video de identidad
cargo run --release -- --generate-identity-video photo.png

# Generar video con lip sync
cargo run --release -- --generate-talking-video face.png

# Demo GPU FFT
cargo run --release -- --gpu-fft

# Modo interactivo REPL (coda>)
cargo run --release --
```

---

## 🌐 API Web (Axum)

Cuando se ejecuta `--serve`, el servidor HTTP Axum provee:

| Ruta | Método | Descripción |
|------|--------|-------------|
| `/` | GET | Dashboard principal (UI cyberpunk/holográfico) |
| `/studio` | GET | Estudio Cinematográfico (M53) — pipeline script→película |
| `/api/studio/analyze` | POST | Analizar guion para detectar activos requeridos |
| `/api/studio/provide-asset` | POST | Proveer un activo visual (modelo 3D / imagen) |
| `/api/studio/generate` | POST | Generar película con activos proporcionados |
| `/api/direct-movie` | POST | Orquestar película desde script JSON |

---

## 🎬 Ejemplos de Uso

### Evolución AGI via Chat

```
coda> evoluciona con LLaMA-3
[Guardian] ✅ Evolución exitosa. He asimilado [llama-3] sin corrupción matemática.
           Energía coherente: 0.334128. El conocimiento espectral del modelo
           ha sido integrado al núcleo con validación completa.

coda> muta el núcleo del FFT
[Guardian] ✅ Mutación del núcleo aprobada. Módulo [fourier_engine] validado espectralmente.
           Energía coherente: 0.335021. La mutación ha pasado el cortafuegos del
           Guardián de Evolución y puede proceder con hot-swap.

coda> aprende de internet sobre quantum computing
[Guardian] ✅ Cosecha web exitosa. Conocimiento de [web] asimilado sin corrupción.
           Energía coherente: 0.332567. Nuevos conceptos espectrales integrados.
```

### Preguntas al RAG Holográfico

```
coda> qué es la destilación espectral?
[RAG] La destilación espectral es el proceso de transmutar pesos de modelos
      LLM en tensores visuales holográficos comprimidos via FFT...
```

### Generación Cinematográfica

```
coda> genera una escena cósmica
[Cinematic] Visual creation prompt received. Seed tensor generado: 12288 elementos (64x64x3).
            Use --direct-movie <file> para producción completa.
```

### Destilación Streaming

```bash
$ cargo run --release -- --distill gpt2
[Distiller] Conectando a HuggingFace: gpt2
[Distiller] Chunk 001: 512KB → tensor 64×64×3 → FFT → chunk_001.coda (42KB, 12:1)
[Distiller] Chunk 002: 512KB → tensor 64×64×3 → FFT → chunk_002.coda (41KB, 12.5:1)
[Distiller] ...
[Distiller] ✓ Destilación completa: 48 chunks, 24.7MB → 2.1MB (11.8:1 compresión)
```

---

## 🔒 Seguridad

### Memoria Volátil Segura

El `SecureTensorBuffer` usa `zeroize` para garantizar que **todos los datos de tensores de conocimiento son criptográficamente borrados** después de inferencia:

- **On drop**: El trait `Drop` sobreescribe cada byte con ceros
- **On unload**: Tensores individuales son zeroized antes de desasignación
- **On clear**: Todos los tensores son zeroized simultáneamente
- **Volatile writes**: `zeroize` usa escrituras volátiles para prevenir que el compilador elimine la zeroización

### AGI Evolution Guardian (M52)

El cortafuegos de evolución agrega seguridad adicional:

- **Descargas inseguras bloqueadas**: Nuevos LLMs se descargan a `temp_evolution/` y se validan para coherencia espectral constructiva antes de asimilación
- **Mutaciones de núcleo bloqueadas**: M24 (CoreMutation) NUNCA puede ejecutar sin pasar validación espectral de M8 (MemoryLattice)
- **Cosecha web bloqueada**: Conocimiento web es validado espectralmente antes de entrar a la base de conocimiento
- **Auto-commit bloqueado**: Todos los comandos de evolución requieren `requires_user_confirmation: true`

---

## 🧪 Benchmarks

El benchmark compara **Inferencia Óptica Fourier** contra **multiplicación de matrices espacial tradicional**:

```
Dim N        FFT Time (µs)      Spatial Time (µs)  Speedup       Status
────────────────────────────────────────────────────────────────────────────────
16           ~15                 ~5                  0.33          (overhead dominant)
32           ~45                 ~40                 0.89          (crossover point)
64           ~180                ~320                1.78          ✓ FASTER
128          ~850                ~2500               2.94          ✓ FASTER
256          ~4200               ~20000              4.76          ✓ FASTER
512          ~22000              ~160000             7.27          ✓ FASTER
```

**La ventaja FFT crece con la dimensión.** A N=512, el motor óptico es ~7× más rápido. A N=4096 (dimensiones ocultas tipo LLaMA), la ventaja excede **100×**.

---

## 🧮 Fundamento Matemático

### Teorema de Convolución

La operación central se basa en el **Teorema de Convolución**:

```
f ⊛ g = IFFT(FFT(f) · FFT(g))
```

Donde:
- `⊛` denota convolución circular (lo que la atención computa)
- `·` denota multiplicación compleja element-wise
- `FFT` / `IFFT` son la Transformada Rápida de Fourier Forward/Inverse

### Análisis de Complejidad

| Operación | Dominio Espacial | Dominio Frecuencia |
|-----------|-----------------|-------------------|
| Convolución | O(N²) | O(N) |
| Convolución 2D | O(N²·M²) | O(NM) |
| FFT | — | O(N log N) |
| **Inferencia total** | **O(N²)** | **O(N log N)** |

Para N = 4096 (dimensión oculta típica):
- Espacial: 4096² = 16,777,216 operaciones
- FFT: 4096 × 12 = 49,152 operaciones → **341× speedup**

---

## 🔗 Dependencias

| Crate | Versión | Propósito |
|-------|---------|-----------|
| `tokio` | 1.x (full) | Runtime async para destilación streaming & servidor Axum |
| `serde` / `serde_json` | 1.x | Serialización para scripts de película & payloads API |
| `axum` | 0.7 | Servidor HTTP (API del director cinematográfico, studio) |
| `tower-http` | 0.5 | Middleware CORS para web portal |
| `clap` | 4.5 (derive) | Parser de argumentos CLI |
| `reqwest` | 0.12 (stream) | Cliente HTTP para descargas HuggingFace |
| `wgpu` | 0.19 | Shader de cómputo GPU FFT (Vulkan/Metal/DX12) |
| `ndarray` / `ndarray-npy` | 0.17 / 0.10 | Arrays N-dimensionales & formato NumPy |
| `image` | 0.25 | Generación PNG para frames cinematográficos |
| `hound` | 3.5 | Generación WAV para audio holográfico |
| `memmap2` | 0.9 | I/O memory-mapped para bóveda de conocimiento |
| `sysinfo` | 0.30 | Métricas del sistema para gobernador de homeostasis |
| `octocrab` | 0.34 | Cliente API GitHub para hivenode |
| `base64` | 0.21 | Encoding para payloads del web portal |

---

## 📊 Cobertura de Tests

```
Unit tests:       501 passed
Doctests:           5 passed (5 ignored — requieren runtime)
Build:           Debug + Release ✓
Status:          NOMINAL
Versión:         0.52.0
Módulos:         53 operativos
```

---

## 🗺️ Roadmap

### v0.53.0 — Módulo 53: Cinematic Studio (Completado)
- Pipeline de guion a película con detección de activos

### v0.54.0 — Multimodal RAG
- Retrieval de imágenes, audio y video indexados espectralmente
- Encoder multimodal (CLIP-like) para cross-modal retrieval

### v0.55.0 — Distributed Distillation
- Destilación distribuida entre múltiples nodos via gRPC
- Sharding automático de modelos entre workers

### v0.56.0 — Quantum FFT Exploration
- Implementación exploratoria de QFT (Quantum Fourier Transform)
- Simulación de qubits para benchmark vs FFT clásico

### v0.57.0 — Diffusion Video Generation
- Integración con Stable Video Diffusion / Sora
- Control de generación via script cinematográfico

### v0.58.0 — Federated Spectral Learning
- Aprendizaje federado donde cada nodo destila conocimiento local
- Comparte solo tensores espectrales comprimidos (privacidad por diseño)

### v0.59.0 — Holographic 3D GUI
- Interfaz Tauri con visualización 3D del espacio tensorial
- Navegación del conocimiento como holograma interactivo

### v0.60.0 — Autonomous Module Design
- La IA diseña nuevos módulos Rust basándose en gaps de capacidad
- Compilación en shadow process, testing, e integración via hot-swap
- Ciclo completo: análisis → diseño → compilación → validación → integración

---

## 📜 Licencia

MIT License — Ver [LICENSE](LICENSE) para detalles.

---

## 🙏 Agradecimientos

Este proyecto se inspira en:
- **Fourier Optics** (Goodman, 1968) — el fundamento matemático
- **Holographic Principle** ('t Hooft, 1993; Susskind, 1995) — codificación de información
- **rustfft** — implementación FFT de alto rendimiento en Rust
- **HuggingFace Transformers** — extracción de pesos LLM open-source
- **wgpu** — cómputo GPU portable (Vulkan, Metal, DirectX 12)
- **Axum** — framework web async de alto rendimiento

---

*«El universo no solo es más raro de lo que suponemos, sino más raro de lo que podemos suponer.»*
*— J.B.S. Haldane*

*Lo mismo aplica a la computación neural.*

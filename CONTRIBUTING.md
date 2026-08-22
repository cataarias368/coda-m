# ═══════════════════════════════════════════════════════════════════════
#  CODA MATRIX VISUAL AI — Contributing Guide
# ═══════════════════════════════════════════════════════════════════════

Thank you for your interest in contributing to Coda Matrix Visual AI.

## Development Setup

### Prerequisites

- **Rust** 1.75+ via [rustup](https://rustup.rs)
- **Python** 3.10+
- **Make** (optional, for unified commands)

### Quick Start

```bash
git clone https://github.com/cataarias368/imagen-ai.git
cd imagen-ai

# Build and test
make all

# Or manually:
cd core_engine
cargo build
cargo test
```

## Code Structure

```
core_engine/src/
├── lib.rs              — Public API exports
├── fourier_engine.rs   — Core FFT inference engine
├── secure_memory.rs    — Zeroizing secure tensor buffers
└── main.rs             — Benchmark runner & demo

distillation/scripts/
├── extract_weights.py  — Holographic distillation pipeline
└── analyze_tensors.py  — Knowledge base analysis & quality scoring
```

## Code Standards

### Rust

- Run `cargo fmt --all` before committing
- Run `cargo clippy --all-targets -- -D warnings` — zero warnings allowed
- All public functions must have doc comments
- New features must include tests in the same module (`#[cfg(test)]`)

### Python

- Follow PEP 8 (enforced by `ruff`)
- Use type hints for all function signatures
- Docstrings required for all public functions (Google style)

## Pull Request Process

1. Fork the repository
2. Create a feature branch: `git checkout -b feat/my-feature`
3. Make changes and ensure all tests pass: `make test`
4. Run linting: `make lint`
5. Commit with conventional commits: `feat:`, `fix:`, `docs:`, `refactor:`
6. Push and open a PR against `main`

## Architecture Notes

The core engine uses **FFT-based optical cross-correlation** instead of traditional
matrix multiplication. When modifying the engine:

- **Never** change the normalization in `ifft_2d_layer` without running the
  round-trip test (FFT → multiply → IFFT should recover the convolution)
- **Always** benchmark changes against the spatial baseline to verify no regressions
- The `SecureTensorBuffer` zeroization is security-critical — do not bypass it

## License

By contributing, you agree that your contributions will be licensed under the MIT License.

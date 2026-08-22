# ═══════════════════════════════════════════════════════════════════════
#  CODA MATRIX VISUAL AI — Makefile
#  Unified build, test, benchmark, and distillation commands
# ═══════════════════════════════════════════════════════════════════════

.PHONY: all build release test bench run distill clean fmt lint

# Default target
all: build test

# ── Rust Core Engine ────────────────────────────────────────────────────

build:              ## Debug build (fast compile)
	cd core_engine && cargo build

release:            ## Release build (optimized, LTO)
	cd core_engine && cargo build --release

test:               ## Run all Rust tests
	cd core_engine && cargo test --verbose

bench:              ## Run Criterion benchmarks
	cd core_engine && cargo bench

run: release        ## Run the demo + benchmark suite
	cd core_engine && cargo run --release

# ── Python Distillation ─────────────────────────────────────────────────

distill-gpt2:       ## Distill GPT-2 (lightweight test)
	cd distillation && pip install -q -r requirements.txt && \
	python scripts/extract_weights.py --model gpt2

distill-llama:      ## Distill LLaMA-3 8B (needs ~16GB RAM)
	cd distillation && pip install -q -r requirements.txt && \
	python scripts/extract_weights.py --model meta-llama/Meta-Llama-3-8B --max-dim 1024

distill-mistral:    ## Distill Mistral 7B (needs ~14GB RAM)
	cd distillation && pip install -q -r requirements.txt && \
	python scripts/extract_weights.py --model mistralai/Mistral-7B-v0.3 --max-dim 1024

# ── Code Quality ────────────────────────────────────────────────────────

fmt:                ## Format Rust code
	cd core_engine && cargo fmt --all

lint:               ## Lint with Clippy + ruff
	cd core_engine && cargo clippy --all-targets -- -D warnings
	cd distillation && pip install -q ruff && ruff check scripts/

# ── Cleanup ─────────────────────────────────────────────────────────────

clean:              ## Remove build artifacts
	cd core_engine && cargo clean
	rm -rf knowledge_base/*.npy knowledge_base/*.png knowledge_base/*.bin
	find . -type d -name __pycache__ -exec rm -rf {} +

# ── Help ────────────────────────────────────────────────────────────────

help:               ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

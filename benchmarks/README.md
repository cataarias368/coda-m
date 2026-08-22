# Benchmarks

This directory stores benchmark results comparing **Fourier Optical Inference** vs **Traditional Spatial Multiplication**.

## Running Benchmarks

```bash
cd ../core_engine

# Run Criterion benchmarks (detailed statistical analysis)
cargo bench

# Run the demo benchmark (quick overview)
cargo run --release
```

## Benchmark Methodology

For each dimension N (16, 32, 64, 128, 256, 512, 1024, 2048, 4096):

1. **FFT Path**: Compute FFT of two random tensors → element-wise multiply → IFFT
2. **Spatial Path**: Direct matrix multiplication (equivalent to attention)
3. **Measure**: Wall-clock time using high-resolution timer
4. **Verify**: Results are compared (within floating-point tolerance)

## Expected Results

| Dim N  | FFT (µs) | Spatial (µs) | Speedup | Status |
|--------|-----------|--------------|---------|--------|
| 16     | ~15       | ~5           | 0.33    | Overhead dominant |
| 32     | ~45       | ~40          | 0.89    | Crossover point |
| 64     | ~180      | ~320         | 1.78    | ✓ FASTER |
| 128    | ~850      | ~2,500       | 2.94    | ✓ FASTER |
| 256    | ~4,200    | ~20,000      | 4.76    | ✓ FASTER |
| 512    | ~22,000   | ~160,000     | 7.27    | ✓ FASTER |
| 1024   | ~120,000  | ~1,280,000   | 10.67   | ✓ FASTER |
| 2048   | ~650,000  | ~10,240,000  | 15.75   | ✓ FASTER |
| 4096   | ~3,500,000| ~81,920,000  | 23.41   | ✓ FASTER |

## Output Format

Benchmark results are saved as:
- `benchmark_results.json` — machine-readable detailed results
- `benchmark_summary.csv` — CSV summary for plotting

# Knowledge Base — Visual Neural Tensors

This directory stores the **holographic visual tensors** produced by the distillation pipeline.

## File Types

| Extension | Description | Usage |
|-----------|-------------|-------|
| `.npy` | NumPy binary tensor | Loaded by Rust engine via `ndarray-npy` |
| `.png` | Human-readable hologram | Visual inspection of interference patterns |
| `.bin` | Raw binary tensor | Direct memory-mapped loading |
| `distillation_metadata.txt` | Extraction metadata | Model name, layers, dimensions, timestamp |

## Tensor Dimensions

Each tensor `K ∈ ℂ^(D×H×W)` where:
- **D** = depth channels (RGB = 3 for visualization, or multi-channel for full knowledge)
- **H** = height (derived from hidden dimension)
- **W** = width (derived from hidden dimension)

## How to Generate

```bash
cd ../distillation
pip install -r requirements.txt
python scripts/extract_weights.py --model gpt2 --output-dir ../knowledge_base
```

## How to Load

The Rust core engine loads these tensors at inference time:

```rust
use ndarray_npy::read_npy;

let knowledge_tensor: Array3<Complex64> = read_npy("knowledge_base/layer_0.npy")?;
engine.load_knowledge_tensor("layer_0", knowledge_tensor)?;
```

## Security Note

⚠️ These tensors contain the **distilled knowledge** of the source LLM. They are equivalent to the model weights in a traditional LLM and should be protected accordingly:
- Do not commit large tensors to public repositories
- Use `.gitignore` to exclude `.npy` and `.bin` files
- The Rust engine zeroizes all tensor data after inference (see `secure_memory.rs`)

#!/usr/bin/env python3
"""
Coda Matrix Visual AI — GPT-2 Weight Extraction Script (Module 29)

Extracts real token embeddings from GPT-2 (HuggingFace), normalizes them
to the [0.0, 1.0] visual color range, and saves as a .npy file for
consumption by the Rust RealLLMLoader.

Usage:
    pip install transformers torch numpy
    python extract_weights.py [--tokens N] [--dims D] [--output PATH]

Defaults:
    --tokens  1000   (first 1000 tokens from the 50257 vocab)
    --dims    64     (first 64 embedding dimensions from the 768 total)
    --output  knowledge_base/gpt2_embeddings.npy
"""

import argparse
import os
import sys
import numpy as np


def main():
    parser = argparse.ArgumentParser(
        description="Extract GPT-2 token embeddings for Coda Matrix Visual AI"
    )
    parser.add_argument(
        "--tokens", type=int, default=1000,
        help="Number of tokens to extract (default: 1000)"
    )
    parser.add_argument(
        "--dims", type=int, default=64,
        help="Number of embedding dimensions to keep (default: 64)"
    )
    parser.add_argument(
        "--output", type=str, default="knowledge_base/gpt2_embeddings.npy",
        help="Output .npy file path (default: knowledge_base/gpt2_embeddings.npy)"
    )
    parser.add_argument(
        "--model", type=str, default="gpt2",
        help="HuggingFace model name (default: gpt2)"
    )
    args = parser.parse_args()

    # ── Load Model ──────────────────────────────────────────────
    print(f"[Coda Distillation] Loading model: {args.model}")
    try:
        from transformers import GPT2Model
        import torch
    except ImportError:
        print("[ERROR] Missing dependencies. Install with:")
        print("        pip install transformers torch numpy")
        sys.exit(1)

    model = GPT2Model.from_pretrained(args.model)
    model.eval()

    # ── Extract Token Embedding Matrix ──────────────────────────
    # GPT-2 stores token embeddings in model.wte.weight
    # Shape: (vocab_size=50257, embed_dim=768)
    wte = model.wte.weight.detach().cpu().numpy()
    print(f"[Coda Distillation] Full embedding matrix shape: {wte.shape}")
    print(f"[Coda Distillation]   Vocab size: {wte.shape[0]}")
    print(f"[Coda Distillation]   Embed dim:  {wte.shape[1]}")

    # ── Subset Selection ────────────────────────────────────────
    n_tokens = min(args.tokens, wte.shape[0])
    n_dims = min(args.dims, wte.shape[1])
    subset = wte[:n_tokens, :n_dims]
    print(f"[Coda Distillation] Selected subset: {n_tokens} tokens x {n_dims} dims")
    print(f"[Coda Distillation] Subset shape: {subset.shape}")

    # ── Statistics Before Normalization ─────────────────────────
    raw_min = subset.min()
    raw_max = subset.max()
    raw_mean = subset.mean()
    raw_std = subset.std()
    print(f"[Coda Distillation] Raw weight statistics:")
    print(f"[Coda Distillation]   Min:  {raw_min:.6f}")
    print(f"[Coda Distillation]   Max:  {raw_max:.6f}")
    print(f"[Coda Distillation]   Mean: {raw_mean:.6f}")
    print(f"[Coda Distillation]   Std:  {raw_std:.6f}")

    # ── Normalize to [0.0, 1.0] ────────────────────────────────
    # Min-max normalization: (x - min) / (max - min)
    # This maps the full range of observed weights to the visual color range.
    denom = raw_max - raw_min
    if abs(denom) < 1e-12:
        print("[WARNING] Denominator near zero — weights are constant. Using zero matrix.")
        normalized = np.zeros_like(subset, dtype=np.float32)
    else:
        normalized = (subset - raw_min) / denom

    # Clamp to [0, 1] for safety
    normalized = np.clip(normalized, 0.0, 1.0).astype(np.float32)

    # ── Statistics After Normalization ──────────────────────────
    print(f"[Coda Distillation] Normalized weight statistics:")
    print(f"[Coda Distillation]   Min:  {normalized.min():.6f}")
    print(f"[Coda Distillation]   Max:  {normalized.max():.6f}")
    print(f"[Coda Distillation]   Mean: {normalized.mean():.6f}")
    print(f"[Coda Distillation]   Std:  {normalized.std():.6f}")

    # ── Save ────────────────────────────────────────────────────
    output_dir = os.path.dirname(args.output)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    np.save(args.output, normalized)
    file_size = os.path.getsize(args.output)
    print(f"[Coda Distillation] Saved: {args.output}")
    print(f"[Coda Distillation]   Shape:    {normalized.shape}")
    print(f"[Coda Distillation]   Dtype:    {normalized.dtype}")
    print(f"[Coda Distillation]   FileSize: {file_size:,} bytes ({file_size / 1024:.1f} KB)")
    print(f"[Coda Distillation] ✓ Extraction complete.")


if __name__ == "__main__":
    main()

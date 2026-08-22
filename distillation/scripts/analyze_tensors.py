"""
Coda Matrix Visual AI — Module 2: Tensor Analysis & Inspection

This script analyzes the holographic visual tensors in the knowledge base,
providing statistical summaries, interference pattern analysis, and quality
metrics for the distilled knowledge base.

Usage:
    python analyze_tensors.py --dir ../../knowledge_base
    python analyze_tensors.py --dir ../../knowledge_base --detailed
    python analyze_tensors.py --dir ../../knowledge_base --export-csv analysis.csv
"""

import argparse
import csv
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False


# ─── Analysis Functions ────────────────────────────────────────────────────

def analyze_tensor(tensor: np.ndarray, name: str) -> dict:
    """Compute comprehensive statistics for a visual neural tensor.
    
    Metrics include:
        - Shape and memory footprint
        - Per-channel statistics (mean, std, min, max, energy)
        - Cross-channel coherence (correlation between RGB layers)
        - Frequency content analysis (FFT magnitude spectrum)
        - Interference quality score
    
    Args:
        tensor: 3D numpy array of shape (depth, height, width)
        name: Layer name for reporting
        
    Returns:
        Dictionary of analysis metrics
    """
    depth, height, width = tensor.shape
    total_elements = tensor.size
    
    # Basic statistics
    stats = {
        "name": name,
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "size_mb": tensor.nbytes / (1024 * 1024),
        "total_elements": total_elements,
    }
    
    # Per-channel statistics
    channel_stats = []
    for z in range(depth):
        layer = tensor[z]
        channel_stats.append({
            "channel": z,
            "mean": float(np.mean(layer)),
            "std": float(np.std(layer)),
            "min": float(np.min(layer)),
            "max": float(np.max(layer)),
            "energy": float(np.sum(layer ** 2)),
            "dynamic_range": float(np.max(layer) - np.min(layer)),
            "entropy": _shannon_entropy(layer),
        })
    stats["channels"] = channel_stats
    
    # Cross-channel coherence (Pearson correlation between pairs)
    if depth >= 2:
        coherence = {}
        for i in range(depth):
            for j in range(i + 1, depth):
                flat_i = tensor[i].flatten()
                flat_j = tensor[j].flatten()
                corr = np.corrcoef(flat_i, flat_j)[0, 1]
                coherence[f"ch{i}_ch{j}"] = float(corr)
        stats["cross_channel_coherence"] = coherence
    
    # Frequency content analysis (2D FFT per channel)
    freq_stats = []
    for z in range(depth):
        layer = tensor[z]
        fft = np.fft.fft2(layer)
        magnitude_spectrum = np.abs(np.fft.fftshift(fft))
        
        # Energy concentration: what fraction of energy is in the top 10% of frequencies
        sorted_energies = np.sort(magnitude_spectrum.flatten())[::-1]
        total_energy = np.sum(sorted_energies ** 2)
        top_10_count = max(1, len(sorted_energies) // 10)
        top_10_energy = np.sum(sorted_energies[:top_10_count] ** 2)
        
        freq_stats.append({
            "channel": z,
            "spectral_centroid": float(np.mean(magnitude_spectrum)),
            "spectral_bandwidth": float(np.std(magnitude_spectrum)),
            "peak_frequency_magnitude": float(np.max(magnitude_spectrum)),
            "energy_concentration_ratio": float(top_10_energy / total_energy) if total_energy > 0 else 0.0,
        })
    stats["frequency"] = freq_stats
    
    # Interference quality score (0-100)
    # High quality = good dynamic range, low cross-channel redundancy, concentrated spectrum
    avg_dynamic_range = np.mean([cs["dynamic_range"] for cs in channel_stats])
    avg_energy_concentration = np.mean([fs["energy_concentration_ratio"] for fs in freq_stats])
    
    if depth >= 2:
        avg_coherence = np.mean([abs(v) for v in stats["cross_channel_coherence"].values()])
        coherence_penalty = avg_coherence * 25  # Penalize high redundancy
    else:
        coherence_penalty = 0
    
    quality = min(100, max(0,
        30 * min(1.0, avg_dynamic_range) +       # Dynamic range contribution
        40 * avg_energy_concentration +            # Spectral concentration
        30 * (1.0 - min(1.0, coherence_penalty / 25))  # Diversity bonus
    ))
    stats["interference_quality_score"] = round(float(quality), 2)
    
    return stats


def _shannon_entropy(layer: np.ndarray) -> float:
    """Compute Shannon entropy of a 2D array (quantized to 256 bins)."""
    hist, _ = np.histogram(layer.flatten(), bins=256, range=(0, 1), density=True)
    hist = hist[hist > 0]  # Remove zero bins
    return float(-np.sum(hist * np.log2(hist) * (1.0 / 256)))


def print_analysis_report(all_stats: list, detailed: bool = False) -> None:
    """Print a formatted analysis report to stdout."""
    print()
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║  CODA MATRIX — Knowledge Base Analysis Report                ║")
    print("╚══════════════════════════════════════════════════════════════╝")
    print()
    
    total_size = sum(s["size_mb"] for s in all_stats)
    total_elements = sum(s["total_elements"] for s in all_stats)
    avg_quality = np.mean([s["interference_quality_score"] for s in all_stats])
    
    print(f"  Tensors analyzed:    {len(all_stats)}")
    print(f"  Total knowledge:     {total_size:.2f} MB ({total_elements:,} elements)")
    print(f"  Average quality:     {avg_quality:.1f}/100")
    print()
    
    for stats in all_stats:
        print(f"  ┌─ {stats['name']}")
        print(f"  │  Shape: {stats['shape']}  |  Size: {stats['size_mb']:.2f} MB")
        print(f"  │  Quality Score: {stats['interference_quality_score']}/100")
        
        if detailed:
            for cs in stats["channels"]:
                ch_name = ["R", "G", "B"][cs["channel"]] if cs["channel"] < 3 else f"Ch{cs['channel']}"
                print(f"  │  {ch_name}: mean={cs['mean']:.4f}, std={cs['std']:.4f}, "
                      f"range=[{cs['min']:.4f}, {cs['max']:.4f}], energy={cs['energy']:.2f}")
            
            if "cross_channel_coherence" in stats:
                for pair, corr in stats["cross_channel_coherence"].items():
                    print(f"  │  Coherence {pair}: {corr:.4f}")
        
        print(f"  └─")
    
    print()
    print(f"  Quality Assessment:")
    if avg_quality >= 80:
        print(f"    ★★★ Excellent — Knowledge holograms have strong interference patterns")
    elif avg_quality >= 60:
        print(f"    ★★☆ Good — Holographic encoding is effective with minor issues")
    elif avg_quality >= 40:
        print(f"    ★☆☆ Fair — Consider re-distillation with different parameters")
    else:
        print(f"    ☆☆☆ Poor — Knowledge base needs significant improvement")
    print()


def export_csv(all_stats: list, path: Path) -> None:
    """Export analysis results as CSV."""
    rows = []
    for stats in all_stats:
        row = {
            "name": stats["name"],
            "shape": str(stats["shape"]),
            "size_mb": f"{stats['size_mb']:.4f}",
            "quality_score": stats["interference_quality_score"],
        }
        for cs in stats["channels"]:
            ch = cs["channel"]
            row[f"ch{ch}_mean"] = f"{cs['mean']:.6f}"
            row[f"ch{ch}_std"] = f"{cs['std']:.6f}"
            row[f"ch{ch}_energy"] = f"{cs['energy']:.4f}"
        rows.append(row)
    
    if rows:
        with open(str(path), "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"  CSV exported: {path}")


# ─── Main ─────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Coda Matrix — Knowledge Base Tensor Analysis"
    )
    parser.add_argument(
        "--dir", type=str, default=str(Path(__file__).parent.parent.parent / "knowledge_base"),
        help="Path to knowledge base directory"
    )
    parser.add_argument(
        "--detailed", action="store_true",
        help="Show per-channel statistics and coherence"
    )
    parser.add_argument(
        "--export-csv", type=str, default=None,
        help="Export results to CSV file"
    )
    
    args = parser.parse_args()
    kb_dir = Path(args.dir)
    
    if not kb_dir.exists():
        print(f"Error: Knowledge base directory not found: {kb_dir}")
        return
    
    # Find all .npy files
    npy_files = sorted(kb_dir.glob("*.npy"))
    if not npy_files:
        print(f"No .npy tensors found in {kb_dir}")
        print("Run distillation first: make distill-gpt2")
        return
    
    print(f"Found {len(npy_files)} tensors in {kb_dir}")
    
    # Analyze each tensor
    all_stats = []
    for npy_path in npy_files:
        tensor = np.load(str(npy_path))
        name = npy_path.stem
        stats = analyze_tensor(tensor, name)
        all_stats.append(stats)
    
    # Print report
    print_analysis_report(all_stats, detailed=args.detailed)
    
    # Export CSV if requested
    if args.export_csv:
        export_csv(all_stats, Path(args.export_csv))


if __name__ == "__main__":
    main()

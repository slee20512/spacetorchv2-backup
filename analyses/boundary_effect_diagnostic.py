#!/usr/bin/env python3
"""
Diagnostic: does excluding boundary neurons improve smoothness scores?

Tests orientation difference curves at multiple boundary exclusion margins
to quantify how much boundary neurons inflate curve[0].

Usage:
    python3 analyses/boundary_effect_diagnostic.py \
        --config configs/pipeline_bootstrap_tdann_nrounds20_lw01/taskonly_round0_quick.yaml \
        --layer layer2.0
"""

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent))

from spacetorch.configs import get_cfg
from spacetorch.variants import get_variant
from spacetorch.variants.positions import get_positions
from spacetorch.maps.sine_tissue import get_sine_tissue, METRIC_DICT
from spacetorch.utils import array_utils, spatial_utils_updated
from spacetorch.utils.spatial_utils import indices_within_limits

sys.path.insert(0, str(Path(__file__).parent))
from v1_preference_and_smoothness_updated import compute_ptp_values, N_REF_FINAL, get_parser

BOUNDARY_MARGINS_PCT = [0, 5, 10, 15, 20]
METRICS = list(METRIC_DICT.keys())  # ["angles", "sfs", "colors"]
HCW = 3.5


def get_interior_topk_mask(tissue, metric_name, margin_pct):
    """Interior units (outside the margin) intersected with top-N by PTP selectivity."""
    tissue.reset_unit_mask()
    all_pos = tissue._positions

    if margin_pct > 0:
        x_min, y_min = all_pos.min(axis=0)
        x_max, y_max = all_pos.max(axis=0)
        margin_x = (x_max - x_min) * margin_pct / 100
        margin_y = (y_max - y_min) * margin_pct / 100
        limits = [
            [x_min + margin_x, x_max - margin_x],
            [y_min + margin_y, y_max - margin_y],
        ]
        interior_idx = indices_within_limits(all_pos, limits)
    else:
        interior_idx = np.arange(len(all_pos))

    all_ptps = compute_ptp_values(tissue, metric_name)
    interior_ptps = all_ptps[interior_idx]
    keep_k = min(N_REF_FINAL, len(interior_idx))
    top_local = np.argsort(interior_ptps)[-keep_k:]
    return np.sort(interior_idx[top_local]), keep_k


def compute_curves(tissue, metric_name, margin_pct, num_samples=20, sample_size=5000):
    analysis_width = HCW * (4 / 3)
    max_dist = np.sqrt(2 * analysis_width**2) / 2
    bin_edges = np.linspace(0, max_dist, 10)
    midpoints = array_utils.midpoints_from_bin_edges(bin_edges)

    common = dict(
        num_samples=num_samples,
        sample_size=sample_size,
        bin_edges=bin_edges,
        verbose=False,
    )

    final_idx, n_kept = get_interior_topk_mask(tissue, metric_name, margin_pct)
    tissue.unit_mask = final_idx

    _, curves = tissue.metric_difference_over_distance(
        distance_cutoff=max_dist, shuffle=False, **common
    )
    _, chance_curves = tissue.metric_difference_over_distance(
        distance_cutoff=max_dist, shuffle=True, **common
    )

    chance_mean = np.nanmean(np.concatenate(chance_curves))
    norm_curves = [c / chance_mean for c in curves]
    smoos = [spatial_utils_updated.smoothness(c) for c in curves]

    return midpoints / HCW * 100, norm_curves, float(np.nanmean(smoos)), n_kept


def main():
    args = get_parser().parse_args()
    cfg = get_cfg(args)
    variant = get_variant(cfg.variant.name)
    variant.set_eval_cfg(cfg)
    variant.set_eval_model(cfg)

    model = variant.eval_model
    is_tdann = "tdann" in cfg.name
    positions = get_positions(cfg, rescale=is_tdann)[args.layer]

    save_dir = Path(cfg.output_dir) / args.layer
    save_dir.mkdir(parents=True, exist_ok=True)

    tissue = get_sine_tissue(
        cfg.name,
        model,
        positions,
        layer=args.layer,
        output_dir=save_dir,
        normalize_to_ringach_firing_rates=is_tdann,
        smooth_orientation_tuning_curves=False,
    )

    colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(BOUNDARY_MARGINS_PCT)))
    n_metrics = len(METRICS)
    fig, axes = plt.subplots(2, n_metrics, figsize=(4 * n_metrics, 7), constrained_layout=True)

    all_smoothness = {m: [] for m in METRICS}

    for metric_name, ax_curve, ax_bar in zip(METRICS, axes[0], axes[1]):
        print(f"\n=== {metric_name} ===")
        print(f"{'Margin':>8}  {'N kept':>8}  {'Smoothness':>12}")
        print("-" * 32)

        for margin, color in zip(BOUNDARY_MARGINS_PCT, colors):
            distances, norm_curves, smoo, n_kept = compute_curves(
                tissue, metric_name, margin
            )
            all_smoothness[metric_name].append(smoo)
            print(f"{margin:>7}%  {n_kept:>8}  {smoo:>12.4f}")

            mean_c = np.nanmean(norm_curves, axis=0)
            se_c = np.nanstd(norm_curves, axis=0)
            ax_curve.plot(distances, mean_c, color=color, label=f"{margin}%")
            ax_curve.fill_between(distances, mean_c - se_c, mean_c + se_c,
                                  alpha=0.2, color=color)

        ax_curve.axhline(1.0, color="gray", linestyle="--", linewidth=0.8)
        ax_curve.set_xlabel("Pairwise Distance (% hcw)", fontsize=9)
        ax_curve.set_ylabel(f"Normalized Δ {metric_name}", fontsize=9)
        ax_curve.set_title(metric_name, fontsize=10)
        ax_curve.legend(title="Margin excluded", fontsize=7)

        bars = ax_bar.bar(
            [f"{m}%" for m in BOUNDARY_MARGINS_PCT],
            all_smoothness[metric_name],
            color=colors,
        )
        for bar, v in zip(bars, all_smoothness[metric_name]):
            ax_bar.text(bar.get_x() + bar.get_width() / 2, v + 0.005,
                        f"{v:.3f}", ha="center", fontsize=7)
        ax_bar.set_xlabel("Boundary margin excluded", fontsize=9)
        ax_bar.set_ylabel("Smoothness", fontsize=9)
        ax_bar.set_ylim(0, 1)

    fig.suptitle(
        f"Boundary effect diagnostic\n{cfg.name} | {args.layer}",
        fontsize=11,
    )
    out_path = save_dir / "boundary_effect_diagnostic.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()

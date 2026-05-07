"""
VTC selectivity + smoothness report for two MoCo v2 ResNet-50 configs.

Usage (from spacetorchv2/ dir):
    python analyses/vtc_selectivity_report.py

Prints per-category selectivity (mean t-stat, std, % selective units with t>1)
and map smoothness for each config at the requested layer.
"""

import sys
import types
from pathlib import Path

import numpy as np
from numpy.random import default_rng
from omegaconf import OmegaConf
from scipy.spatial.distance import pdist, squareform

# make sure spacetorch is importable
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from spacetorch.variants.mocov2_resnet import MoCov2ResNet
from spacetorch.variants.positions import get_positions
from spacetorch.datasets.floc import DOMAIN_CONTRASTS
from spacetorch.maps.floc_tissue import get_floc_responses, get_floc_tissue
from spacetorch.utils import array_utils, spatial_utils

# ──────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────

CONFIGS = [
    REPO_ROOT / "configs/resnet50_mocov2_imagenet/swapon_imagenet_swapseed0.yaml",
    REPO_ROOT / "configs/resnet50_mocov2_mixup/swapon_mixup_good_1k_seed1_swapseed0.yaml",
]

LAYER = "layer4.0"

CONTRAST_ORDER = ["Faces", "Bodies", "Characters", "Places", "Objects"]

# smoothness params (same as vtc_selectivity_smoothness_v2.py)
NUM_SAMPLES  = 25
N_BINS       = 10
DIST_CUTOFF  = 60.0   # mm
BIN_EDGES    = np.linspace(0, DIST_CUTOFF, N_BINS)


# ──────────────────────────────────────────────────────────────
# Monkey-patched category_smoothness (removes mean_response > 0.5 filter)
# ──────────────────────────────────────────────────────────────

def _category_smoothness_no_filter(
    self,
    contrast,
    num_samples=500,
    sample_size=500,
    distance_cutoff=60.0,
    bin_edges=None,
    shuffle=False,
):
    rng = default_rng(seed=424)
    sel = self.responses.selectivity(contrast.on_categories)
    profiles = []
    for _ in range(num_samples):
        indices = rng.choice(
            np.arange(len(self.positions)), size=(sample_size,), replace=False
        )
        subset_sel = sel[indices]
        subset_sel_expanded = subset_sel[:, np.newaxis]
        sel_diff = np.abs(subset_sel_expanded - subset_sel_expanded.T)
        diff = array_utils.lower_tri(sel_diff)
        distances = array_utils.lower_tri(
            squareform(pdist(self.positions[indices]))
        )
        dist_mask = np.nonzero(distances <= distance_cutoff)[0]
        distances = distances[dist_mask]
        if shuffle:
            rng.shuffle(distances)
        means, _spreads, bin_edges_out = spatial_utils.agg_by_distance(
            distances, diff[dist_mask], num_bins=20, bin_edges=bin_edges
        )
        profiles.append(means)
    stacked_profiles = np.stack(profiles)
    return bin_edges_out, stacked_profiles


# ──────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────

def load_model(cfg):
    """Load a MoCov2ResNet eval model from a config."""
    variant = MoCov2ResNet()
    variant.set_eval_cfg(cfg)
    variant.set_eval_model(cfg)
    return variant.eval_model


def selectivity_summary(responses, contrasts):
    """
    Returns a dict:  contrast_name -> {mean_tstat, std_tstat, pct_selective}
    where pct_selective = fraction of units with t-stat > 1.
    """
    summary = {}
    contrast_dict = {c.name: c for c in contrasts}
    for name in CONTRAST_ORDER:
        c = contrast_dict[name]
        tstat = responses.selectivity(c.on_categories)
        summary[name] = {
            "mean_tstat":     float(np.mean(tstat)),
            "std_tstat":      float(np.std(tstat)),
            "median_tstat":   float(np.median(tstat)),
            "pct_selective":  float(100.0 * np.mean(tstat > 1.0)),
        }
    return summary


def smoothness_summary(floc_tissue):
    """
    Returns a dict:  contrast_name -> smoothness_score (mean across samples)
    Uses the normalised-by-chance formula from vtc_selectivity_smoothness_v2.py:
        score = max(0, 1 - normalised_curve[first_bin])
    Also prints the raw spatial_utils.smoothness() value on the mean curve.
    """
    # patch out the activation-scale filter
    floc_tissue.category_smoothness = types.MethodType(
        _category_smoothness_no_filter, floc_tissue
    )

    contrast_dict = {c.name: c for c in DOMAIN_CONTRASTS}
    results = {}

    for name in CONTRAST_ORDER:
        contrast = contrast_dict[name]
        common = dict(
            contrast=contrast,
            num_samples=NUM_SAMPLES,
            bin_edges=BIN_EDGES,
            distance_cutoff=DIST_CUTOFF,
        )
        try:
            _, curves       = floc_tissue.category_smoothness(**common)
            _, chance_curves = floc_tissue.category_smoothness(**common, shuffle=True)
        except (ValueError, Exception) as e:
            print(f"    [smoothness] {name}: skipped ({e})")
            continue

        chance_mean = np.nanmean(np.stack(chance_curves), axis=0)
        norm_curves = curves / chance_mean[np.newaxis, :]

        # per-sample score (v2 formula)
        v2_scores = [max(0.0, 1.0 - float(c[0])) for c in norm_curves]

        # spatial_utils formula on the mean normalised curve
        mean_curve = np.nanmean(norm_curves, axis=0)
        su_score   = spatial_utils.smoothness(mean_curve)

        results[name] = {
            "v2_score_mean": float(np.mean(v2_scores)),
            "v2_score_std":  float(np.std(v2_scores)),
            "su_score":      float(su_score),
        }

    return results


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────

def run_config(cfg_path: Path):
    cfg = OmegaConf.load(cfg_path)
    model_name = cfg.name
    print(f"\n{'='*70}")
    print(f"  Config : {cfg_path.name}")
    print(f"  Model  : {model_name}")
    print(f"  Layer  : {LAYER}")
    print(f"{'='*70}")

    # ── 1. load model ──────────────────────────────────────────
    print("\n[1/3] Loading model …")
    model = load_model(cfg)

    # ── 2. extract fLoc responses ──────────────────────────────
    print("[2/3] Extracting fLoc responses …")
    responses = get_floc_responses(model, [LAYER], verbose=True)

    # ── 3. selectivity ────────────────────────────────────────
    print("\n[3/3] Selectivity per category (t-statistic vs. all other categories)\n")
    sel = selectivity_summary(responses, DOMAIN_CONTRASTS)

    header = f"  {'Category':<12}  {'Mean t':>8}  {'Std t':>8}  {'Median t':>9}  {'% sel (t>1)':>12}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for name in CONTRAST_ORDER:
        s = sel[name]
        print(
            f"  {name:<12}  {s['mean_tstat']:>8.3f}  {s['std_tstat']:>8.3f}"
            f"  {s['median_tstat']:>9.3f}  {s['pct_selective']:>11.1f}%"
        )

    # ── 4. smoothness (optional, needs positions) ─────────────
    pos_dir = Path(cfg.spatial_loss.position_dir)
    if not pos_dir.exists():
        print(f"\n[Smoothness] Skipping – position dir not found:\n  {pos_dir}")
        return

    print(f"\n[Smoothness] Loading positions from {pos_dir.name} …")
    try:
        positions = get_positions(cfg, rescale=False)
        layer_pos = positions[LAYER]
    except Exception as e:
        print(f"[Smoothness] Skipping – could not load positions: {e}")
        return

    # need a cache dir
    cache_dir = Path(cfg.output_dir) / LAYER
    cache_dir.mkdir(parents=True, exist_ok=True)

    floc_tissue = get_floc_tissue(
        model_name, model, layer_pos,
        layer=LAYER, output_dir=cache_dir,
    )
    if floc_tissue is None:
        print("[Smoothness] Skipping – get_floc_tissue returned None")
        return

    smoo = smoothness_summary(floc_tissue)
    print("\n  Smoothness of VTC-like selectivity maps")
    print(f"  {'Category':<12}  {'v2 score (mean±std)':>22}  {'spatial_utils score':>20}")
    print("  " + "-" * 60)
    for name in CONTRAST_ORDER:
        if name not in smoo:
            print(f"  {name:<12}  {'N/A':>22}  {'N/A':>20}")
            continue
        s = smoo[name]
        v2_str = f"{s['v2_score_mean']:.3f} ± {s['v2_score_std']:.3f}"
        print(f"  {name:<12}  {v2_str:>22}  {s['su_score']:>20.3f}")

    print()


if __name__ == "__main__":
    for cfg_path in CONFIGS:
        run_config(Path(cfg_path))

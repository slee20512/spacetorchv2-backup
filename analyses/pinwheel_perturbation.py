#!/usr/bin/env python
# ============================================================
# Perturbation robustness analysis for a single model
# ============================================================

import os
import sys
import argparse
import time
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist

# ---------------------------------------------------------------------
# spacetorch imports
# ---------------------------------------------------------------------
os.chdir('/ccn2/u/seojinl/spacetorchv2')
sys.path.append('/ccn2/u/seojinl/spacetorchv2')

from spacetorch.configs import get_cfg
from spacetorch.variants import get_variant
from spacetorch.variants.positions import get_positions
from spacetorch.datasets.sine_gratings import SineGrating2019
from spacetorch.maps.sine_tissue import get_sine_tissue

import math
import numpy as np
from spacetorch.maps.smoother import KernelParams
from spacetorch.utils.spatial_utils import indices_within_limits


def smooth_orientation_map(
    tissue,
    angle_metric,
    final_width,
    final_stride,
    verbose=False,
):
    """
    Bias-free smoothing of orientation preference using double-angle vectors.

    Returns
    -------
    theta_map : (H, W) ndarray
        Preferred orientation in degrees [0, 180), NaN where undefined
    R_map : (H, W) ndarray
        Resultant length (selectivity)
    """

    # unit positions and preferred angles
    positions = tissue.positions
    angles_deg = tissue.get_preferences(angle_metric)
    theta = np.deg2rad(angles_deg)

    # double-angle representation
    cos2 = np.cos(2 * theta)
    sin2 = np.sin(2 * theta)

    # grid definition (mirrors get_smoothed_map)
    kp = KernelParams(width=final_width, stride=final_stride)

    minx, miny = np.min(positions, axis=0)
    maxx, maxy = np.max(positions, axis=0)

    num_x = int(math.floor((maxx - kp.width) / kp.stride))
    num_y = int(math.floor((maxy - kp.width) / kp.stride))

    x_bin_starts = np.linspace(minx, maxx - kp.width, num_x)
    y_bin_starts = np.linspace(miny, maxy - kp.width, num_y)

    theta_map = np.full((num_y, num_x), np.nan)
    R_map = np.zeros((num_y, num_x))

    for r in range(num_y):
        for c in range(num_x):
            x_start = x_bin_starts[c]
            y_start = y_bin_starts[num_y - 1 - r]  # match spacetorch convention

            xlims = [x_start, x_start + kp.width]
            ylims = [y_start, y_start + kp.width]

            idx = indices_within_limits(
                positions,
                [xlims, ylims],
                unit_limit=None,
            )

            if len(idx) == 0:
                continue

            z_mean = np.mean(cos2[idx]) + 1j * np.mean(sin2[idx])
            R = np.abs(z_mean)

            R_map[r, c] = R

            theta_pref = 0.5 * np.angle(z_mean)
            theta_map[r, c] = np.mod(np.rad2deg(theta_pref), 180)

    if verbose:
        print(f"[smooth_orientation_map] valid pixels: {np.isfinite(theta_map).sum()}")

    return theta_map, R_map


import numpy as np
from skimage.measure import label
from typing import List

from spacetorch.datasets.sine_gratings import SineGrating2019
from spacetorch.maps.sine_tissue import get_smoothed_map

angle_metric = SineGrating2019.get_metrics(as_dict=True)["angles"]
_BACKGROUND_CLUSTER = 0

def circdiff(x, y):
    raw = x - y
    raw = (raw + 90) % 180 - 90
    return raw

def increments(angles):
    return [circdiff(angles[i + 1], angles[i]) for i in range(len(angles) - 1)]

def neighbors_ok_8(R_map, xi, yi, Rmin):
    H, W = R_map.shape
    if xi <= 0 or yi <= 0 or xi >= W - 1 or yi >= H - 1:
        return False

    neigh = [
        R_map[yi-1, xi-1], R_map[yi-1, xi], R_map[yi-1, xi+1],
        R_map[yi,   xi-1],                   R_map[yi,   xi+1],
        R_map[yi+1, xi-1], R_map[yi+1, xi], R_map[yi+1, xi+1],
    ]
    return np.all(np.asarray(neigh) >= Rmin)

class PinwheelDetector:
    """
    Single authoritative pinwheel detector.
    - No R masking during smoothing
    - R and ratio thresholds applied during detection
    """

    def __init__(self, tissue, width=1.5, stride=0.45, verbose=False):
        self.tissue = tissue

        # orientation map (NO thresholding)
        self.theta, self.selectivity = smooth_orientation_map(
            tissue,
            angle_metric,
            final_width=width,
            final_stride=stride,
            verbose=verbose,
        )


        self._compute_winding_and_ratio()

    def _compute_winding_and_ratio(self):
        H, W = self.theta.shape
        self.winding = np.zeros_like(self.theta)
        self.ratio = np.zeros_like(self.theta)

        eps = 1e-12

        for y in range(1, H - 1):
            for x in range(1, W - 1):
                vals = [
                    self.theta[y-1, x-1], self.theta[y-1, x], self.theta[y-1, x+1],
                    self.theta[y,   x+1],
                    self.theta[y+1, x+1], self.theta[y+1, x], self.theta[y+1, x-1],
                    self.theta[y,   x-1],
                ]

                incs = np.radians(increments(vals))
                self.winding[y, x] = np.sum(incs) / (2 * np.pi)

                abs_inc = np.abs(incs)
                self.ratio[y, x] = abs_inc.max() / (abs_inc.mean() + eps)

    def detect_pinwheels(
        self,
        Rmin=0.03,
        ratio_thresh=3.5,
        winding_thresh=0.3,
        min_px_count=2,
        reject_opposite_adjacent=False,
    ):
        """
        Detect and filter pinwheels in one step.
        """

        pos_mask = (self.winding > winding_thresh)
        neg_mask = (self.winding < -winding_thresh)

        pos_mask &= (self.ratio < ratio_thresh)
        neg_mask &= (self.ratio < ratio_thresh)

        pos_lbl = label(pos_mask, connectivity=2)
        neg_lbl = label(neg_mask, connectivity=2)

        self.centers = []
        self.signs = []

        for lbl_map, sign in [(pos_lbl, +1), (neg_lbl, -1)]:
            for lab in np.unique(lbl_map):
                if lab == _BACKGROUND_CLUSTER:
                    continue

                mask = lbl_map == lab
                if mask.sum() < min_px_count:
                    continue

                ys, xs = np.where(mask)
                cx, cy = int(xs.mean()), int(ys.mean())

                if not neighbors_ok_8(self.selectivity, cx, cy, Rmin):
                    continue

                self.centers.append((cx, cy))
                self.signs.append(sign)

        return len(self.centers)



MODEL_REGISTRY = {
    "swin_tiny_a_moby_imagenet_swapopt_lwx1_1_0": {
        "config": "/ccn2/u/seojinl/spacetorchv2/configs/swin_tiny_a_moby_imagenet/swapopt_lwx1.yaml",
        "layer": "layers.1.blocks.0.attn_output",
    },
    "swin_tiny_a_moby_imagenet_swapopt_lwx1_1_1": {
        "config": "/ccn2/u/seojinl/spacetorchv2/configs/swin_tiny_a_moby_imagenet/swapopt_lwx1.yaml",
        "layer": "layers.1.blocks.1.attn_output",
    },
    "resnet50_mocov3_noswap_2_0": {
        "config": "/ccn2/u/seojinl/spacetorchv2/configs/resnet50_mocov3/taskonly.yaml",
        "layer": "layer2.0",
    },
    "resnet50_mocov3_noswap_2_1": {
        "config": "/ccn2/u/seojinl/spacetorchv2/configs/resnet50_mocov3/taskonly.yaml",
        "layer": "layer2.1",
    },
    "resnet50_mocov3_noswap_2_2": {
        "config": "/ccn2/u/seojinl/spacetorchv2/configs/resnet50_mocov3/taskonly.yaml",
        "layer": "layer2.2",
    },
    "resnet50_mocov3_swappedon_SG_2_0": {
        "config": "/ccn2/u/seojinl/spacetorchv2/configs/resnet50_mocov3/taskonly_swapon_SG.yaml",
        "layer": "layer2.0",
    },
    "resnet50_mocov3_swappedon_SG_2_1": {
        "config": "/ccn2/u/seojinl/spacetorchv2/configs/resnet50_mocov3/taskonly_swapon_SG.yaml",
        "layer": "layer2.1",
    },
    "resnet50_mocov3_swappedon_SG_2_2": {
        "config": "/ccn2/u/seojinl/spacetorchv2/configs/resnet50_mocov3/taskonly_swapon_SG.yaml",
        "layer": "layer2.2",
    },
    "resnet50_mocov3_swappedon_CappellRetWave_2_0": {
        "config": "/ccn2/u/seojinl/spacetorchv2/configs/resnet50_mocov3/taskonly_swapon_CappellRetWave_100c_10k_color.yaml",
        "layer": "layer2.0",
    },
    "resnet50_mocov3_swappedon_CappellRetWave_2_1": {
        "config": "/ccn2/u/seojinl/spacetorchv2/configs/resnet50_mocov3/taskonly_swapon_CappellRetWave_100c_10k_color.yaml",
        "layer": "layer2.1",
    },
    "resnet50_mocov3_swappedon_CappellRetWave_2_2": {
        "config": "/ccn2/u/seojinl/spacetorchv2/configs/resnet50_mocov3/taskonly_swapon_CappellRetWave_100c_10k_color.yaml",
        "layer": "layer2.2",
    },
    "resnet50_mocov3_swappedon_KimRetWave_2_0": {
        "config": "/ccn2/u/seojinl/spacetorchv2/configs/resnet50_mocov3/taskonly_swapon_KimRetWave_thin.yaml",
        "layer": "layer2.0",
    },
    "resnet50_mocov3_swappedon_KimRetWave_2_1": {
        "config": "/ccn2/u/seojinl/spacetorchv2/configs/resnet50_mocov3/taskonly_swapon_KimRetWave_thin.yaml",
        "layer": "layer2.1",
    },
    "resnet50_mocov3_swappedon_KimRetWave_2_2": {
        "config": "/ccn2/u/seojinl/spacetorchv2/configs/resnet50_mocov3/taskonly_swapon_KimRetWave_thin.yaml",
        "layer": "layer2.2",
    },
    "resnet50_mocov3_swappedon_mixup_2_0": {
        "config": "/ccn2/u/seojinl/spacetorchv2/configs/resnet50_mocov3/taskonly_swapon_mixup.yaml",
        "layer": "layer2.0",
    },      
    "resnet50_mocov3_swappedon_mixup_2_1": {
        "config": "/ccn2/u/seojinl/spacetorchv2/configs/resnet50_mocov3/taskonly_swapon_mixup.yaml",
        "layer": "layer2.1",
    },
    "resnet50_mocov3_swappedon_mixup_2_2": {
        "config": "/ccn2/u/seojinl/spacetorchv2/configs/resnet50_mocov3/taskonly_swapon_mixup.yaml",
        "layer": "layer2.2",
    },
    "resnet50_mocov3_swappedon_shaders_2_0": {
        "config": "/ccn2/u/seojinl/spacetorchv2/configs/resnet50_mocov3/taskonly_swapon_shaders.yaml",
        "layer": "layer2.0",
    },  
    "resnet50_mocov3_swappedon_shaders_2_1": {
        "config": "/ccn2/u/seojinl/spacetorchv2/configs/resnet50_mocov3/taskonly_swapon_shaders.yaml",
        "layer": "layer2.1",
    },
    "resnet50_mocov3_swappedon_shaders_2_2": {
        "config": "/ccn2/u/seojinl/spacetorchv2/configs/resnet50_mocov3/taskonly_swapon_shaders.yaml",
        "layer": "layer2.2",
    },
}

# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------
def load_v1_tissue(config_path, layer):
    cfg = get_cfg(argparse.Namespace(config=config_path, layer=layer, opts=[]))
    variant = get_variant(cfg.variant.name)
    variant.set_eval_cfg(cfg)
    variant.set_eval_model(cfg)

    model = variant.eval_model
    positions = get_positions(cfg, rescale=("tdann" in cfg.name))[layer]
    import torch
    torch.cuda.empty_cache()

    v1_tissue = get_sine_tissue(
        cfg.name,
        model.cpu(),   # <-- IMPORTANT
        positions,
        layer=layer,
        output_dir=Path(cfg.output_dir),
        smooth_orientation_tuning_curves=False,
        skip_cache=False,
    )

    return v1_tissue

# ---------------------------------------------------------------------
# Core analysis
# ---------------------------------------------------------------------
def run_perturbation_analysis(
    model_name,
    spec,
    output_dir,
    n_trials=8,
):
    """
    Monte-Carlo robustness of pinwheel counts under positional perturbations.
    """

    # -----------------------------
    # Reduced parameter grid
    # -----------------------------
    R_thresholds = np.linspace(0.0, 0.05, 5)
    ratio_thresholds = np.linspace(2.5, 4.0, 4)
    noise_levels = [0.05, 0.10, 0.20, 0.30]

    # Fixed smoothing
    width = 1.5
    stride = 0.45

    print(f"\n{'='*70}")
    print(f"MODEL: {model_name}")
    print(f"Trials per condition: {n_trials}")
    print(f"R thresholds: {R_thresholds}")
    print(f"Ratio thresholds: {ratio_thresholds}")
    print(f"Noise levels: {noise_levels}")
    print(f"Smoothing: width={width}, stride={stride}")
    print(f"{'='*70}\n")

    start_time = time.time()

    # -----------------------------
    # Load tissue
    # -----------------------------
    print("Loading tissue...")
    v1 = load_v1_tissue(spec["config"], spec["layer"])
    original_positions = v1.positions.copy()
    n_units = len(original_positions)
    print(f"Loaded {n_units} units")

    # Typical spacing for noise scaling
    typical_spacing = np.median(pdist(original_positions))
    print(f"Typical unit spacing: {typical_spacing:.4f}\n")

    results = []

    # -----------------------------
    # Loop
    # -----------------------------
    total_cases = (
        len(R_thresholds)
        * len(ratio_thresholds)
        * len(noise_levels)
    )
    case_idx = 0

    # Cache baseline per (R, ratio)
    baseline_cache = {}

    for R_th in R_thresholds:
        for ratio_th in ratio_thresholds:

            # -----------------------------
            # Baseline (no perturbation)
            # -----------------------------
            pindet_base = PinwheelDetector(
                v1,
                width=width,
                stride=stride,
            )
            n_baseline = pindet_base.detect_pinwheels(
                Rmin=R_th,
                ratio_thresh=ratio_th,
            )
            baseline_cache[(R_th, ratio_th)] = n_baseline

            for noise_level in noise_levels:
                case_idx += 1
                t0 = time.time()

                counts = []

                for trial in range(n_trials):
                    noise = np.random.randn(*original_positions.shape)
                    noise *= noise_level * typical_spacing
                    v1.positions = original_positions + noise

                    pindet = PinwheelDetector(
                        v1,
                        width=width,
                        stride=stride,
                    )
                    n_pw = pindet.detect_pinwheels(
                        Rmin=R_th,
                        ratio_thresh=ratio_th,
                    )
                    counts.append(n_pw)

                # restore positions
                v1.positions = original_positions

                counts = np.asarray(counts)

                mean_cnt = counts.mean()
                std_cnt = counts.std()
                cv_cnt = std_cnt / (mean_cnt + 1e-9)

                rel_change = np.abs(counts - n_baseline) / (n_baseline + 1e-9)

                results.append({
                    "model": model_name,
                    "R_th": R_th,
                    "ratio_th": ratio_th,
                    "noise_level": noise_level,
                    "baseline_count": n_baseline,
                    "mean_perturbed_count": mean_cnt,
                    "std_perturbed_count": std_cnt,
                    "cv_perturbed": cv_cnt,
                    "mean_relative_change": rel_change.mean(),
                    "max_relative_change": rel_change.max(),
                })

                elapsed_total = time.time() - start_time
                avg_time = elapsed_total / case_idx if case_idx > 0 else 0.0
                remaining = avg_time * (total_cases - case_idx)

                print(
                    f"[{case_idx:3d}/{total_cases}] "
                    f"({100*case_idx/total_cases:5.1f}%) | "
                    f"R={R_th:.3f}, ratio={ratio_th:.2f}, noise={noise_level:.2f} | "
                    f"base={n_baseline:4d}, mean={mean_cnt:6.1f}, CV={cv_cnt:.3f} | "
                    f"ETA {remaining/60:.1f} min"
                )


    # -----------------------------
    # Save
    # -----------------------------
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(results)
    csv_path = output_dir / f"{model_name}_perturbation.csv"
    df.to_csv(csv_path, index=False)

    total_time = time.time() - start_time

    print(f"\n{'='*70}")
    print(f"✓ Finished in {total_time/60:.1f} minutes")
    print(f"✓ Saved: {csv_path}")
    print(f"{'='*70}\n")

    return df

# ---------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Model name from MODEL_REGISTRY",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/ccn2/u/seojinl/spacetorchv2/pinwheel_analysis/perturbation",
    )
    parser.add_argument(
        "--n_trials",
        type=int,
        default=8,
    )

    args = parser.parse_args()

    if args.model not in MODEL_REGISTRY:
        print("Error: model not found.\nAvailable models:")
        for k in MODEL_REGISTRY:
            print("  ", k)
        sys.exit(1)

    print(f"Starting at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    run_perturbation_analysis(
        args.model,
        MODEL_REGISTRY[args.model],
        args.output_dir,
        n_trials=args.n_trials,
    )
    print(f"Done at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

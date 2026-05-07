# save as: run_robustness_single_model.py
import os
import sys
os.chdir('/ccn2/u/seojinl/spacetorchv2')
sys.path.append('/ccn2/u/seojinl/spacetorchv2')

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
import time
import pickle

from spacetorch.configs import get_cfg
from spacetorch.variants import get_variant
from spacetorch.variants.positions import get_positions
from spacetorch.datasets.sine_gratings import SineGrating2019
from spacetorch.maps.sine_tissue import get_sine_tissue

# # Import your detector code
# from pinwheel_detector import (
#     PinwheelDetector, 
#     density_fixed_spacing,
#     angle_metric,
# )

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

# fixed hypercolumn spacing
def density_fixed_spacing(n_pw, v1_tissue, lam_mm=3.5):
    edge = np.ptp(v1_tissue.positions)
    n_hcol = edge / lam_mm
    return n_pw / (n_hcol ** 2)

# FFT-derived spacing
def density_fft_spacing(n_pw, v1_tissue, lam_mm):
    edge = np.ptp(v1_tissue.positions)
    n_hcol = edge / lam_mm
    return n_pw / (n_hcol ** 2)

# FFT-based column spacing estimator
import numpy as np

def _radial_profile(power2d, bin_edges):
    H, W = power2d.shape
    cy, cx = (H - 1) / 2.0, (W - 1) / 2.0
    yy, xx = np.indices((H, W))
    rr = np.sqrt((yy - cy)**2 + (xx - cx)**2)

    prof = np.zeros(len(bin_edges) - 1, dtype=float)
    for i in range(len(bin_edges) - 1):
        m = (rr >= bin_edges[i]) & (rr < bin_edges[i + 1])
        prof[i] = power2d[m].mean() if np.any(m) else np.nan
    return prof

def estimate_column_spacing_from_fft(
    theta_deg,
    stride_mm,
    rmin=2,
    rmax_frac=0.45,
):
    """
    Estimate orientation column spacing λ via FFT peak of exp(i·2θ).

    Parameters
    ----------
    theta_deg : (H,W) ndarray
        Orientation preference in degrees [0,180), may contain NaNs
    stride_mm : float
        Spatial sampling of the map (same physical units as tissue positions)
    rmin : int
        Ignore lowest-frequency bins
    rmax_frac : float
        Ignore outer fraction of FFT radius (edge noise)

    Returns
    -------
    lam_mm : float
        Estimated column spacing
    peak_freq : float
        Peak spatial frequency (cycles / mm)
    radial_power : ndarray
    freqs : ndarray
    """

    H, W = theta_deg.shape
    valid = ~np.isnan(theta_deg)

    if valid.sum() == 0:
        return np.nan, np.nan, None, None

    # fill NaNs
    theta = theta_deg.copy()
    theta[~valid] = np.nanmean(theta[valid])

    # double-angle field
    z = np.exp(1j * 2 * np.deg2rad(theta))
    z -= np.mean(z)

    # window
    wy = np.hanning(H)
    wx = np.hanning(W)
    z *= wy[:, None] * wx[None, :]

    # FFT power
    F = np.fft.fftshift(np.fft.fft2(z))
    P = np.abs(F) ** 2

    # radial bins
    rmax = int(rmax_frac * min(H, W) / 2)
    bins = np.arange(0, rmax + 1)
    radial_power = _radial_profile(P, bins)

    # frequency axis
    N = min(H, W)
    df = 1.0 / (N * stride_mm)
    r_centers = 0.5 * (bins[:-1] + bins[1:])
    freqs = r_centers * df

    # suppress DC
    rp = radial_power.copy()
    rp[:rmin] = np.nan

    peak_idx = np.nanargmax(rp)
    peak_freq = freqs[peak_idx]

    lam_mm = 1.0 / peak_freq if peak_freq > 0 else np.nan

    return lam_mm, peak_freq, radial_power, freqs



def load_v1_tissue(config_path, layer):
    cfg = get_cfg(argparse.Namespace(config=config_path, layer=layer, opts=[]))
    variant = get_variant(cfg.variant.name)
    variant.set_eval_cfg(cfg)
    variant.set_eval_model(cfg)

    model = variant.eval_model
    positions = get_positions(cfg, rescale=("tdann" in cfg.name))[layer]

    v1_tissue = get_sine_tissue(
        cfg.name,
        model,
        positions,
        layer=layer,
        output_dir=Path(cfg.output_dir),
        smooth_orientation_tuning_curves=False,
        skip_cache=False,
    )
    return v1_tissue


def analyze_single_model(model_name, spec, output_dir):
    """
    Run robustness analysis for a single model.
    """
    
    # Parameter grids
    R_thresholds = np.linspace(0.0, 0.10, 8)
    ratio_thresholds = np.linspace(2.0, 4.0, 5)
    widths = np.linspace(1.0, 2.0, 8)
    strides = np.linspace(0.10, 0.5, 8)
    
    n_R = len(R_thresholds)
    n_ratio = len(ratio_thresholds)
    n_widths = len(widths)
    n_strides = len(strides)
    n_smoothing = n_widths * n_strides
    total_param_combos = n_R * n_ratio
    
    print(f"\n{'='*70}")
    print(f"MODEL: {model_name}")
    print(f"{'='*70}")
    print(f"R thresholds: {n_R} (from {R_thresholds[0]:.3f} to {R_thresholds[-1]:.3f})")
    print(f"Ratio thresholds: {n_ratio} (from {ratio_thresholds[0]:.1f} to {ratio_thresholds[-1]:.1f})")
    print(f"Smoothing combinations: {n_smoothing} ({n_widths} widths × {n_strides} strides)")
    print(f"Total parameter combinations: {total_param_combos}")
    print(f"{'='*70}\n")
    
    start_time = time.time()
    
    # Load tissue
    print(f"Loading tissue...")
    v1 = load_v1_tissue(spec["config"], spec["layer"])
    print(f"Tissue loaded: {len(v1.positions)} units\n")
    
    results = []
    param_iter = 0
    
    for i_R, R_th in enumerate(R_thresholds):
        for i_ratio, ratio_th in enumerate(ratio_thresholds):
            param_iter += 1
            param_start_time = time.time()
            
            densities = []
            counts = []
            
            smoothing_iter = 0
            
            for i_width, width in enumerate(widths):
                for i_stride, stride in enumerate(strides):
                    smoothing_iter += 1
                    
                    # Progress indicator for inner loop
                    if smoothing_iter % 8 == 0:
                        print(f"    [{param_iter:3d}/{total_param_combos}] "
                              f"R={R_th:.3f}, ratio={ratio_th:.1f} | "
                              f"smoothing [{smoothing_iter:2d}/{n_smoothing}]...", 
                              end='\r', flush=True)
                    
                    # Create detector
                    pindet = PinwheelDetector(v1, width=width, stride=stride)
                    
                    # Detect pinwheels
                    n_pw = pindet.detect_pinwheels(
                        Rmin=R_th,
                        ratio_thresh=ratio_th,
                        winding_thresh=0.3,
                        min_px_count=2,
                    )
                    
                    counts.append(n_pw)
                    dens_fixed = density_fixed_spacing(n_pw, v1, lam_mm=3.5)
                    densities.append(dens_fixed)
            
            densities = np.array(densities)
            counts = np.array(counts)
            
            # Robustness metrics
            mean_dens = np.mean(densities)
            std_dens = np.std(densities)
            cv_dens = std_dens / (mean_dens + 1e-9)
            
            mean_count = np.mean(counts)
            std_count = np.std(counts)
            cv_count = std_count / (mean_count + 1e-9)
            
            results.append({
                'model': model_name,
                'R_th': R_th,
                'ratio_th': ratio_th,
                'mean_density': mean_dens,
                'std_density': std_dens,
                'cv_density': cv_dens,
                'mean_count': mean_count,
                'std_count': std_count,
                'cv_count': cv_count,
                'min_density': np.min(densities),
                'max_density': np.max(densities),
                'densities': densities.tolist(),
                'counts': counts.tolist(),
            })
            
            # Progress update
            param_elapsed = time.time() - param_start_time
            total_elapsed = time.time() - start_time
            avg_time_per_param = total_elapsed / param_iter
            remaining = avg_time_per_param * (total_param_combos - param_iter)
            
            print(f"  [{param_iter:3d}/{total_param_combos}] "
                  f"R={R_th:.3f}, ratio={ratio_th:.1f} | "
                  f"count={mean_count:6.1f}±{std_count:5.1f}, "
                  f"CV_cnt={cv_count:.3f}, CV_den={cv_dens:.3f} | "
                  f"{param_elapsed:.1f}s | "
                  f"ETA: {remaining/60:.1f}min")
    
    # Save results
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    df = pd.DataFrame(results)
    output_file = output_dir / f'{model_name}_robustness.csv'
    df.to_csv(output_file, index=False)
    
    total_time = time.time() - start_time
    
    print(f"\n{'='*70}")
    print(f"✓ Complete in {total_time/60:.1f} minutes")
    print(f"✓ Results saved: {output_file}")
    print(f"{'='*70}\n")
    
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, required=True,
                       help='Model name from MODEL_REGISTRY')
    parser.add_argument('--output_dir', type=str, 
                       default='/ccn2/u/seojinl/spacetorchv2/pinwheel_analysis/robustness',
                       help='Output directory')
    
    args = parser.parse_args()
    
    if args.model not in MODEL_REGISTRY:
        print(f"Error: Model '{args.model}' not found in registry.")
        print(f"Available models:")
        for name in MODEL_REGISTRY.keys():
            print(f"  - {name}")
        sys.exit(1)
    
    spec = MODEL_REGISTRY[args.model]
    
    print(f"Starting analysis at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    df = analyze_single_model(args.model, spec, args.output_dir)
    print(f"Finished at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
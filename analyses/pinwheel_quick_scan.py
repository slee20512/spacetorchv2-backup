# save as: quick_pinwheel_scan.py
import os
import sys
os.chdir('/ccn2/u/seojinl/spacetorchv2')
sys.path.append('/ccn2/u/seojinl/spacetorchv2')

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

from spacetorch.configs import get_cfg
from spacetorch.variants import get_variant
from spacetorch.variants.positions import get_positions
from spacetorch.datasets.sine_gratings import SineGrating2019
from spacetorch.maps.sine_tissue import get_sine_tissue

# All the detector code (copy-pasted inline)
import math
from spacetorch.maps.smoother import KernelParams
from spacetorch.utils.spatial_utils import indices_within_limits
from skimage.measure import label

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

def smooth_orientation_map(tissue, angle_metric, final_width, final_stride, verbose=False):
    positions = tissue.positions
    angles_deg = tissue.get_preferences(angle_metric)
    theta = np.deg2rad(angles_deg)
    
    cos2 = np.cos(2 * theta)
    sin2 = np.sin(2 * theta)
    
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
            y_start = y_bin_starts[num_y - 1 - r]
            
            xlims = [x_start, x_start + kp.width]
            ylims = [y_start, y_start + kp.width]
            
            idx = indices_within_limits(positions, [xlims, ylims], unit_limit=None)
            if len(idx) == 0:
                continue
            
            z_mean = np.mean(cos2[idx]) + 1j * np.mean(sin2[idx])
            R = np.abs(z_mean)
            R_map[r, c] = R
            theta_pref = 0.5 * np.angle(z_mean)
            theta_map[r, c] = np.mod(np.rad2deg(theta_pref), 180)
    
    return theta_map, R_map

class PinwheelDetector:
    def __init__(self, tissue, width=1.5, stride=0.45, verbose=False):
        self.tissue = tissue
        self.theta, self.selectivity = smooth_orientation_map(
            tissue, angle_metric, final_width=width, final_stride=stride, verbose=verbose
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
                    self.theta[y, x+1],
                    self.theta[y+1, x+1], self.theta[y+1, x], self.theta[y+1, x-1],
                    self.theta[y, x-1],
                ]
                incs = np.radians(increments(vals))
                self.winding[y, x] = np.sum(incs) / (2 * np.pi)
                abs_inc = np.abs(incs)
                self.ratio[y, x] = abs_inc.max() / (abs_inc.mean() + eps)
    
    def detect_pinwheels(self, Rmin=0.03, ratio_thresh=3.5, winding_thresh=0.3, min_px_count=2):
        pos_mask = (self.winding > winding_thresh) & (self.ratio < ratio_thresh)
        neg_mask = (self.winding < -winding_thresh) & (self.ratio < ratio_thresh)
        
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

def density_fixed_spacing(n_pw, v1_tissue, lam_mm=3.5):
    edge = np.ptp(v1_tissue.positions)
    n_hcol = edge / lam_mm
    return n_pw / (n_hcol ** 2)

def load_v1_tissue(config_path, layer):
    cfg = get_cfg(argparse.Namespace(config=config_path, layer=layer, opts=[]))
    variant = get_variant(cfg.variant.name)
    variant.set_eval_cfg(cfg)
    variant.set_eval_model(cfg)
    model = variant.eval_model
    positions = get_positions(cfg, rescale=("tdann" in cfg.name))[layer]
    v1_tissue = get_sine_tissue(
        cfg.name, model, positions, layer=layer,
        output_dir=Path(cfg.output_dir),
        smooth_orientation_tuning_curves=False,
        skip_cache=False,
    )
    return v1_tissue

# Quick scan: just a few key parameter combinations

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


def quick_scan():
    """Test a few key parameter settings quickly"""
    
    # Minimal grid for quick results
    R_thresholds = [0.0, 0.02, 0.03, 0.04, 0.05]
    ratio_thresholds = [2.5, 3.0, 3.5, 4.0]
    widths = [1.0, 1.125, 1.25, 1.375, 1.5]
    strides = [0.15, 0.3, 0.45]
    
    results = []
    
    for model_name, spec in MODEL_REGISTRY.items():
        print(f"\n{'='*60}")
        print(f"Loading {model_name}...")
        v1 = load_v1_tissue(spec["config"], spec["layer"])
        print(f"Units: {len(v1.positions)}")
        
        for R_th in R_thresholds:
            for ratio_th in ratio_thresholds:
                counts = []
                densities = []
                
                for width in widths:
                    for stride in strides:
                        pindet = PinwheelDetector(v1, width=width, stride=stride)
                        n_pw = pindet.detect_pinwheels(Rmin=R_th, ratio_thresh=ratio_th)
                        counts.append(n_pw)
                        densities.append(density_fixed_spacing(n_pw, v1))
                
                mean_count = np.mean(counts)
                std_count = np.std(counts)
                cv = std_count / (mean_count + 1e-9)
                
                results.append({
                    'model': model_name,
                    'R': R_th,
                    'ratio': ratio_th,
                    'mean_count': mean_count,
                    'std_count': std_count,
                    'cv': cv,
                    'mean_density': np.mean(densities),
                })
                
                print(f"  R={R_th:.2f}, ratio={ratio_th:.1f}: "
                      f"count={mean_count:.1f}±{std_count:.1f}, CV={cv:.3f}")
    
    df = pd.DataFrame(results)
    output_file = Path('/ccn2/u/seojinl/spacetorchv2/pinwheel_analysis/quick_scan_more_models .csv')
    output_file.parent.mkdir(exist_ok=True, parents=True)
    df.to_csv(output_file, index=False)
    
    print(f"\n{'='*60}")
    print(f"Results saved to {output_file}")
    print(f"\nBest parameters per model (lowest CV):")
    for model in df['model'].unique():
        model_df = df[df['model'] == model]
        best = model_df.loc[model_df['cv'].idxmin()]
        print(f"\n{model}:")
        print(f"  R={best['R']:.2f}, ratio={best['ratio']:.1f}")
        print(f"  CV={best['cv']:.3f}, mean_count={best['mean_count']:.1f}")
    
    return df

if __name__ == "__main__":
    print(f"Starting quick scan at {datetime.now().strftime('%H:%M:%S')}")
    df = quick_scan()
    print(f"Finished at {datetime.now().strftime('%H:%M:%S')}")
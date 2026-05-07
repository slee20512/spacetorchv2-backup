import argparse
import math
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import patches

from spacetorch.configs import get_cfg
from spacetorch.variants import get_variant
from spacetorch.variants.positions import get_positions
from spacetorch.maps.sine_tissue import get_sine_tissue

from spacetorch.datasets.sine_gratings import SineGrating2019
from spacetorch.maps.smoother import KernelParams
from spacetorch.utils.spatial_utils import indices_within_limits
from skimage.measure import label


angle_metric = SineGrating2019.get_metrics(as_dict=True)["angles"]
_BACKGROUND_CLUSTER = 0


# ============================================================
# Lambda loading
# ============================================================

def load_lambda_stats_from_fft_npz(npz_path: Path):
    npz_path = Path(npz_path)
    data = np.load(npz_path, allow_pickle=True)

    if "lambda_median" in data.files:
        return float(data["lambda_median"]), float(data["lambda_std"])

    results = data["results"]
    lambdas = []
    for row in results:
        try:
            lam = row["lambda_mm"]
            if np.isfinite(lam):
                lambdas.append(lam)
        except Exception:
            pass

    lambdas = np.asarray(lambdas)
    lam_med = float(np.median(lambdas))
    q25, q75 = np.percentile(lambdas, [25, 75])
    lam_std = float((q75 - q25) / 1.349)
    return lam_med, lam_std


def resolve_lambda_from_checkpoint_dir(exp_dir: Path, layer: str):
    npz_path = exp_dir / layer / "fft_lambda_sweep" / "fft_lambda_sweep.npz"
    lam_med, lam_std = load_lambda_stats_from_fft_npz(npz_path)
    return lam_med, lam_std, npz_path


# ============================================================
# Orientation smoothing
# ============================================================

def smooth_orientation_map(tissue, final_width, final_stride):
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

    if num_x <= 0 or num_y <= 0:
        return None, None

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
            R_map[r, c] = np.abs(z_mean)

            theta_pref = 0.5 * np.angle(z_mean)
            theta_map[r, c] = np.mod(np.rad2deg(theta_pref), 180)

    return theta_map, R_map


def circdiff(x, y):
    return (x - y + 90) % 180 - 90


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
    def __init__(self, tissue, width, stride):
        self.theta, self.selectivity = smooth_orientation_map(tissue, width, stride)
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

    def detect_pinwheels(self, Rmin=0.01, ratio_thresh=100, winding_thresh=0.3):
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
                if mask.sum() < 2:
                    continue
                ys, xs = np.where(mask)
                cx, cy = int(xs.mean()), int(ys.mean())
                if not neighbors_ok_8(self.selectivity, cx, cy, Rmin):
                    continue
                self.centers.append((cx, cy))
                self.signs.append(sign)

        return len(self.centers)

def add_scale_bar(
    ax,
    width,
    height=None,
    patch_kwargs=None,
    flipud=False,
    y_start=None,
):
    """
    Adds a rectangular scale bar in the bottom right corner.
    Same implementation as your original visualization script.
    """

    xlim = ax.get_xlim()
    ylim = ax.get_ylim()

    if patch_kwargs is None:
        patch_kwargs = {"facecolor": "#222222"}

    if height is None:
        height = 0.025 * np.ptp(ylim)

    x_offset = np.ptp(xlim) * 0.04
    start_point = xlim[1] - (width + x_offset)

    y_start = y_start or ylim[0]
    if flipud:
        y_start += height

    xy = (start_point, y_start)

    rect = patches.Rectangle(
        xy,
        width,
        height,
        clip_on=False,
        **patch_kwargs
    )

    ax.add_patch(rect)
# ============================================================
# Plotting
# ============================================================

from spacetorch.maps.sine_tissue import METRIC_DICT

def save_overlay(theta_map, pindet, tissue, out_path):
    fig, ax = plt.subplots(figsize=(3, 3))

    # Use the SAME colormap as original script
    orientation_metric = METRIC_DICT["angles"]

    ax.imshow(
        theta_map,
        cmap=orientation_metric.colormap,
        interpolation="nearest"
    )

    ax.axis("off")

    # ---- Overlay pinwheels ----
    H_disp, W_disp = theta_map.shape
    H_pw, W_pw = pindet.theta.shape
    scale_x = W_disp / W_pw
    scale_y = H_disp / H_pw

    for (cx, cy), sign in zip(pindet.centers, pindet.signs):
        x = cx * scale_x
        y = cy * scale_y
        color = "white" if sign == +1 else "black"
        ax.scatter(x, y, s=14, color=color, edgecolors="none")

    # ---- Scale bar (same logic as original script) ----
    total_px = theta_map.shape[0]
    total_mm = np.ptp(tissue._positions) * 0.9
    px_per_mm = total_px / total_mm
    add_scale_bar(ax, 10 * px_per_mm, flipud=True)

    plt.savefig(out_path, dpi=300, bbox_inches="tight", transparent=True)
    plt.close(fig)


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--layer", type=str, required=True)
    args = parser.parse_args()

    cfg = get_cfg(args)
    variant = get_variant(cfg.variant.name)
    variant.set_eval_cfg(cfg)
    variant.set_eval_model(cfg)

    model = variant.eval_model
    is_tdann = "tdann" in cfg.name
    positions = get_positions(cfg, rescale=is_tdann)[args.layer]

    exp_dir = Path(cfg.output_dir)
    save_dir = exp_dir / args.layer
    save_dir.mkdir(parents=True, exist_ok=True)

    v1_tissue = get_sine_tissue(
        cfg.name,
        model,
        positions,
        layer=args.layer,
        output_dir=save_dir,
        smooth_orientation_tuning_curves=False,
    )

    lam_med, lam_std, _ = resolve_lambda_from_checkpoint_dir(exp_dir, args.layer)

    width_scale = 0.5
    stride_scale = 0.1

    width = width_scale * lam_med
    stride = stride_scale * lam_med

    print("lambda:", lam_med)
    print("width:", width)
    print("stride:", stride)

    pindet = PinwheelDetector(v1_tissue, width=width, stride=stride)
    n_pw = pindet.detect_pinwheels()

    print("n_pinwheels:", n_pw)

    xs = v1_tissue.positions[:, 0]
    ys = v1_tissue.positions[:, 1]
    area_mm2 = (xs.max() - xs.min()) * (ys.max() - ys.min())
    num_hcol = area_mm2 / (lam_med ** 2)
    density = n_pw / num_hcol

    print("pinwheel_density:", density)

    np.savez(save_dir / "pinwheel_density_corrected_fixedparam_finer.npz",
             pinwheel_density=density,
             n_pinwheels=n_pw,
             lambda_mm=lam_med)

    save_overlay(
        pindet.theta,
        pindet,
        v1_tissue,
        save_dir / "smoothed_map_angles_fixed_smoothing.png",
    )


if __name__ == "__main__":
    main()
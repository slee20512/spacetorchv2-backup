import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib import patches

import math
from skimage.measure import label

from spacetorch.configs import get_cfg
from spacetorch.variants import get_variant
from spacetorch.variants.positions import get_positions
from spacetorch.maps.sine_tissue import (
    get_sine_tissue,
    METRIC_DICT,
    get_smoothed_map,
)

from spacetorch.datasets.sine_gratings import SineGrating2019
from spacetorch.maps.smoother import KernelParams
from spacetorch.utils.spatial_utils import indices_within_limits


# -------------------------
# Parser
# -------------------------
def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str)
    parser.add_argument("--layer", type=str)
    parser.add_argument(
        "opts",
        help="""
Modify config options at the end of the command. For Yacs configs, use
space-separated "PATH.KEY VALUE" pairs.
For python-based LazyConfig, use "path.key=value".
        """.strip(),
        default=None,
        nargs=argparse.REMAINDER,
    )
    return parser


args = get_parser().parse_args()


# -------------------------
# Scale bar helper
# -------------------------
def add_scale_bar(
    ax, width, height=None, patch_kwargs=None, flipud=False, y_start=None
):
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
    rect = patches.Rectangle(xy, width, height, clip_on=False, **patch_kwargs)
    ax.add_patch(rect)


# -------------------------
# Updated pinwheel detector
# -------------------------
angle_metric = SineGrating2019.get_metrics(as_dict=True)["angles"]
_BACKGROUND_CLUSTER = 0


def smooth_orientation_map(
    tissue,
    angle_metric,
    final_width,
    final_stride,
    verbose=False,
):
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
        R_map[yi - 1, xi - 1], R_map[yi - 1, xi], R_map[yi - 1, xi + 1],
        R_map[yi,     xi - 1],                   R_map[yi,     xi + 1],
        R_map[yi + 1, xi - 1], R_map[yi + 1, xi], R_map[yi + 1, xi + 1],
    ]
    return np.all(np.asarray(neigh) >= Rmin)


class PinwheelDetector:
    def __init__(self, tissue, width=1.5, stride=0.45, verbose=False):
        self.tissue = tissue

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
                    self.theta[y - 1, x - 1], self.theta[y - 1, x], self.theta[y - 1, x + 1],
                    self.theta[y,     x + 1],
                    self.theta[y + 1, x + 1], self.theta[y + 1, x], self.theta[y + 1, x - 1],
                    self.theta[y,     x - 1],
                ]

                incs = np.radians(increments(vals))
                self.winding[y, x] = np.sum(incs) / (2 * np.pi)

                abs_inc = np.abs(incs)
                self.ratio[y, x] = abs_inc.max() / (abs_inc.mean() + eps)

    def detect_pinwheels(
        self,
        Rmin=0.03,
        ratio_thresh=4.0,
        winding_thresh=0.3,
        min_px_count=2,
    ):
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


# -------------------------
# Main
# -------------------------
def main():
    cfg = get_cfg(args)
    variant = get_variant(cfg.variant.name)
    variant.set_eval_cfg(cfg)
    variant.set_eval_model(cfg)

    model = variant.eval_model
    is_tdann = "tdann" in cfg.name
    positions = get_positions(cfg, rescale=is_tdann)[args.layer]

    is_swinv2 = ("swinv2" in cfg.name)

    save_dir = Path(cfg.output_dir) / args.layer
    save_dir.mkdir(parents=True, exist_ok=True)

    v1_tissue = get_sine_tissue(
        cfg.name,
        model,
        positions,
        layer=args.layer,
        output_dir=save_dir,
        smooth_orientation_tuning_curves=False,
        is_swinv2=is_swinv2,
    )

    lims = [0, 100]
    v1_tissue.reset_unit_mask()
    v1_tissue.set_mask_by_pct_limits([lims, lims])

    for name, metric in METRIC_DICT.items():
        # -------------------------------------------------
        # Smoothed map (high-res) for saving like before
        # width=1.5 stride=0.15
        # -------------------------------------------------
        smoothed = get_smoothed_map(
            v1_tissue,
            metric,
            final_width=0.45,
            final_stride=0.10,
            verbose=True,
        )

        total_px = smoothed.shape[0]
        total_mm = np.ptp(v1_tissue._positions) * 0.9
        px_per_mm = total_px / total_mm

        fig, ax = plt.subplots(1, 1, figsize=(1, 1))
        ax.imshow(smoothed, cmap=metric.colormap, interpolation="nearest")
        ax.axis("off")
        add_scale_bar(ax, 10 * px_per_mm, flipud=True)

        plt.savefig(
            save_dir / f"smoothed_map_{name}.png",
            dpi=300,
            bbox_inches="tight",
            transparent=True,
        )
        plt.close(fig)

        # -------------------------------------------------
        # If angles: run pinwheel detector (coarser stride)
        # width=1.5 stride=0.45
        # -------------------------------------------------
        if name == "angles":
            print("units used:", len(v1_tissue.unit_mask), "/", v1_tissue.unit_mask.size)

            pindet = PinwheelDetector(
                v1_tissue,
                width=0.45,
                stride=0.10,
                verbose=False,
            )

            n_pw = pindet.detect_pinwheels(
                Rmin=0.03,
                ratio_thresh=3.5,
                winding_thresh=0.3,
                min_px_count=2,
            )

            theta_pw = pindet.theta
            centers = pindet.centers
            signs = pindet.signs

            # recompute px/mm for THIS map (stride=0.45)
            total_px_pw = theta_pw.shape[0]
            px_per_mm_pw = total_px_pw / total_mm

            fig, ax = plt.subplots(1, 1, figsize=(1, 1))
            ax.imshow(theta_pw, cmap=metric.colormap, interpolation="nearest")

            if len(centers) > 0:
                centers = np.asarray(centers)
                signs = np.asarray(signs)

                pos = centers[signs == 1]
                neg = centers[signs == -1]

                if len(pos) > 0:
                    ax.scatter(pos[:, 0], pos[:, 1], c="k", s=2, linewidths=0)

                if len(neg) > 0:
                    ax.scatter(neg[:, 0], neg[:, 1], c="w", s=2, linewidths=0)

            ax.set_title(f"n_pw: {n_pw}", fontsize=6, pad=2)
            ax.axis("off")
            add_scale_bar(ax, 10 * px_per_mm_pw, flipud=True)

            plt.savefig(
                save_dir / "smoothed_map_angles_pinwheels_nauhaus.png",
                dpi=300,
                bbox_inches="tight",
                transparent=True,
            )
            plt.close(fig)


if __name__ == "__main__":
    """
    Example:
    python3 visualize/v1_smoothed_opm.py \
        --config configs/analysis_configs/vitb14_dinov2_imagenet_unoptimized.yaml \
        --layer blocks.2
    """
    main()

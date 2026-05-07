
import os, sys
os.chdir("/ccn2/u/seojinl/spacetorchv2")
sys.path.append("/ccn2/u/seojinl/spacetorchv2")

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from numpy.fft import fft2, fftshift

from spacetorch.configs import get_cfg
from spacetorch.variants import get_variant
from spacetorch.variants.positions import get_positions
from spacetorch.datasets.sine_gratings import SineGrating2019
from spacetorch.maps.sine_tissue import get_sine_tissue

# ----------------------------
# Your pinwheel detector smoothing map code
# ----------------------------
import math
from spacetorch.maps.smoother import KernelParams
from spacetorch.utils.spatial_utils import indices_within_limits

angle_metric = SineGrating2019.get_metrics(as_dict=True)["angles"]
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


def smooth_orientation_map(tissue, angle_metric, final_width, final_stride):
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
            theta_pref = 0.5 * np.angle(z_mean)
            theta_map[r, c] = np.mod(np.rad2deg(theta_pref), 180)

    return theta_map


def column_spacing_fft(theta_deg, pixel_size):
    """
    FFT-based hypercolumn spacing estimate from complex double-angle field.
    pixel_size is stride in cortical units.
    """
    valid = np.isfinite(theta_deg)
    theta = np.deg2rad(theta_deg)

    z = np.exp(1j * 2 * theta)
    z[~valid] = 0.0

    z = z - np.mean(z[valid])  # remove DC bias only over valid

    F = fftshift(fft2(z))
    P = np.abs(F) ** 2

    H, W = P.shape
    cy, cx = H // 2, W // 2
    P[cy-1:cy+2, cx-1:cx+2] = 0  # suppress DC

    yy, xx = np.indices((H, W))
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    r_int = r.astype(int)

    radial = np.bincount(r_int.ravel(), weights=P.ravel())
    counts = np.bincount(r_int.ravel())
    radial = radial / np.maximum(counts, 1)

    # ignore radius 0
    r_peak = np.argmax(radial[1:]) + 1

    N = min(H, W)
    f_peak = r_peak / (N * pixel_size)  # cycles per cortical unit
    lam = 1.0 / max(f_peak, 1e-12)

    return lam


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--layer", type=str, required=True)
    parser.add_argument("--out_csv", type=str, required=True)
    args = parser.parse_args()

    # tighter sweep
    widths  = np.round(np.arange(1.0, 2.0501, 0.15), 3)   # 1.0 to 2.05 step 0.15
    strides = np.round(np.arange(0.15, 0.5501, 0.1), 3)   # 0.15 to 0.55 step 0.10


    v1 = load_v1_tissue(args.config, args.layer)

    rows = []
    for width in widths:
        for stride in strides:
            theta_map = smooth_orientation_map(v1, angle_metric, final_width=width, final_stride=stride)
            lam = column_spacing_fft(theta_map, pixel_size=stride)
            det = PinwheelDetector(v1, width=width, stride=stride)
            n_pw = det.detect_pinwheels(Rmin=0.03, ratio_thresh=3.5)


            rows.append({
                "width": width,
                "stride": stride,
                "lambda_fft": lam,
                "n_pinwheels": n_pw,
                "H": theta_map.shape[0],
                "W": theta_map.shape[1],
            })

            print(f"width={width:.3f} stride={stride:.3f} -> lambda={lam:.4f}")

    df = pd.DataFrame(rows)
    df["lambda_mean"] = df["lambda_fft"].mean()
    df["lambda_std"] = df["lambda_fft"].std()
    df["lambda_cv"] = df["lambda_std"] / (df["lambda_mean"] + 1e-12)

    outpath = Path(args.out_csv)
    outpath.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(outpath, index=False)

    print("\nSaved:", outpath)
    print("lambda mean:", df["lambda_fft"].mean())
    print("lambda std:", df["lambda_fft"].std())
    print("lambda CV:", df["lambda_fft"].std() / (df["lambda_fft"].mean() + 1e-12))


if __name__ == "__main__":
    main()

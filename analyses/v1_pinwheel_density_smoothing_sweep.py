import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import math
import pandas as pd

from spacetorch.configs import get_cfg
from spacetorch.variants import get_variant
from spacetorch.variants.positions import get_positions
from spacetorch.maps.sine_tissue import get_sine_tissue

from spacetorch.datasets.sine_gratings import SineGrating2019
from skimage.measure import label
from spacetorch.maps.smoother import KernelParams
from spacetorch.utils.spatial_utils import indices_within_limits


angle_metric = SineGrating2019.get_metrics(as_dict=True)["angles"]
_BACKGROUND_CLUSTER = 0


# -------------------------
# Smoothing
# -------------------------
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
        R_map[yi-1, xi-1], R_map[yi-1, xi], R_map[yi-1, xi+1],
        R_map[yi,   xi-1],                   R_map[yi,   xi+1],
        R_map[yi+1, xi-1], R_map[yi+1, xi], R_map[yi+1, xi+1],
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
        Rmin=None,
        ratio_thresh=None,
        winding_thresh=0.3,
        min_px_count=2,
    ):
        pos_mask = (self.winding > winding_thresh)
        neg_mask = (self.winding < -winding_thresh)

        if ratio_thresh is not None:
            pos_mask &= (self.ratio < ratio_thresh)
            neg_mask &= (self.ratio < ratio_thresh)

        pos_lbl = label(pos_mask, connectivity=2)
        neg_lbl = label(neg_mask, connectivity=2)

        centers = []
        signs = []

        for lbl_map, sign in [(pos_lbl, +1), (neg_lbl, -1)]:
            for lab in np.unique(lbl_map):
                if lab == _BACKGROUND_CLUSTER:
                    continue

                mask = lbl_map == lab
                if mask.sum() < min_px_count:
                    continue

                ys, xs = np.where(mask)
                cx, cy = int(xs.mean()), int(ys.mean())

                if Rmin is not None:
                    if not neighbors_ok_8(self.selectivity, cx, cy, Rmin):
                        continue

                centers.append((cx, cy))
                signs.append(sign)

        return len(centers)


# -------------------------
# FFT-based spacing estimator
# -------------------------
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


def estimate_column_spacing_from_fft(theta_deg, stride_mm, rmin=2, rmax_frac=0.45):
    H, W = theta_deg.shape
    valid = ~np.isnan(theta_deg)

    if valid.sum() == 0:
        return np.nan, np.nan

    theta = theta_deg.copy()
    theta[~valid] = np.nanmean(theta[valid])

    z = np.exp(1j * 2 * np.deg2rad(theta))
    z -= np.mean(z)

    wy = np.hanning(H)
    wx = np.hanning(W)
    z *= wy[:, None] * wx[None, :]

    F = np.fft.fftshift(np.fft.fft2(z))
    P = np.abs(F) ** 2

    rmax = int(rmax_frac * min(H, W) / 2)
    bins = np.arange(0, rmax + 1)
    radial_power = _radial_profile(P, bins)

    N = min(H, W)
    df = 1.0 / (N * stride_mm)

    r_centers = 0.5 * (bins[:-1] + bins[1:])
    freqs = r_centers * df

    rp = radial_power.copy()
    rp[:rmin] = np.nan

    peak_idx = np.nanargmax(rp)
    peak_freq = freqs[peak_idx]

    lam_mm = 1.0 / peak_freq if peak_freq > 0 else np.nan
    return lam_mm, peak_freq


# -------------------------
# Single evaluation
# -------------------------
def evaluate_one(tissue, width, stride, Rmin, ratio_thresh,
                 lam_min=1.0, lam_max=10.0, fallback_lam=3.5):

    pindet = PinwheelDetector(tissue, width=width, stride=stride, verbose=False)
    n_pw = pindet.detect_pinwheels(Rmin=Rmin, ratio_thresh=ratio_thresh)

    lam_fft, peak_freq = estimate_column_spacing_from_fft(
        pindet.theta,
        stride_mm=stride,
    )

    if np.isnan(lam_fft) or lam_fft < lam_min or lam_fft > lam_max:
        lam_used = fallback_lam
        lam_source = "fallback"
    else:
        lam_used = lam_fft
        lam_source = "fft"

    H, W = pindet.theta.shape
    area = (H * stride) * (W * stride)

    density = np.nan
    if area > 0 and np.isfinite(lam_used):
        density = n_pw * (lam_used ** 2) / area

    return {
        "width": width,
        "stride": stride,
        "Rmin": Rmin if Rmin is not None else -1.0,
        "ratio_thresh": ratio_thresh if ratio_thresh is not None else -1.0,
        "n_pinwheels": n_pw,
        "Lambda": lam_used,
        "Lambda_source": lam_source,
        "fft_peak_freq": peak_freq,
        "area": area,
        "pinwheel_density": density,
        "theta_H": H,
        "theta_W": W,
    }


# -------------------------
# Sweep
# -------------------------
def run_sweep(tissue, out_dir):

    widths = [1.0, 1.25, 1.5]
    strides = [0.15, 0.3, 0.45]
    rmins = [None, 0.02, 0.03, 0.04]
    ratios = [3.0, 3.5, 4.0, None]

    results = []
    total = len(widths) * len(strides) * len(rmins) * len(ratios)

    k = 0
    for width in widths:
        for stride in strides:
            for Rmin in rmins:
                for ratio_thresh in ratios:
                    k += 1
                    print(f"[{k}/{total}] width={width} stride={stride} Rmin={Rmin} ratio={ratio_thresh}")

                    res = evaluate_one(
                        tissue,
                        width=width,
                        stride=stride,
                        Rmin=Rmin,
                        ratio_thresh=ratio_thresh,
                    )
                    results.append(res)

    df = pd.DataFrame(results)
    df.to_csv(out_dir / "sweep_results.csv", index=False)

    np.savez(out_dir / "sweep_results.npz", **{c: df[c].values for c in df.columns})

    return df


# -------------------------
# Main
# -------------------------
def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--layer", type=str, required=True)
    parser.add_argument("--e", type=int)
    parser.add_argument(
        "opts",
        help="Modify config options at end of command",
        default=None,
        nargs=argparse.REMAINDER,
    )
    return parser


def main():
    args = get_parser().parse_args()

    cfg = get_cfg(args)
    variant = get_variant(cfg.variant.name)
    variant.set_eval_cfg(cfg)
    variant.set_eval_model(cfg)

    model = variant.eval_model
    is_tdann = "tdann" in cfg.name
    positions = get_positions(cfg, rescale=is_tdann)[args.layer]
    is_swinv2 = ("swinv2" in cfg.name)

    save_dir = Path(cfg.output_dir) / args.layer / "pinwheel_sweep_hardcoded"
    save_dir.mkdir(parents=True, exist_ok=True)

    print("Building tissue once...")
    tissue = get_sine_tissue(
        cfg.name,
        model,
        positions,
        layer=args.layer,
        output_dir=save_dir,
        smooth_orientation_tuning_curves=False,
        is_swinv2=is_swinv2,
    )

    print("Running sweep...")
    df = run_sweep(tissue, save_dir)

    print("\nTop 10 densities:")
    print(df.sort_values("pinwheel_density", ascending=False).head(10))

    # Simple scatter plot
    plt.figure(figsize=(6, 4))
    plt.scatter(df["Lambda"], df["pinwheel_density"], s=12)
    plt.xlabel("Lambda")
    plt.ylabel("Pinwheel density")
    plt.title("Pinwheel sweep: Lambda vs density")
    plt.tight_layout()
    plt.savefig(save_dir / "lambda_vs_density.png", dpi=200)
    plt.close()

    print("Saved:", save_dir / "sweep_results.csv")
    print("Saved:", save_dir / "sweep_results.npz")
    print("Saved:", save_dir / "lambda_vs_density.png")


if __name__ == "__main__":
    main()

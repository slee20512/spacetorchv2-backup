import argparse
import math
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from skimage.measure import label

from spacetorch.configs import get_cfg
from spacetorch.variants import get_variant
from spacetorch.variants.positions import get_positions
from spacetorch.maps.sine_tissue import get_sine_tissue
from spacetorch.datasets.sine_gratings import SineGrating2019
from spacetorch.maps.smoother import KernelParams
from spacetorch.utils.spatial_utils import indices_within_limits


# -------------------------
# Globals
# -------------------------
angle_metric = SineGrating2019.get_metrics(as_dict=True)["angles"]
_BACKGROUND_CLUSTER = 0


# -------------------------
# Smoothing (bin-based map construction)
# -------------------------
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


# -------------------------
# Circular angle utilities
# -------------------------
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
        R_map[yi,     xi - 1],                     R_map[yi,     xi + 1],
        R_map[yi + 1, xi - 1], R_map[yi + 1, xi], R_map[yi + 1, xi + 1],
    ]
    return np.all(np.asarray(neigh) >= Rmin)


# -------------------------
# Pinwheel Detector
# -------------------------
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
        ratio_thresh=4,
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
# FFT-based spacing estimator
# -------------------------
def _radial_profile(power2d, bin_edges):
    H, W = power2d.shape
    cy, cx = (H - 1) / 2.0, (W - 1) / 2.0
    yy, xx = np.indices((H, W))
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)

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
# Auto-select smoothing params (non-manual)
# -------------------------
def choose_smoothing_params_by_data(
    tissue,
    angle_metric,
    width_candidates,
    stride_candidates,
    lam_min=1.0,
    lam_max=10.0,
    alpha=0.05,
    min_valid_frac=0.90,
):
    best = None
    records = []

    for width in width_candidates:
        for stride in stride_candidates:
            if stride > width / 2:
                continue

            theta_map, R_map = smooth_orientation_map(
                tissue, angle_metric, final_width=width, final_stride=stride, verbose=False
            )

            valid = np.isfinite(theta_map)
            valid_frac = valid.mean()

            if valid_frac < min_valid_frac:
                continue

            lam, peak_freq = estimate_column_spacing_from_fft(theta_map, stride_mm=stride)

            if np.isnan(lam) or lam < lam_min or lam > lam_max:
                continue

            R_valid = R_map[valid]
            medR = float(np.median(R_valid)) if R_valid.size else 0.0

            score = medR - alpha * (width / lam)

            rec = dict(
                width=width,
                stride=stride,
                lam=lam,
                peak_freq=peak_freq,
                valid_frac=valid_frac,
                medR=medR,
                score=score,
            )
            records.append(rec)

            if best is None or score > best["score"]:
                best = rec

    return best, records


# -------------------------
# Pinwheel density computation (Kaschube-style)
# -------------------------
def get_pinwheel_density_fft(
    tissue,
    width,
    stride,
    Rmin=0.03,
    ratio_thresh=3.5,
    lam_min=1.0,
    lam_max=10.0,
    fallback_lam=3.5,
):
    print("units used:", tissue.positions.shape[0])

    pindet = PinwheelDetector(tissue, width=width, stride=stride, verbose=False)
    n_pw = pindet.detect_pinwheels(Rmin=Rmin, ratio_thresh=ratio_thresh)

    lam_fft, peak_freq = estimate_column_spacing_from_fft(
        pindet.theta,
        stride_mm=stride,
    )

    if np.isnan(lam_fft) or lam_fft < lam_min or lam_fft > lam_max:
        print(f"[WARNING] FFT spacing invalid ({lam_fft}), using fallback {fallback_lam} mm")
        lam_used = fallback_lam
        lam_source = "fallback"
    else:
        lam_used = lam_fft
        lam_source = "fft"

    edge_size = np.ptp(tissue.positions)
    num_hcol = edge_size / lam_used

    density = n_pw / (num_hcol ** 2)

    res = {
        "pinwheel_density": density,
        "column_spacing_in_mm": lam_used,
        "column_spacing_source": lam_source,
        "n_pinwheels": n_pw,
        "fft_peak_freq": peak_freq,
        "pinwheel_width": width,
        "pinwheel_stride": stride,
        "edge_size_mm": edge_size,
        "theta_map_shape": pindet.theta.shape,
    }

    print("theta_map shape:", pindet.theta.shape)
    print("n_pw:", n_pw)
    print("edge_size_mm:", edge_size)
    print("lam_used:", lam_used, f"({lam_source})")
    print("pinwheel_density:", density)

    return res


# -------------------------
# Plotting helper
# -------------------------
def plot_theta_with_pinwheels(theta_map, centers, signs, save_path):
    plt.figure(figsize=(6, 6))
    plt.imshow(theta_map, cmap="hsv", vmin=0, vmax=180)
    plt.colorbar(label="Orientation (deg)")

    for (cx, cy), s in zip(centers, signs):
        if s > 0:
            plt.scatter(cx, cy, c="white", s=25, edgecolors="black", linewidths=0.5)
        else:
            plt.scatter(cx, cy, c="black", s=25, edgecolors="white", linewidths=0.5)

    plt.title("Orientation map + detected pinwheels")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


# -------------------------
# Main
# -------------------------
def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--layer", type=str, required=True)
    parser.add_argument("--e", type=int, default=None)
    parser.add_argument("opts", default=None, nargs=argparse.REMAINDER)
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

    # Candidate sweep space
    width_candidates = [0.8, 1.0, 1.2, 1.5, 1.8, 2.2]
    stride_candidates = [0.2, 0.3, 0.45, 0.6]

    best, records = choose_smoothing_params_by_data(
        v1_tissue,
        angle_metric,
        width_candidates,
        stride_candidates,
        lam_min=1.0,
        lam_max=10.0,
        alpha=0.05,
        min_valid_frac=0.90,
    )

    if best is None:
        print("[auto] No candidate passed filters; falling back to width=1.5 stride=0.45")
        width, stride = 1.5, 0.45
    else:
        print("[auto] chosen:", best)
        width, stride = best["width"], best["stride"]

    density = get_pinwheel_density_fft(
        v1_tissue,
        width=width,
        stride=stride,
        Rmin=0.03,
        ratio_thresh=3.5,
        lam_min=1.0,
        lam_max=10.0,
        fallback_lam=3.5,
    )

    # Save density dict
    np.savez(save_dir / "pinwheel_density_corrected.npz", **density)

    # Save overlay plot
    pindet = PinwheelDetector(v1_tissue, width=width, stride=stride, verbose=False)
    pindet.detect_pinwheels(Rmin=0.03, ratio_thresh=3.5)

    plot_theta_with_pinwheels(
        pindet.theta,
        pindet.centers,
        pindet.signs,
        save_dir / "theta_with_pinwheels.png",
    )

    # Save bar plot
    plt.figure(figsize=(1.5, 1.5))
    b = plt.bar(["Model"], [density["pinwheel_density"]], color="black")

    for rect in b:
        height = rect.get_height()
        plt.text(
            rect.get_x() + rect.get_width() / 2.0,
            height,
            f"{height:.3f}",
            ha="center",
            va="bottom",
            fontsize=7,
        )

    plt.ylabel(("Pinwheels /" "\n" r"Column Spacing$^2$"))
    plt.yticks([0, 1, 2, 3, 4])
    plt.savefig(save_dir / "v1_pinwheel_density_corrected.png", bbox_inches="tight", dpi=300)
    plt.close()

    print("Saved:", save_dir / "pinwheel_density_corrected.npz")
    print("Saved:", save_dir / "v1_pinwheel_density_corrected.png")
    print("Saved:", save_dir / "theta_with_pinwheels.png")


if __name__ == "__main__":
    main()

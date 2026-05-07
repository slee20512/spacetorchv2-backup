import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from spacetorch.configs import get_cfg
from spacetorch.variants import get_variant
from spacetorch.variants.positions import get_positions
from spacetorch.maps.sine_tissue import get_sine_tissue

# Use your authoritative PinwheelDetector implementation
# (the one that uses smooth_orientation_map + ratio filtering)
# Make sure it's imported correctly:
from spacetorch.datasets.sine_gratings import SineGrating2019
from skimage.measure import label
import math
from spacetorch.maps.smoother import KernelParams
from spacetorch.utils.spatial_utils import indices_within_limits

angle_metric = SineGrating2019.get_metrics(as_dict=True)["angles"]
_BACKGROUND_CLUSTER = 0


# -------------------------
# Smoothing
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
# Pinwheel density computation
# -------------------------
def get_pinwheel_density_fft(
    tissue,
    width=1.5,
    stride=0.45,
    Rmin=0.03,
    ratio_thresh=4,
    lam_min=1.0,
    lam_max=10.0,
    fallback_lam=3.5,
    fft_width=0.6,
    fft_stride=0.15,
):

    print("units used:", tissue.positions.shape[0])

    # --- Pinwheel detection map (your normal settings) ---
    pindet = PinwheelDetector(tissue, width=width, stride=stride, verbose=False)
    n_pw = pindet.detect_pinwheels(Rmin=Rmin, ratio_thresh=ratio_thresh)

    # --- High-res map for Λ estimation only ---
    theta_fft, _ = smooth_orientation_map(
        tissue,
        angle_metric,
        final_width=fft_width,
        final_stride=fft_stride,
        verbose=False,
    )

    lam_fft, peak_freq = estimate_column_spacing_from_fft(
        theta_fft,
        stride_mm=fft_stride,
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
        "fft_width": fft_width,
        "fft_stride": fft_stride,
        "pinwheel_width": width,
        "pinwheel_stride": stride,
        "edge_size_mm": edge_size,
    }

    print("n_pw:", n_pw)
    print("edge_size:", edge_size)
    print("lam_used:", lam_used, f"({lam_source})")
    print("pinwheel_density:", density)

    return res



# -------------------------
# Main
# -------------------------
def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str)
    parser.add_argument("--layer", type=str)
    parser.add_argument("--e", type=int)
    parser.add_argument("opts", default=None, nargs=argparse.REMAINDER)
    return parser


args = get_parser().parse_args()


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

    density = get_pinwheel_density_fft(
        v1_tissue,
        width=1.5,
        stride=0.45,
        Rmin=0.03,
        ratio_thresh=3.5,
        fft_width=0.6,
        fft_stride=0.15,
    )


    np.savez(save_dir / "pinwheel_density_corrected.npz", **density)

    plt.figure(figsize=(1.5, 1.5))
    b = plt.bar(["Model"], [density["pinwheel_density"]], color="black")

    for rect in b:
        height = rect.get_height()
        plt.text(
            rect.get_x() + rect.get_width() / 2.0,
            height,
            f'{height:.3f}',
            ha='center',
            va='bottom',
            fontsize=7
        )

    plt.ylabel(("Pinwheels /" "\n" r"Column Spacing$^2$"))
    plt.yticks([0, 1, 2, 3, 4])
    plt.savefig(save_dir / "v1_pinwheel_density_corrected.png", bbox_inches="tight", dpi=300)

    print("Saved:", save_dir / "pinwheel_density_corrected.npz")
    print("Saved:", save_dir / "v1_pinwheel_density_corrected.png")


if __name__ == "__main__":
    main()

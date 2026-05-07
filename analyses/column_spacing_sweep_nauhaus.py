import argparse
import numpy as np
import pandas as pd
from pathlib import Path
import math
from skimage.measure import label

import matplotlib.pyplot as plt

from spacetorch.configs import get_cfg
from spacetorch.variants import get_variant
from spacetorch.variants.positions import get_positions
from spacetorch.maps.sine_tissue import get_sine_tissue
from spacetorch.datasets.sine_gratings import SineGrating2019
from spacetorch.maps.smoother import KernelParams
from spacetorch.utils.spatial_utils import indices_within_limits


angle_metric = SineGrating2019.get_metrics(as_dict=True)["angles"]
_BACKGROUND_CLUSTER = 0


# -------------------------
# Smoothing map construction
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
        print(f"[smooth_orientation_map] valid pixels = {np.isfinite(theta_map).sum()}")

    return theta_map, R_map


# -------------------------
# Pinwheel winding logic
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
        R_map[yi-1, xi-1], R_map[yi-1, xi], R_map[yi-1, xi+1],
        R_map[yi,   xi-1],                   R_map[yi,   xi+1],
        R_map[yi+1, xi-1], R_map[yi+1, xi], R_map[yi+1, xi+1],
    ]
    return np.all(np.asarray(neigh) >= Rmin)


def detect_pinwheels_from_theta(theta_deg, R_map,
                               winding_thresh=0.3,
                               ratio_thresh=4.0,
                               Rmin=0.03,
                               min_px_count=2):

    H, W = theta_deg.shape
    winding = np.zeros_like(theta_deg)
    ratio = np.zeros_like(theta_deg)

    eps = 1e-12

    for y in range(1, H - 1):
        for x in range(1, W - 1):
            vals = [
                theta_deg[y-1, x-1], theta_deg[y-1, x], theta_deg[y-1, x+1],
                theta_deg[y,   x+1],
                theta_deg[y+1, x+1], theta_deg[y+1, x], theta_deg[y+1, x-1],
                theta_deg[y,   x-1],
            ]

            if np.any(np.isnan(vals)):
                continue

            incs = np.radians(increments(vals))
            winding[y, x] = np.sum(incs) / (2 * np.pi)

            abs_inc = np.abs(incs)
            ratio[y, x] = abs_inc.max() / (abs_inc.mean() + eps)

    pos_mask = (winding > winding_thresh) & (ratio < ratio_thresh)
    neg_mask = (winding < -winding_thresh) & (ratio < ratio_thresh)

    pos_lbl = label(pos_mask, connectivity=2)
    neg_lbl = label(neg_mask, connectivity=2)

    centers = []
    signs = []

    for lbl_map, sign in [(pos_lbl, +1), (neg_lbl, -1)]:
        for lab in np.unique(lbl_map):
            if lab == 0:
                continue

            mask = (lbl_map == lab)
            if mask.sum() < min_px_count:
                continue

            ys, xs = np.where(mask)
            cx, cy = int(xs.mean()), int(ys.mean())

            if not neighbors_ok_8(R_map, cx, cy, Rmin):
                continue

            centers.append((cx, cy))
            signs.append(sign)

    return len(centers)


# -------------------------
# FFT lambda estimation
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
# Bandpass filtering
# -------------------------
def theta_to_complex(theta_deg):
    th = theta_deg.copy()
    valid = np.isfinite(th)
    th[~valid] = np.nanmean(th[valid])
    return np.exp(1j * 2 * np.deg2rad(th))


def complex_to_theta_R(z):
    theta = (0.5 * np.rad2deg(np.angle(z))) % 180.0
    R = np.abs(z)
    return theta, R


def bandpass_complex_field(z, stride_mm, fmin_cyc_per_mm, fmax_cyc_per_mm):
    H, W = z.shape

    Z = np.fft.fftshift(np.fft.fft2(z))

    fy = np.fft.fftshift(np.fft.fftfreq(H, d=stride_mm))
    fx = np.fft.fftshift(np.fft.fftfreq(W, d=stride_mm))
    FX, FY = np.meshgrid(fx, fy)

    FR = np.sqrt(FX**2 + FY**2)
    mask = (FR >= fmin_cyc_per_mm) & (FR <= fmax_cyc_per_mm)

    Zf = Z * mask
    Zf = np.fft.ifftshift(Zf)

    z_filt = np.fft.ifft2(Zf)
    return z_filt


# -------------------------
# Full pipeline for one smoothing pair
# -------------------------
def compute_pinwheel_density_one_setting(
    tissue,
    width,
    stride,
    Rmin=0.03,
    ratio_thresh=4.0,
    winding_thresh=0.3,
    min_px_count=2,
    lam_min=1.0,
    lam_max=20.0,
    fallback_lam=3.5,
    band_lo=0.5,
    band_hi=5.0,
):

    theta_map, R_map = smooth_orientation_map(
        tissue,
        angle_metric,
        final_width=width,
        final_stride=stride,
        verbose=False
    )

    lam_fft, peak_freq = estimate_column_spacing_from_fft(theta_map, stride_mm=stride)

    if np.isnan(lam_fft) or lam_fft < lam_min or lam_fft > lam_max:
        lam_used = fallback_lam
        lam_source = "fallback"
    else:
        lam_used = lam_fft
        lam_source = "fft"

    # keep wavelengths [0.5λ, 5λ]
    fmin = 1.0 / (band_hi * lam_used)
    fmax = 1.0 / (band_lo * lam_used)

    z = theta_to_complex(theta_map)
    z_bp = bandpass_complex_field(z, stride_mm=stride, fmin_cyc_per_mm=fmin, fmax_cyc_per_mm=fmax)
    theta_bp, R_bp = complex_to_theta_R(z_bp)

    n_pw = detect_pinwheels_from_theta(
        theta_bp,
        R_bp,
        winding_thresh=winding_thresh,
        ratio_thresh=ratio_thresh,
        Rmin=Rmin,
        min_px_count=min_px_count
    )

    edge_size = np.ptp(tissue.positions)
    num_hcol = edge_size / lam_used
    density = n_pw / (num_hcol ** 2)

    return {
        "width": width,
        "stride": stride,
        "H": theta_map.shape[0],
        "W": theta_map.shape[1],
        "lam_used": lam_used,
        "lam_source": lam_source,
        "fft_peak_freq": peak_freq,
        "band_fmin": fmin,
        "band_fmax": fmax,
        "n_pinwheels": n_pw,
        "pinwheel_density": density,
    }


# -------------------------
# Tissue loader
# -------------------------
def load_v1_tissue(config_path, layer):
    cfg = get_cfg(argparse.Namespace(config=config_path, layer=layer, opts=[]))
    variant = get_variant(cfg.variant.name)
    variant.set_eval_cfg(cfg)
    variant.set_eval_model(cfg)

    model = variant.eval_model
    is_tdann = "tdann" in cfg.name
    positions = get_positions(cfg, rescale=is_tdann)[layer]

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


# -------------------------
# Main
# -------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--layer", type=str, required=True)
    parser.add_argument("--out_csv", type=str, required=True)
    args = parser.parse_args()

    widths = np.round(np.arange(1.0, 2.0501, 0.15), 3)
    strides = np.round(np.arange(0.15, 0.5501, 0.10), 3)

    print("Widths:", widths)
    print("Strides:", strides)

    v1 = load_v1_tissue(args.config, args.layer)

    rows = []
    total = len(widths) * len(strides)
    counter = 0

    for width in widths:
        for stride in strides:
            counter += 1
            print(f"\n[{counter}/{total}] width={width:.3f}, stride={stride:.3f}")

            try:
                out = compute_pinwheel_density_one_setting(
                    v1,
                    width=width,
                    stride=stride,
                    Rmin=0.03,
                    ratio_thresh=4.0,
                    winding_thresh=0.3,
                    min_px_count=2,
                    lam_min=1.0,
                    lam_max=20.0,
                    fallback_lam=3.5,
                    band_lo=0.5,
                    band_hi=5.0,
                )

                print(f"  lam_used={out['lam_used']:.4f} ({out['lam_source']}) | "
                      f"n_pw={out['n_pinwheels']} | dens={out['pinwheel_density']:.4f}")

                rows.append(out)

            except Exception as e:
                print("  FAILED:", e)
                rows.append({
                    "width": width,
                    "stride": stride,
                    "lam_used": np.nan,
                    "lam_source": "fail",
                    "fft_peak_freq": np.nan,
                    "band_fmin": np.nan,
                    "band_fmax": np.nan,
                    "n_pinwheels": np.nan,
                    "pinwheel_density": np.nan,
                    "error": str(e),
                })

    df = pd.DataFrame(rows)

    outpath = Path(args.out_csv)
    outpath.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(outpath, index=False)

    print("\nSaved:", outpath)

    # quick summary
    print("\n=== Summary ===")
    print("pinwheel_density mean:", np.nanmean(df["pinwheel_density"]))
    print("pinwheel_density std :", np.nanstd(df["pinwheel_density"]))
    print("lambda mean:", np.nanmean(df["lam_used"]))
    print("lambda std :", np.nanstd(df["lam_used"]))


if __name__ == "__main__":
    main()

import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import math
import csv

from spacetorch.configs import get_cfg
from spacetorch.variants import get_variant
from spacetorch.variants.positions import get_positions
from spacetorch.maps.sine_tissue import get_sine_tissue

from spacetorch.datasets.sine_gratings import SineGrating2019
from spacetorch.maps.smoother import KernelParams
from spacetorch.utils.spatial_utils import indices_within_limits


angle_metric = SineGrating2019.get_metrics(as_dict=True)["angles"]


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
        print(
            f"[smooth_orientation_map] width={final_width} stride={final_stride} "
            f"valid pixels: {np.isfinite(theta_map).sum()}"
        )

    return theta_map, R_map


# -------------------------
# FFT spacing estimator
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
# Main sweep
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

    save_dir = Path(cfg.output_dir) / args.layer / "fft_lambda_sweep"
    save_dir.mkdir(parents=True, exist_ok=True)

    csv_path = save_dir / "fft_lambda_sweep.csv"

    if csv_path.exists():
        print(f"[SKIP] Sweep already exists: {csv_path}")
        return

    v1_tissue = get_sine_tissue(
        cfg.name,
        model,
        positions,
        layer=args.layer,
        output_dir=save_dir,
        smooth_orientation_tuning_curves=False,
        is_swinv2=is_swinv2,
    )

    # --- Sweep ranges ---
    width_list = [0.3, 0.45, 0.6, 0.8, 1.0, 1.25, 1.5]
    stride_list = [0.05, 0.1, 0.15, 0.2, 0.3]

    results = []

    for width in width_list:
        for stride in stride_list:
            theta_map, _ = smooth_orientation_map(
                v1_tissue,
                angle_metric,
                final_width=width,
                final_stride=stride,
                verbose=False,
            )

            lam, peak_freq = estimate_column_spacing_from_fft(
                theta_map,
                stride_mm=stride,
            )

            results.append(
                {
                    "width": width,
                    "stride": stride,
                    "lambda_mm": lam,
                    "peak_freq": peak_freq,
                    "H": theta_map.shape[0],
                    "W": theta_map.shape[1],
                    "valid_pixels": int(np.isfinite(theta_map).sum()),
                }
            )

            print(
                f"width={width:.3f} stride={stride:.3f} "
                f"lambda={lam:.4f} peak_freq={peak_freq:.4f} "
                f"shape={theta_map.shape}"
            )

    # --- Save CSV ---
    csv_path = save_dir / "fft_lambda_sweep.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print("Saved:", csv_path)

    # --- Save NPZ ---
    npz_path = save_dir / "fft_lambda_sweep.npz"
    np.savez(npz_path, results=results)
    print("Saved:", npz_path)

    # -------------------------
    # Plot 1: lambda vs width, grouped by stride
    # -------------------------
    plt.figure(figsize=(6, 4))

    for stride in stride_list:
        xs = []
        ys = []
        for r in results:
            if abs(r["stride"] - stride) < 1e-9:
                xs.append(r["width"])
                ys.append(r["lambda_mm"])
        plt.plot(xs, ys, marker="o", label=f"stride={stride}")

    plt.xlabel("Smoothing width (mm)")
    plt.ylabel("FFT estimated λ (mm)")
    plt.title("FFT hypercolumn spacing λ stability across smoothing")
    plt.legend(fontsize=8)
    plt.tight_layout()

    out1 = save_dir / "fft_lambda_vs_width.png"
    plt.savefig(out1, dpi=300)
    print("Saved:", out1)

    # -------------------------
    # Plot 2: heatmap (width x stride)
    # -------------------------
    heat = np.full((len(width_list), len(stride_list)), np.nan)

    for r in results:
        wi = width_list.index(r["width"])
        si = stride_list.index(r["stride"])
        heat[wi, si] = r["lambda_mm"]

    plt.figure(figsize=(6, 5))
    plt.imshow(heat, aspect="auto", origin="lower")

    plt.xticks(np.arange(len(stride_list)), stride_list)
    plt.yticks(np.arange(len(width_list)), width_list)

    plt.xlabel("Stride (mm)")
    plt.ylabel("Width (mm)")
    plt.title("FFT estimated λ (mm) across smoothing parameters")
    plt.colorbar(label="λ (mm)")
    plt.tight_layout()

    out2 = save_dir / "fft_lambda_heatmap.png"
    plt.savefig(out2, dpi=300)
    print("Saved:", out2)

    # -------------------------
    # Print stability summary
    # -------------------------
    lambdas = np.array([r["lambda_mm"] for r in results if np.isfinite(r["lambda_mm"])])
    if len(lambdas) > 0:
        print("\n==== Stability summary ====")
        print("mean λ:", np.mean(lambdas))
        print("std  λ:", np.std(lambdas))
        print("min  λ:", np.min(lambdas))
        print("max  λ:", np.max(lambdas))
        print("cv   λ:", np.std(lambdas) / np.mean(lambdas))
    else:
        print("No valid λ estimates produced.")


if __name__ == "__main__":
    main()

import argparse
import math
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import patches
from skimage.measure import label

from spacetorch.configs import get_cfg
from spacetorch.variants import get_variant
from spacetorch.variants.positions import get_positions
from spacetorch.maps.sine_tissue import get_sine_tissue, METRIC_DICT
from spacetorch.datasets.sine_gratings import SineGrating2019
from spacetorch.maps.smoother import KernelParams
from spacetorch.utils.spatial_utils import indices_within_limits


angle_metric = SineGrating2019.get_metrics(as_dict=True)["angles"]
_BACKGROUND_CLUSTER = 0


# ============================================================
# Scale bar (same as your original)
# ============================================================
def add_scale_bar(ax, width, height=None, patch_kwargs=None, flipud=False, y_start=None):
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


# ============================================================
# Lambda loading (robust: supports "results" only NPZ)
# ============================================================
def load_lambda_stats_from_fft_npz(npz_path: Path):
    npz_path = Path(npz_path)
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing: {npz_path}")

    data = np.load(npz_path, allow_pickle=True)
    keys = set(data.files)

    if "lambda_median" in keys and "lambda_std" in keys:
        return float(np.asarray(data["lambda_median"]).squeeze()), float(np.asarray(data["lambda_std"]).squeeze())

    if "results" in keys:
        results = data["results"]
        lambdas = []
        for row in results:
            if isinstance(row, dict):
                lam = row.get("lambda_mm", np.nan)
            else:
                try:
                    lam = row["lambda_mm"]
                except Exception:
                    lam = np.nan
            if np.isfinite(lam):
                lambdas.append(float(lam))

        lambdas = np.asarray(lambdas)
        lam_med = float(np.median(lambdas))
        q25, q75 = np.percentile(lambdas, [25, 75])
        iqr = q75 - q25
        lam_std = float(iqr / 1.349) if iqr > 0 else 0.0
        return lam_med, lam_std

    raise KeyError(f"Unrecognized NPZ keys: {sorted(list(keys))}")


def resolve_lambda_from_checkpoint_dir(exp_dir: Path, layer: str):
    npz_path = Path(exp_dir) / layer / "fft_lambda_sweep" / "fft_lambda_sweep.npz"
    lam_med, lam_std = load_lambda_stats_from_fft_npz(npz_path)
    return lam_med, lam_std, npz_path


# ============================================================
# Orientation smoothing (your logic)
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


# ============================================================
# Pinwheel detection (your logic)
# ============================================================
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
        if self.theta is None:
            self.valid = False
            self.centers, self.signs = [], []
            return
        self.valid = True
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

    def detect_pinwheels(self, Rmin=0.01, ratio_thresh=100, winding_thresh=0.3, min_px_count=2):
        if not self.valid:
            return 0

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
                mask = (lbl_map == lab)
                if mask.sum() < min_px_count:
                    continue
                ys, xs = np.where(mask)
                cx, cy = int(xs.mean()), int(ys.mean())
                if not neighbors_ok_8(self.selectivity, cx, cy, Rmin):
                    continue
                self.centers.append((cx, cy))
                self.signs.append(sign)

        return len(self.centers)


# ============================================================
# FFT peak direction (2D) + radial curve for plotting
# ============================================================
def fft_peak_direction(theta_map, tissue):
    """
    Returns:
      freqs (cycles/mm),
      radial_log (log10 radial mean power),
      f_peak_rad (cycles/mm)  <-- use this for λ=1/f on the plot
      (fx, fy) in cycles/mm   <-- use this for orientation / rotated grid
      f_peak_dir (cycles/mm)  <-- magnitude of (fx,fy), 2D max peak
    """
    # complex field for orientation (period pi)
    theta_rad = np.deg2rad(theta_map)
    z = np.exp(1j * 2 * theta_rad)
    z = np.nan_to_num(z - np.nanmean(z))

    H, W = z.shape

    # mm per pixel estimate from tissue extent
    xs = tissue.positions[:, 0]
    ys = tissue.positions[:, 1]
    Lx = float(xs.max() - xs.min())
    Ly = float(ys.max() - ys.min())
    mm_per_px_x = Lx / W
    mm_per_px_y = Ly / H

    # 2D FFT
    F = np.fft.fftshift(np.fft.fft2(z))
    P = np.abs(F) ** 2

    cy, cx = H // 2, W // 2
    yy, xx = np.indices((H, W))

    # ignore DC + very low freq (in pixels)
    rr_px = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    mask2d = rr_px >= 5
    P_masked = P.copy()
    P_masked[~mask2d] = 0.0

    # --- 2D peak for direction ---
    py, px = np.unravel_index(np.argmax(P_masked), P_masked.shape)
    fx = (px - cx) / (W * mm_per_px_x)  # cycles/mm
    fy = (py - cy) / (H * mm_per_px_y)  # cycles/mm
    f_peak_dir = float(np.sqrt(fx ** 2 + fy ** 2))

    # --- radial profile (ring average) in cycles/mm ---
    fx_grid = (xx - cx) / (W * mm_per_px_x)
    fy_grid = (yy - cy) / (H * mm_per_px_y)
    fr_grid = np.sqrt(fx_grid**2 + fy_grid**2)

    fr_max = float(fr_grid.max())
    nbins = 120
    bins = np.linspace(0, fr_max, nbins + 1)
    inds = np.digitize(fr_grid.ravel(), bins) - 1

    radial = np.zeros(nbins, dtype=np.float64)
    counts = np.zeros(nbins, dtype=np.int64)
    P_flat = P.ravel()

    for i, b in enumerate(inds):
        if 0 <= b < nbins:
            radial[b] += P_flat[i]
            counts[b] += 1
    radial /= np.maximum(counts, 1)

    freqs = 0.5 * (bins[:-1] + bins[1:])
    radial_log = np.log10(np.maximum(radial, 1e-12))

    # --- RADIAL peak for λ estimate (this fixes your dashed line) ---
    # ignore tiny freqs near 0 that can dominate
    fmin = 0.05  # cycles/mm; adjust if needed
    valid = freqs >= fmin
    if np.any(valid):
        peak_idx = np.argmax(radial_log[valid])
        peak_idx = np.where(valid)[0][peak_idx]
        f_peak_rad = float(freqs[peak_idx])

        # Optional: sub-bin quadratic refinement (nice, but optional)
        if 1 <= peak_idx < (len(freqs) - 1):
            y0, y1, y2 = radial_log[peak_idx - 1], radial_log[peak_idx], radial_log[peak_idx + 1]
            denom = (y0 - 2 * y1 + y2)
            if abs(denom) > 1e-12:
                delta = 0.5 * (y0 - y2) / denom  # in bins
                df = float(freqs[1] - freqs[0])
                f_peak_rad = float(freqs[peak_idx] + delta * df)
    else:
        f_peak_rad = np.nan

    return freqs, radial_log, f_peak_rad, (fx, fy), f_peak_dir

# ============================================================
# Straight-line overlays (NO contour masks)
# ============================================================
def _clip_line_to_rect(p0, d, W, H):
    """
    Clip parametric line p(t)=p0 + t*d to rectangle [0,W]x[0,H].
    Returns two points or None.
    """
    x0, y0 = p0
    dx, dy = d

    ts = []

    # x=0 and x=W
    if abs(dx) > 1e-9:
        t = (0 - x0) / dx
        y = y0 + t * dy
        if 0 <= y <= H:
            ts.append(t)
        t = (W - x0) / dx
        y = y0 + t * dy
        if 0 <= y <= H:
            ts.append(t)

    # y=0 and y=H
    if abs(dy) > 1e-9:
        t = (0 - y0) / dy
        x = x0 + t * dx
        if 0 <= x <= W:
            ts.append(t)
        t = (H - y0) / dy
        x = x0 + t * dx
        if 0 <= x <= W:
            ts.append(t)

    if len(ts) < 2:
        return None

    t0, t1 = min(ts), max(ts)
    pA = (x0 + t0 * dx, y0 + t0 * dy)
    pB = (x0 + t1 * dx, y0 + t1 * dy)
    return pA, pB


def overlay_rotated_stripes(ax, theta_map, tissue, lam_mm, fx_fy, lw=2.5, alpha=0.6, half=False):
    """
    Draw straight stripes perpendicular to k=(fx,fy). Spacing = lam_mm (or lam_mm/2 if half=True).
    """
    H, W = theta_map.shape
    fx, fy = fx_fy
    k_norm = float(np.sqrt(fx**2 + fy**2))
    if k_norm < 1e-12:
        return

    # normal direction in *pixel coordinates* (unit vector)
    # convert cycles/mm direction to pixel direction: scale by mm_per_px
    xs = tissue.positions[:, 0]
    ys = tissue.positions[:, 1]
    Lx = float(xs.max() - xs.min())
    Ly = float(ys.max() - ys.min())
    mm_per_px_x = Lx / W
    mm_per_px_y = Ly / H

    # k in cycles/mm -> proportional to (fx,fy). Normal in pixel-space:
    nx = fx * mm_per_px_x
    ny = fy * mm_per_px_y
    n_norm = float(np.sqrt(nx**2 + ny**2))
    nx, ny = nx / n_norm, ny / n_norm

    # direction along the stripe
    dx, dy = -ny, nx

    # spacing in pixels
    px_per_mm = H / (np.ptp(tissue._positions) * 0.9)
    spacing_px = (lam_mm / 2.0 if half else lam_mm) * px_per_mm

    # choose constants to cover image: project corners onto normal
    corners = np.array([[0,0],[W,0],[0,H],[W,H]], dtype=float)
    proj = corners[:,0]*nx + corners[:,1]*ny
    cmin, cmax = float(proj.min()), float(proj.max())

    # phase anchoring: start exactly at cmin (so it’s “locked” to the map boundary, not floating)
    c0 = cmin

    # generate lines
    cs = np.arange(c0 - 2*spacing_px, cmax + 2*spacing_px, spacing_px)
    for c in cs:
        # point on line: n · p = c  -> choose p0 = n*c
        p0 = (nx * c, ny * c)
        clipped = _clip_line_to_rect(p0, (dx, dy), W, H)
        if clipped is None:
            continue
        (xA, yA), (xB, yB) = clipped
        ax.plot([xA, xB], [yA, yB], color="black", linewidth=lw, alpha=alpha)


def overlay_rotated_grid(ax, theta_map, tissue, lam_mm, fx_fy, lw=1.8, alpha=0.45):
    """
    “Grid” that respects FFT: two families of parallel lines:
      - stripes perpendicular to k (spacing λ)
      - stripes parallel to k (spacing λ)
    This makes a rotated parallelogram tiling, not an axis-aligned square.
    """
    # family 1: perpendicular to k
    overlay_rotated_stripes(ax, theta_map, tissue, lam_mm, fx_fy, lw=lw, alpha=alpha, half=False)

    # family 2: parallel to k -> equivalently perpendicular to stripe direction
    fx, fy = fx_fy
    overlay_rotated_stripes(ax, theta_map, tissue, lam_mm, (-fy, fx), lw=lw, alpha=alpha, half=False)


# ============================================================
# Plotting helper
# ============================================================
def overlay_pinwheels(ax, pindet, marker_size=18):
    if (pindet is None) or (not pindet.valid) or (len(getattr(pindet, "centers", [])) == 0):
        return 0, 0

    pos = 0
    neg = 0
    for (cx, cy), sign in zip(pindet.centers, pindet.signs):
        color = "white" if sign == +1 else "black"
        ax.scatter([cx], [cy], s=marker_size, color=color, edgecolors="none", zorder=5)
        if sign == +1:
            pos += 1
        else:
            neg += 1
    return pos, neg


# ============================================================
# Main
# ============================================================
def get_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--layer", type=str, required=True)

    p.add_argument("--Rmin", type=float, default=0.01)
    p.add_argument("--ratio_thresh", type=float, default=100)
    p.add_argument("--winding_thresh", type=float, default=0.3)

    p.add_argument("--width_scale", type=float, default=0.5)
    p.add_argument("--stride_scale", type=float, default=0.1)

    p.add_argument("--overlay", type=str, default="grid", choices=["none", "stripes", "grid"])
    p.add_argument("--half_stripes", action="store_true", help="also draw λ/2 stripes (only in stripes mode)")
    p.add_argument("--grid_lw", type=float, default=2.2)
    p.add_argument("--grid_alpha", type=float, default=0.55)

    p.add_argument("--marker_size", type=float, default=18)
    p.add_argument("--out_prefix", type=str, default="pinwheel_fft_viz")

    p.add_argument("opts", default=None, nargs=argparse.REMAINDER)
    return p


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
        is_swinv2=is_swinv2,
    )

    lims = [5, 95]
    v1_tissue.set_mask_by_pct_limits([lims, lims])

    lam_med, lam_std, npz_path = resolve_lambda_from_checkpoint_dir(exp_dir, args.layer)
    width = args.width_scale * lam_med
    stride = args.stride_scale * lam_med

    pindet = PinwheelDetector(v1_tissue, width=width, stride=stride)
    n_pw = pindet.detect_pinwheels(Rmin=args.Rmin, ratio_thresh=args.ratio_thresh, winding_thresh=args.winding_thresh)

    xs = v1_tissue.positions[:, 0]
    ys = v1_tissue.positions[:, 1]
    area_mm2 = float((xs.max() - xs.min()) * (ys.max() - ys.min()))
    num_hcol = area_mm2 / (lam_med ** 2)
    density = float(n_pw / num_hcol)

    # FFT viz (from the SAME theta map you are using for pinwheel detection)
    freqs, radial_log, f_peak_rad, (fx, fy), f_peak_dir = fft_peak_direction(pindet.theta, v1_tissue)
    lam_from_peak = (1.0 / f_peak_rad) if (np.isfinite(f_peak_rad) and f_peak_rad > 1e-12) else np.nan

    # ---- Figure: 3 panels ----
    fig, axs = plt.subplots(1, 3, figsize=(21, 6))

    # (1) radial power
    ax = axs[0]
    ax.plot(freqs, radial_log)
    ax.axvline(f_peak_rad, linestyle="--")
    ax.set_xlabel("Spatial frequency (cycles/mm)")
    ax.set_ylabel("log10 radial power")
    ax.set_title(
        "FFT radial peak\n"
        f"f_peak(radial)={f_peak_rad:.3f} cyc/mm  -> λ={lam_from_peak:.2f} mm\n"
        f"f_peak(2Ddir)={f_peak_dir:.3f} cyc/mm (used for grid direction)\n"
        f"λ_used(from npz median)={lam_med:.2f}±{lam_std:.2f} mm\n"
        f"npz: {npz_path.name}"
    )

    # (2) orientation map
    ax = axs[1]
    orientation_metric = METRIC_DICT["angles"]
    ax.imshow(pindet.theta, cmap=orientation_metric.colormap, interpolation="nearest")
    ax.axis("off")
    ax.set_title(
        f"Orientation map (width={args.width_scale:.2f}λ, stride={args.stride_scale:.2f}λ)\n"
        f"λ_used={lam_med:.2f} mm"
    )

    if args.overlay == "stripes":
        overlay_rotated_stripes(ax, pindet.theta, v1_tissue, lam_med, (fx, fy),
                                lw=args.grid_lw, alpha=args.grid_alpha, half=False)
        if args.half_stripes:
            overlay_rotated_stripes(ax, pindet.theta, v1_tissue, lam_med, (fx, fy),
                                    lw=max(1.0, args.grid_lw * 0.6), alpha=min(0.8, args.grid_alpha + 0.15), half=True)
    elif args.overlay == "grid":
        overlay_rotated_grid(ax, pindet.theta, v1_tissue, lam_med, (fx, fy),
                             lw=args.grid_lw, alpha=args.grid_alpha)

    # scale bar (10 mm like your example)
    total_px = pindet.theta.shape[0]
    total_mm = np.ptp(v1_tissue._positions) * 0.9
    px_per_mm = total_px / total_mm
    add_scale_bar(ax, 10 * px_per_mm, flipud=True)

    # (3) pinwheels overlay
    ax = axs[2]
    ax.imshow(pindet.theta, cmap=orientation_metric.colormap, interpolation="nearest")
    ax.axis("off")
    pos, neg = overlay_pinwheels(ax, pindet, marker_size=args.marker_size)

    if args.overlay == "stripes":
        overlay_rotated_stripes(ax, pindet.theta, v1_tissue, lam_med, (fx, fy),
                                lw=args.grid_lw, alpha=args.grid_alpha, half=False)
        if args.half_stripes:
            overlay_rotated_stripes(ax, pindet.theta, v1_tissue, lam_med, (fx, fy),
                                    lw=max(1.0, args.grid_lw * 0.6), alpha=min(0.8, args.grid_alpha + 0.15), half=True)
    elif args.overlay == "grid":
        overlay_rotated_grid(ax, pindet.theta, v1_tissue, lam_med, (fx, fy),
                             lw=args.grid_lw, alpha=args.grid_alpha)

    add_scale_bar(ax, 10 * px_per_mm, flipud=True)

    ax.set_title(
        "Pinwheels + λ overlay\n"
        f"N={n_pw} (pos={pos}, neg={neg}), area={area_mm2:.2f} mm²\n"
        f"hypercolumns=A/λ²={num_hcol:.1f}\n"
        f"ρ = N / (A/λ²) = {density:.2f}"
    )

    plt.tight_layout()

    out_png = save_dir / f"{args.out_prefix}_3panel.png"
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # also save numeric summary
    out_npz = save_dir / f"{args.out_prefix}_summary.npz"
    np.savez(
        out_npz,
        lambda_used_mm=lam_med,
        lambda_std_mm=lam_std,
        lambda_from_peak_mm=lam_from_peak,
        # f_peak_cyc_per_mm=f_peak,
        fx_cyc_per_mm=fx,
        fy_cyc_per_mm=fy,
        width_mm=width,
        stride_mm=stride,
        n_pinwheels=n_pw,
        pinwheel_density=density,
        area_mm2=area_mm2,
        hypercolumns=num_hcol,
        Rmin=args.Rmin,
        ratio_thresh=args.ratio_thresh,
        winding_thresh=args.winding_thresh,
    )

    print("Saved:", out_png)
    print("Saved:", out_npz)


if __name__ == "__main__":
    main()
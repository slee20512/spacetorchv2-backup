import argparse
import math
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

from spacetorch.configs import get_cfg
from spacetorch.variants import get_variant
from spacetorch.variants.positions import get_positions
from spacetorch.maps.sine_tissue import get_sine_tissue
from spacetorch.datasets.sine_gratings import SineGrating2019

angle_metric = SineGrating2019.get_metrics(as_dict=True)["angles"]


# -------------------------
# Continuous field from raw units
# -------------------------
def build_unit_field(tissue, angle_metric):
    """
    Returns:
      pos: (N,2) float
      zr, zi: (N,) float  where z_i = exp(j*2*theta_i) = zr + j*zi
    """
    pos = tissue.positions.astype(np.float64)
    angles_deg = tissue.get_preferences(angle_metric).astype(np.float64)
    theta = np.deg2rad(angles_deg)
    z = np.exp(1j * 2.0 * theta)  # double-angle complex field
    return pos, z.real, z.imag


def z_at_points_gaussian(kdtree, pos, zr, zi, pts_xy, sigma, support=3.0, eps=1e-12):
    """
    Evaluate continuous z(x,y) at arbitrary points by Gaussian-weighted average
    over nearby units (queried via KDTree).

    pts_xy: (M,2)
    returns:
      z_complex: (M,) complex
      R: (M,) float
    """
    pts_xy = np.asarray(pts_xy, dtype=np.float64)
    rad = support * sigma

    out_zr = np.zeros(len(pts_xy), dtype=np.float64)
    out_zi = np.zeros(len(pts_xy), dtype=np.float64)
    out_w  = np.zeros(len(pts_xy), dtype=np.float64)

    # query neighbors per point
    neigh_lists = kdtree.query_ball_point(pts_xy, r=rad)

    for j, idxs in enumerate(neigh_lists):
        if len(idxs) == 0:
            out_zr[j] = 0.0
            out_zi[j] = 0.0
            out_w[j]  = 0.0
            continue

        p = pts_xy[j]
        q = pos[idxs]
        d2 = np.sum((q - p[None, :]) ** 2, axis=1)

        w = np.exp(-0.5 * d2 / (sigma ** 2))
        ws = float(np.sum(w)) + eps

        out_w[j] = ws
        out_zr[j] = float(np.sum(w * zr[idxs]) / ws)
        out_zi[j] = float(np.sum(w * zi[idxs]) / ws)

    zc = out_zr + 1j * out_zi
    R = np.abs(zc)
    return zc, R, out_w


def phase_circulation_at_center(kdtree, pos, zr, zi, center_xy, sigma, r_circle, n_samples=32, support=3.0):
    """
    Compute integer winding of the double-angle complex field z around a circle.

    winding ≈ +1 or -1 indicates a pinwheel (in z-space).
    """
    cx, cy = float(center_xy[0]), float(center_xy[1])
    ts = np.linspace(0.0, 2.0 * np.pi, n_samples, endpoint=False)

    ring = np.stack([cx + r_circle * np.cos(ts), cy + r_circle * np.sin(ts)], axis=1)
    z_ring, R_ring, _ = z_at_points_gaussian(kdtree, pos, zr, zi, ring, sigma, support=support)

    # If z is near 0 anywhere on the ring, phase is unstable
    if np.any(R_ring < 1e-6):
        return np.nan, np.nan

    phases = np.angle(z_ring)
    phases_u = np.unwrap(phases)
    total = phases_u[-1] - phases_u[0]

    winding = total / (2.0 * np.pi)
    return winding, float(np.median(R_ring))


# -------------------------
# Candidate search + merging
# -------------------------
def generate_candidate_grid(pos, step):
    minx, miny = np.min(pos, axis=0)
    maxx, maxy = np.max(pos, axis=0)

    xs = np.arange(minx, maxx + 1e-9, step, dtype=np.float64)
    ys = np.arange(miny, maxy + 1e-9, step, dtype=np.float64)

    XX, YY = np.meshgrid(xs, ys)
    pts = np.stack([XX.ravel(), YY.ravel()], axis=1)
    return pts, xs, ys


def merge_close_centers(centers, scores, merge_radius):
    """
    Simple greedy non-max suppression:
    keep highest-score center, remove others within merge_radius, repeat.
    """
    centers = np.asarray(centers, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)

    if len(centers) == 0:
        return centers, scores

    order = np.argsort(-scores)
    kept = []

    taken = np.zeros(len(centers), dtype=bool)
    for idx in order:
        if taken[idx]:
            continue
        kept.append(idx)
        d2 = np.sum((centers - centers[idx]) ** 2, axis=1)
        taken |= (d2 <= merge_radius ** 2)

    return centers[kept], scores[kept]


def detect_pinwheels_continuous(
    tissue,
    angle_metric,
    sigma,
    r_circle,
    candidate_step,
    Rmin_center=0.03,
    winding_target=1.0,
    winding_tol=0.35,
    support=3.0,
    n_circle=32,
    merge_radius=None,
    verbose=True,
):
    """
    Returns:
      centers (K,2), signs (K,), windings (K,), Rcenters (K,)
    """
    pos, zr, zi = build_unit_field(tissue, angle_metric)
    kdtree = cKDTree(pos)

    # where we *search* (not the field itself)
    cand_pts, xs, ys = generate_candidate_grid(pos, candidate_step)

    # evaluate center coherence (R) at candidates
    _, R_cand, _ = z_at_points_gaussian(kdtree, pos, zr, zi, cand_pts, sigma, support=support)
    good = R_cand >= Rmin_center
    cand_pts = cand_pts[good]
    R_cand = R_cand[good]

    if verbose:
        print(f"[continuous] candidates: total={len(xs)*len(ys)} kept_by_R={len(cand_pts)} "
              f"(Rmin_center={Rmin_center})")

    centers = []
    signs = []
    windings = []
    scores = []   # used for merging priority
    Rcenters = []

    for p, Rc in zip(cand_pts, R_cand):
        w, Rring_med = phase_circulation_at_center(
            kdtree, pos, zr, zi, p, sigma=sigma, r_circle=r_circle,
            n_samples=n_circle, support=support
        )
        if not np.isfinite(w):
            continue

        # Accept near +/- winding_target (usually 1.0 in double-angle field)
        if abs(abs(w) - winding_target) <= winding_tol:
            centers.append(p)
            signs.append(+1 if w > 0 else -1)
            windings.append(w)
            Rcenters.append(Rc)

            # score: favor strong center coherence and stable ring coherence
            scores.append(float(Rc + 0.25 * Rring_med))

    if verbose:
        print(f"[continuous] raw detections: {len(centers)}")

    if merge_radius is None:
        merge_radius = r_circle  # sensible default

    if len(centers) > 0:
        centers_m, scores_m = merge_close_centers(centers, scores, merge_radius)
        # re-associate the kept indices back to signs/windings/Rcenters by nearest match
        # (greedy matching; fine because kept are subset of original)
        centers_arr = np.asarray(centers, dtype=np.float64)
        keep_idx = []
        for cm in centers_m:
            d2 = np.sum((centers_arr - cm[None, :]) ** 2, axis=1)
            keep_idx.append(int(np.argmin(d2)))

        centers = centers_arr[keep_idx]
        signs = np.asarray(signs, dtype=int)[keep_idx]
        windings = np.asarray(windings, dtype=np.float64)[keep_idx]
        Rcenters = np.asarray(Rcenters, dtype=np.float64)[keep_idx]

    if verbose:
        print(f"[continuous] merged detections: {len(centers)} (merge_radius={merge_radius})")

    return np.asarray(centers), np.asarray(signs), np.asarray(windings), np.asarray(Rcenters)


# -------------------------
# Optional: visualization only (sample field on grid)
# -------------------------
def sample_theta_for_plot(tissue, angle_metric, sigma, plot_step, support=3.0):
    pos, zr, zi = build_unit_field(tissue, angle_metric)
    kdtree = cKDTree(pos)

    pts, xs, ys = generate_candidate_grid(pos, plot_step)
    zc, R, _ = z_at_points_gaussian(kdtree, pos, zr, zi, pts, sigma=sigma, support=support)

    theta = 0.5 * np.angle(zc)  # back to orientation angle
    theta_deg = (np.rad2deg(theta) % 180.0).reshape(len(ys), len(xs))
    R_map = R.reshape(len(ys), len(xs))
    return theta_deg, R_map, xs, ys


# -------------------------
# Main wrapper (Spacetorch plumbing)
# -------------------------
def get_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--layer", type=str, required=True)
    p.add_argument("--e", type=int, default=None)
    p.add_argument("--sigma", type=float, default=0.25, help="Gaussian sigma in sheet units (mm-like).")
    p.add_argument("--r_circle", type=float, default=0.35, help="Circle radius for winding (same units).")
    p.add_argument("--candidate_step", type=float, default=0.15, help="Search grid step (same units).")
    p.add_argument("--Rmin_center", type=float, default=0.03)
    p.add_argument("--winding_tol", type=float, default=0.35)
    p.add_argument("--n_circle", type=int, default=32)
    p.add_argument("--merge_radius", type=float, default=None)
    p.add_argument("--plot_step", type=float, default=0.15)
    p.add_argument("--no_plot", action="store_true")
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
    layer_positions = get_positions(cfg, rescale=is_tdann)[args.layer]

    is_swinv2 = ("swinv2" in cfg.name)

    # define save_dir BEFORE using it
    save_dir = Path(cfg.output_dir) / args.layer / "continuous_pw"
    save_dir.mkdir(parents=True, exist_ok=True)

    v1_tissue = get_sine_tissue(
        cfg.name,
        model,
        layer_positions,
        layer=args.layer,
        output_dir=save_dir,
        smooth_orientation_tuning_curves=False,
        is_swinv2=is_swinv2,
    )

    centers, signs, windings, Rcenters = detect_pinwheels_continuous(
        v1_tissue,
        angle_metric,
        sigma=args.sigma,
        r_circle=args.r_circle,
        candidate_step=args.candidate_step,
        Rmin_center=args.Rmin_center,
        winding_target=1.0,
        winding_tol=args.winding_tol,
        support=3.0,
        n_circle=args.n_circle,
        merge_radius=args.merge_radius,
        verbose=True,
    )
    args = get_parser().parse_args()

    out = dict(
        sigma=args.sigma,
        r_circle=args.r_circle,
        candidate_step=args.candidate_step,
        Rmin_center=args.Rmin_center,
        winding_tol=args.winding_tol,
        n_circle=args.n_circle,
        merge_radius=(args.merge_radius if args.merge_radius is not None else args.r_circle),
        n_pinwheels=int(len(centers)),
        centers=centers,
        signs=signs,
        windings=windings,
        Rcenters=Rcenters,
        edge_size=float(np.ptp(v1_tissue.positions)),
        n_units=int(v1_tissue.positions.shape[0]),
    )

    np.savez(save_dir / "continuous_pinwheels.npz", **out)
    print("Saved:", save_dir / "continuous_pinwheels.npz")

    if args.no_plot:
        return

    # Visualization ONLY: sample the continuous field for plotting background
    theta_deg, R_map, xs, ys = sample_theta_for_plot(
        v1_tissue, angle_metric, sigma=args.sigma, plot_step=args.plot_step
    )

    plt.figure(figsize=(5, 5))
    plt.imshow(theta_deg, origin="lower", extent=[xs[0], xs[-1], ys[0], ys[-1]])
    plt.title(f"{cfg.name} {args.layer}\ncontinuous pinwheels: {len(centers)}")
    if len(centers) > 0:
        plt.scatter(centers[:, 0], centers[:, 1], s=20, c="k")
    plt.xlabel("x (sheet units)")
    plt.ylabel("y (sheet units)")
    plt.tight_layout()
    plt.savefig(save_dir / "theta_with_continuous_pinwheels.png", dpi=200)
    print("Saved:", save_dir / "theta_with_continuous_pinwheels.png")


if __name__ == "__main__":
    main()

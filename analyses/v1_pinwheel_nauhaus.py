#!/usr/bin/env python3
import argparse
import numpy as np
import matplotlib.pyplot as plt


# ----------------------------
# Utilities
# ----------------------------
def wrap_phase(ph):
    """Wrap to (-pi, pi]."""
    return (ph + np.pi) % (2 * np.pi) - np.pi


def to_radians(theta, units):
    if units == "rad":
        return theta.astype(float)
    if units == "deg":
        return np.deg2rad(theta.astype(float))
    raise ValueError(f"Unknown units: {units}")


def nanmean_safe(x):
    m = np.isfinite(x)
    return np.mean(x[m]) if np.any(m) else np.nan


def hanning2d(H, W):
    wy = np.hanning(H)
    wx = np.hanning(W)
    return wy[:, None] * wx[None, :]


def complex_orientation_field(theta_rad):
    """z = exp(i*2*theta). theta in radians (orientation, modulo pi)."""
    return np.exp(1j * 2.0 * theta_rad)


def fftfreq2d(H, W, dx):
    """Return FX, FY grids (cycles per unit), and radial frequency R."""
    fx = np.fft.fftshift(np.fft.fftfreq(W, d=dx))
    fy = np.fft.fftshift(np.fft.fftfreq(H, d=dx))
    FX, FY = np.meshgrid(fx, fy)
    R = np.sqrt(FX**2 + FY**2)
    return FX, FY, R


# ----------------------------
# Optional preprocessing: bandpass filter
# ----------------------------
def bandpass_filter_complex_field(z, dx, f_lo=None, f_hi=None, window=True):
    """
    Bandpass filter a complex field z in spatial frequency (cycles/unit).
    If f_lo or f_hi is None, that side is unbounded.

    window=True applies a Hanning window before FFT (reduces edge leakage).
    """
    H, W = z.shape
    zz = z.copy()

    # fill NaNs with mean (so FFT doesn't blow up)
    finite = np.isfinite(zz.real) & np.isfinite(zz.imag)
    if not np.all(finite):
        m = np.mean(zz[finite]) if np.any(finite) else 0.0 + 0.0j
        zz = zz.copy()
        zz[~finite] = m

    # remove DC mean
    zz = zz - np.mean(zz)

    if window:
        zz = zz * hanning2d(H, W)

    F = np.fft.fftshift(np.fft.fft2(zz))
    Pmask = np.ones((H, W), dtype=bool)

    _, _, R = fftfreq2d(H, W, dx)

    if f_lo is not None:
        Pmask &= (R >= f_lo)
    if f_hi is not None:
        Pmask &= (R <= f_hi)

    F_filt = F * Pmask
    zz_filt = np.fft.ifft2(np.fft.ifftshift(F_filt))

    return zz_filt


# ----------------------------
# Nauhaus/Ringach Local Homogeneity Index (LHI)
# ----------------------------
def gaussian_kernel_fft(H, W, dx, sigma):
    """
    Build a Gaussian kernel in Fourier domain for convolution.
    sigma in same spatial units as dx.
    """
    # spatial frequency grids (cycles/unit)
    FX, FY, _ = fftfreq2d(H, W, dx)

    # Fourier transform of a 2D Gaussian (up to a constant scale factor)
    # If g(x)=exp(-x^2/(2sigma^2)), then G(f)=exp(-2*pi^2*sigma^2*f^2)
    G = np.exp(-2.0 * (np.pi**2) * (sigma**2) * (FX**2 + FY**2))
    return G


def lhi_map(theta_rad, dx, sigma, mask=None, use_filtered_z=None):
    """
    Compute LHI(x) = | Gaussian_sigma * exp(i 2 theta) | / (Gaussian_sigma * 1)
    (normalizes for edges / masks)

    theta_rad: 2D orientation map in radians
    dx: pixel spacing (e.g., mm/pixel)
    sigma: Gaussian std dev in same units as dx (e.g., 0.18 mm)
    mask: optional boolean mask (valid pixels)
    use_filtered_z: optional precomputed complex field z (e.g., bandpassed)
    """
    H, W = theta_rad.shape

    if use_filtered_z is None:
        z = complex_orientation_field(theta_rad)
    else:
        z = use_filtered_z

    if mask is None:
        m = np.ones((H, W), dtype=float)
    else:
        m = mask.astype(float)

    # Fill invalid with 0 so convolution works
    z_weighted = z * m

    # FFT-based convolution
    G = gaussian_kernel_fft(H, W, dx, sigma)

    Z = np.fft.fftshift(np.fft.fft2(z_weighted))
    M = np.fft.fftshift(np.fft.fft2(m))

    z_smooth = np.fft.ifft2(np.fft.ifftshift(Z * G))
    m_smooth = np.fft.ifft2(np.fft.ifftshift(M * G))

    # avoid division by tiny numbers
    denom = np.maximum(np.abs(m_smooth), 1e-12)
    lhi = np.abs(z_smooth) / denom

    # clamp numerical noise
    lhi = np.clip(lhi.real, 0.0, 1.0)
    return lhi


# ----------------------------
# Hypercolumn spacing from FFT peak of z
# ----------------------------
def estimate_hypercolumn_spacing(theta_rad, dx, mask=None, crop_border=0, window=True):
    """
    Estimate Lambda (hypercolumn spacing) using the peak in the FFT power of z=exp(i2theta).
    Returns (Lambda, k_peak) where k_peak is cycles/unit.
    """
    th = theta_rad.copy()
    if crop_border > 0:
        th = th[crop_border:-crop_border, crop_border:-crop_border]
        if mask is not None:
            mask = mask[crop_border:-crop_border, crop_border:-crop_border]

    z = complex_orientation_field(th)

    if mask is not None:
        z = z * mask

    # fill NaNs for FFT
    finite = np.isfinite(z.real) & np.isfinite(z.imag)
    if not np.all(finite):
        m = np.mean(z[finite]) if np.any(finite) else 0.0 + 0.0j
        z = z.copy()
        z[~finite] = m

    z = z - np.mean(z)

    H, W = z.shape
    if window:
        z = z * hanning2d(H, W)

    F = np.fft.fftshift(np.fft.fft2(z))
    P = np.abs(F) ** 2

    _, _, R = fftfreq2d(H, W, dx)

    # suppress tiny low-freq neighborhood around DC
    rmin = 3.0 / (max(H, W) * dx)
    P[R < rmin] = 0.0

    peak_idx = np.unravel_index(np.argmax(P), P.shape)
    k_peak = R[peak_idx]

    if not np.isfinite(k_peak) or k_peak <= 0:
        return np.nan, np.nan

    Lambda = 1.0 / k_peak
    return Lambda, k_peak


# ----------------------------
# Pinwheel detection via winding number on doubled-angle phase
# ----------------------------
def detect_pinwheels(theta_rad, dx, mask=None, crop_border=0):
    """
    Detect pinwheels by winding number on phi = 2*theta (wrapped).
    Uses 2x2 plaquettes and checks if net phase change is near +/- 2pi.

    Returns: list of dicts with x,y (same units as dx), charge (+1/-1).
    """
    th = theta_rad.copy()

    if crop_border > 0:
        th = th[crop_border:-crop_border, crop_border:-crop_border]
        if mask is not None:
            mask = mask[crop_border:-crop_border, crop_border:-crop_border]

    phi = wrap_phase(2.0 * th)
    H, W = phi.shape

    pinwheels = []
    for i in range(H - 1):
        for j in range(W - 1):
            if mask is not None:
                if not (mask[i, j] and mask[i+1, j] and mask[i, j+1] and mask[i+1, j+1]):
                    continue

            p00 = phi[i, j]
            p01 = phi[i, j+1]
            p11 = phi[i+1, j+1]
            p10 = phi[i+1, j]

            d1 = wrap_phase(p01 - p00)
            d2 = wrap_phase(p11 - p01)
            d3 = wrap_phase(p10 - p11)
            d4 = wrap_phase(p00 - p10)

            winding = d1 + d2 + d3 + d4

            # threshold: should be near +/- 2pi; pi is a conservative cutoff
            if np.abs(winding) > np.pi:
                charge = int(np.sign(winding))
                x = (j + 0.5) * dx
                y = (i + 0.5) * dx
                pinwheels.append({"x": x, "y": y, "charge": charge, "winding": float(winding)})

    return pinwheels


def pinwheel_density(theta_rad, dx, mask=None, crop_border=0, window=True):
    """
    Full pipeline:
      - estimate Lambda
      - detect pinwheels
      - compute density rho = N * Lambda^2 / A
    """
    Lambda, k_peak = estimate_hypercolumn_spacing(theta_rad, dx, mask=mask, crop_border=crop_border, window=window)
    pinwheels = detect_pinwheels(theta_rad, dx, mask=mask, crop_border=crop_border)

    N = len(pinwheels)
    N_plus = sum(1 for p in pinwheels if p["charge"] > 0)
    N_minus = sum(1 for p in pinwheels if p["charge"] < 0)

    H, W = theta_rad.shape
    if crop_border > 0:
        H -= 2 * crop_border
        W -= 2 * crop_border

    if mask is None:
        area = (H * dx) * (W * dx)
    else:
        m = mask.copy()
        if crop_border > 0:
            m = m[crop_border:-crop_border, crop_border:-crop_border]
        area = float(np.sum(m)) * (dx ** 2)

    density = np.nan
    if np.isfinite(Lambda) and Lambda > 0 and area > 0:
        density = N * (Lambda ** 2) / area

    return {
        "Lambda": float(Lambda) if np.isfinite(Lambda) else np.nan,
        "k_peak": float(k_peak) if np.isfinite(k_peak) else np.nan,
        "N": int(N),
        "N_plus": int(N_plus),
        "N_minus": int(N_minus),
        "area": float(area),
        "density": float(density) if np.isfinite(density) else np.nan,
        "pinwheels": pinwheels,
    }


# ----------------------------
# I/O
# ----------------------------
def load_theta(path, key=None):
    """
    Supports:
      - .npy (array)
      - .npz (needs key)
    """
    if path.endswith(".npy"):
        return np.load(path)
    if path.endswith(".npz"):
        data = np.load(path)
        if key is None:
            raise ValueError("For .npz input you must provide --key")
        return data[key]
    raise ValueError("Unsupported input format. Use .npy or .npz")


def save_npz(path, **kwargs):
    np.savez(path, **kwargs)


# ----------------------------
# Main
# ----------------------------
def get_parser():
    p = argparse.ArgumentParser(description="Nauhaus-like analysis on a raw orientation map.")
    p.add_argument("--input", required=True, help="Path to theta map (.npy or .npz).")
    p.add_argument("--key", default=None, help="Key for .npz input (ignored for .npy).")
    p.add_argument("--units", choices=["deg", "rad"], default="deg", help="Units of input theta.")
    p.add_argument("--dx", type=float, required=True, help="Pixel spacing in mm (or your sheet units).")
    p.add_argument("--mask_nan", action="store_true", help="Treat NaNs as invalid pixels.")
    p.add_argument("--crop_border", type=int, default=0, help="Crop border (pixels) for FFT & pinwheel detection.")
    p.add_argument("--sigma_lhi", type=float, default=0.18, help="Gaussian sigma for LHI in same units as dx (e.g., 0.18 mm).")
    p.add_argument("--bandpass_lo", type=float, default=None, help="Bandpass low cutoff (cycles/mm).")
    p.add_argument("--bandpass_hi", type=float, default=None, help="Bandpass high cutoff (cycles/mm).")
    p.add_argument("--no_window", action="store_true", help="Disable Hanning windowing in FFT steps.")
    p.add_argument("--out_npz", default="nauhaus_like_results.npz", help="Output NPZ file.")
    p.add_argument("--out_png", default="nauhaus_like_summary.png", help="Output summary figure.")
    return p


def main():
    args = get_parser().parse_args()

    theta_in = load_theta(args.input, key=args.key)

    if theta_in.ndim != 2:
        raise ValueError(f"Expected a 2D map, got shape {theta_in.shape}")

    theta_rad = to_radians(theta_in, args.units)

    mask = None
    if args.mask_nan:
        mask = np.isfinite(theta_rad)

    window = not args.no_window

    # Build complex field
    z = complex_orientation_field(theta_rad)

    # Optional bandpass filter in cycles/unit (cycles/mm if dx is mm)
    z_for_lhi = None
    theta_for_pw = theta_rad

    if args.bandpass_lo is not None or args.bandpass_hi is not None:
        # bandpass on z; for pinwheel detection we can use the filtered phase if desired
        z_filt = bandpass_filter_complex_field(
            z, dx=args.dx, f_lo=args.bandpass_lo, f_hi=args.bandpass_hi, window=window
        )
        z_for_lhi = z_filt

        # Convert filtered z back to orientation (theta) for pinwheel detection
        # z = exp(i2theta) => theta = 0.5 * angle(z), wrapped modulo pi
        theta_for_pw = 0.5 * np.angle(z_filt)
        theta_for_pw = (theta_for_pw + np.pi) % np.pi  # ensure [0, pi)

    # LHI map (Nauhaus)
    lhi = lhi_map(theta_rad, dx=args.dx, sigma=args.sigma_lhi, mask=mask, use_filtered_z=z_for_lhi)

    # Pinwheels + spacing + density
    pw_res = pinwheel_density(theta_for_pw, dx=args.dx, mask=mask, crop_border=args.crop_border, window=window)

    # Save outputs
    pinwheel_xyc = np.array([[p["x"], p["y"], p["charge"]] for p in pw_res["pinwheels"]], dtype=float) \
        if pw_res["N"] > 0 else np.zeros((0, 3), dtype=float)

    save_npz(
        args.out_npz,
        Lambda=pw_res["Lambda"],
        k_peak=pw_res["k_peak"],
        pinwheel_density=pw_res["density"],
        N=pw_res["N"],
        N_plus=pw_res["N_plus"],
        N_minus=pw_res["N_minus"],
        area=pw_res["area"],
        lhi=lhi.astype(np.float32),
        pinwheels_xyc=pinwheel_xyc.astype(np.float32),
    )

    # Plot summary
    fig = plt.figure(figsize=(9, 3))

    ax1 = fig.add_subplot(1, 3, 1)
    im1 = ax1.imshow((theta_for_pw / np.pi) * 180.0, origin="lower")
    ax1.set_title("Orientation map (deg)")
    plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

    ax2 = fig.add_subplot(1, 3, 2)
    im2 = ax2.imshow(lhi, origin="lower", vmin=0, vmax=1)
    ax2.set_title(f"LHI (sigma={args.sigma_lhi:g})")
    plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

    ax3 = fig.add_subplot(1, 3, 3)
    ax3.imshow(lhi, origin="lower", vmin=0, vmax=1)
    if pw_res["N"] > 0:
        xs = pinwheel_xyc[:, 0] / args.dx - 0.5  # back to pixel coords for plotting
        ys = pinwheel_xyc[:, 1] / args.dx - 0.5
        ch = pinwheel_xyc[:, 2]
        ax3.scatter(xs[ch > 0], ys[ch > 0], s=12, marker="+")
        ax3.scatter(xs[ch < 0], ys[ch < 0], s=12, marker="x")
    ax3.set_title(
        f"Pinwheels N={pw_res['N']}\n"
        f"Lambda={pw_res['Lambda']:.3g}, rho={pw_res['density']:.3g}"
    )

    for ax in [ax1, ax2, ax3]:
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout()
    plt.savefig(args.out_png, dpi=200)
    plt.close(fig)

    print("Saved:", args.out_npz)
    print("Saved:", args.out_png)
    print("Lambda:", pw_res["Lambda"])
    print("k_peak:", pw_res["k_peak"])
    print("Pinwheels:", pw_res["N"], "(+:", pw_res["N_plus"], ", -:", pw_res["N_minus"], ")")
    print("Density rho:", pw_res["density"])
    print("Area:", pw_res["area"])


if __name__ == "__main__":
    main()

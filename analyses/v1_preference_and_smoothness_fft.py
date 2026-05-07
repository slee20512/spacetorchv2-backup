import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from spacetorch.configs import get_cfg
from spacetorch.variants import get_variant
from spacetorch.variants.positions import get_positions
from spacetorch.maps import TissueMap
from spacetorch.maps.sine_tissue import get_sine_tissue, METRIC_DICT
from spacetorch.maps.screenshot_maps import (
    NauhausOrientationTissue,
    NauhausSFTissue,
    LivingstoneColorTissue,
)
from spacetorch.utils import array_utils, spatial_utils


# ============================================================
# CONSTANTS (match ResNet18 final kept count)
# ============================================================
N_REF_TOTAL = 100352
N_REF_FINAL = N_REF_TOTAL // 4   # 25088


# ============================================================
# ARGPARSE
# ============================================================
def get_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--layer", type=str, required=True)
    p.add_argument("--skip_cache", action="store_true")
    p.add_argument(
        "opts",
        help="""
Modify config options at the end of the command. For Yacs configs, use
space-separated "PATH.KEY VALUE" pairs.
For python-based LazyConfig, use "path.key=value".
        """.strip(),
        default=None,
        nargs=argparse.REMAINDER,
    )
    return p


args = get_parser().parse_args()


# ============================================================
# HELPERS
# ============================================================
def _is_xarray_dataarray(x):
    return hasattr(x, "dims") and hasattr(x, "sizes") and hasattr(x, "groupby")


def compute_ptp_values(tissue: TissueMap, metric_name: str):
    """
    Returns ptps array of shape (n_units,)
    """
    if not hasattr(tissue, "responses") or tissue.responses is None:
        raise AttributeError("tissue.responses missing")

    da_or_df = tissue.responses._data
    n_units = tissue._positions.shape[0]

    # -----------------------------
    # Case A: pandas-like DataFrame
    # -----------------------------
    if hasattr(da_or_df, "groupby") and hasattr(da_or_df, "columns"):
        df = da_or_df
        if metric_name not in df.columns:
            raise KeyError(f"'{metric_name}' not in responses._data columns: {list(df.columns)}")

        tc = np.array(df.groupby(metric_name).mean()).T  # (n_units, n_conditions)
        ptps = np.ptp(tc, axis=1)
        return ptps

    # -----------------------------
    # Case B: xarray DataArray
    # -----------------------------
    if _is_xarray_dataarray(da_or_df):
        da = da_or_df

        if (metric_name not in da.coords) and (metric_name not in da.dims):
            raise KeyError(
                f"'{metric_name}' not found in DataArray coords/dims.\n"
                f"coords={list(da.coords)}\n"
                f"dims={list(da.dims)}"
            )

        unit_dims = [d for d in da.dims if int(da.sizes[d]) == int(n_units)]
        if len(unit_dims) != 1:
            raise RuntimeError(
                f"Could not uniquely identify unit dim. Expected exactly 1 dim with size={n_units}, "
                f"found {unit_dims} among dims={list(da.dims)} sizes={dict(da.sizes)}"
            )
        unit_dim = unit_dims[0]

        grouped = da.groupby(metric_name).mean()

        metric_dim = metric_name if metric_name in grouped.dims else None
        if metric_dim is None:
            raise RuntimeError(
                f"After groupby, could not find metric dim '{metric_name}'. "
                f"grouped.dims={list(grouped.dims)}"
            )

        reduce_dims = [d for d in grouped.dims if d not in (unit_dim, metric_dim)]
        if len(reduce_dims) > 0:
            grouped = grouped.mean(dim=reduce_dims)

        grouped = grouped.transpose(unit_dim, metric_dim)
        tc = np.asarray(grouped)

        if tc.ndim != 2 or tc.shape[0] != n_units:
            raise RuntimeError(
                f"Unexpected grouped array shape: tc.shape={tc.shape}, expected ({n_units}, n_metric_vals). "
                f"dims={grouped.dims}"
            )

        ptps = np.ptp(tc, axis=1)
        return ptps

    raise TypeError(
        f"Unsupported responses._data type: {type(da_or_df)}. "
        f"Expected pandas-like with .columns or xarray DataArray."
    )


def topk_ptp_indices(tissue: TissueMap, metric_name: str, keep_k: int):
    """
    True TOP-K selection by PTP (largest keep_k values).
    Returns sorted indices.
    """
    ptps = compute_ptp_values(tissue, metric_name)
    n_units = ptps.shape[0]

    if keep_k > n_units:
        keep_k = n_units

    top_idx = np.argsort(ptps)[-keep_k:]
    top_idx = np.sort(top_idx)
    return top_idx, keep_k


# ============================================================
# CURVE EXTRACTION
# ============================================================
def get_curves(
    hypercolumn_width: float,
    tissue: TissueMap,
    name: str,
    metric_name: str,
    shuffle: bool = False,
    num_samples: int = 20,
    sample_size: int = 1000,
    verbose: bool = False,
):
    hcw = hypercolumn_width
    analysis_width = hcw * (4 / 3)
    max_dist = np.sqrt(2 * analysis_width**2) / 2

    bin_edges = np.linspace(0, max_dist, 10)
    midpoints = array_utils.midpoints_from_bin_edges(bin_edges)

    common = {
        "num_samples": num_samples,
        "sample_size": sample_size,
        "bin_edges": bin_edges,
        "shuffle": shuffle,
        "verbose": verbose,
    }

    if name == "macaque":
        _, curves = tissue[metric_name].difference_over_distance(**common)
        return midpoints / hcw, curves

    tissue.reset_unit_mask()
    n_units = tissue._positions.shape[0]

    # True top-N by PTP
    final_idx, final_kept = topk_ptp_indices(tissue, metric_name, keep_k=N_REF_FINAL)

    tissue.unit_mask = final_idx  # IMPORTANT: index mask (V1Map style)

    print(
        f"[{metric_name}] total_units={n_units}, "
        f"final_kept={final_kept} (TOPK PTP, keep_k={N_REF_FINAL})"
    )

    _, curves = tissue.metric_difference_over_distance(distance_cutoff=max_dist, **common)
    return midpoints / hcw, curves


# ============================================================
# SMOOTHNESS
# ============================================================
def get_smoothness(hypercolumn_width: float, tissue: TissueMap, name: str):
    smoothness_results = {"Smoothness": [], "Metric": []}
    curve_dict = {}

    for metric_name in METRIC_DICT.keys():
        distances, curves = get_curves(
            hypercolumn_width,
            tissue,
            name,
            metric_name,
            verbose=False,
        )

        smoos = [spatial_utils.smoothness(c) for c in curves]
        mean_smoothness = np.nanmean(smoos)
        smoothness_results["Smoothness"].append(mean_smoothness)
        smoothness_results["Metric"].append(metric_name)

        # shuffle baseline normalization
        _, chance_curves = get_curves(
            hypercolumn_width,
            tissue,
            name,
            metric_name,
            shuffle=True,
            verbose=False,
        )
        chance_mean = np.nanmean(np.concatenate(chance_curves))
        norm_curves = [c / chance_mean for c in curves]

        curve_dict[metric_name] = {"Distances": distances * 100, "Curves": norm_curves}

    return smoothness_results, curve_dict


# ============================================================
# MAIN
# ============================================================
def main():
    print("==============================================")
    print(f"Running v1_preference_and_smoothness_fft with config={args.config} and layer={args.layer}")
    print("==============================================")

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
        normalize_to_ringach_firing_rates=is_tdann,
        smooth_orientation_tuning_curves=False,
        is_swinv2=is_swinv2,
        skip_cache=args.skip_cache,
    )

    smoothness_results, curve_dict = get_smoothness(3.5, v1_tissue, "not macaque")

    np.save(save_dir / "v1_smoothness_topk.npy", smoothness_results)
    np.savez(save_dir / "v1_preference_topk.npz", **curve_dict)

    # Smoothness bar plot
    plt.figure(figsize=(1.5, 1.5))
    bars = plt.bar(smoothness_results["Metric"], smoothness_results["Smoothness"], color="black")
    for rect in bars:
        h = rect.get_height()
        plt.text(
            rect.get_x() + rect.get_width() / 2.0,
            h,
            f"{h:.3f}",
            ha="center",
            va="bottom",
            fontsize=7,
        )
    plt.ylabel("Smoothness")
    plt.yticks([0, 1])
    plt.savefig(save_dir / "v1_smoothness_topk.png", bbox_inches="tight", dpi=300)

    # Curves plot
    _, axs = plt.subplots(1, 3, figsize=(4.5, 1.5), constrained_layout=True)
    labels = {
        "angles": "Change in\npreferred orientation",
        "sfs": "Change in\nspatial frequency",
        "colors": "Fraction prefer.\nother color",
    }

    for i, (metric_name, res) in enumerate(curve_dict.items()):
        curves = np.stack(res["Curves"])
        mn = np.mean(curves, axis=0)
        se = np.std(curves, axis=0)

        axs[i].plot(res["Distances"], mn, color="black")
        axs[i].fill_between(res["Distances"], mn - se, mn + se, alpha=0.3, facecolor="black")
        axs[i].set_ylabel(labels[metric_name], fontsize=7)
        axs[i].set_yticks([0, 1])
        axs[i].set_xlabel("Pairwise Distance", fontsize=7)

    plt.savefig(save_dir / "v1_preference_topk.png", bbox_inches="tight", dpi=300)

    print("\nSaved:")
    print(save_dir / "v1_smoothness_topk.npy")
    print(save_dir / "v1_preference_topk.npz")
    print(save_dir / "v1_smoothness_topk.png")
    print(save_dir / "v1_preference_topk.png")


if __name__ == "__main__":
    main()

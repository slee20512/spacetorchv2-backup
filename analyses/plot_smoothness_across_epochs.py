"""
Plot smoothness across epochs for multiple lw/lr models.
Reads from smoothness_across_epochs.npz where available,
falls back to reading epoch*_analysis/layer*/v1_smoothness_topk.npy directly.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from pathlib import Path

CKPT_BASE = Path("/ccn2/u/seojinl/spacetorchv2/checkpoints")

MODELS = {
    "lw=0.1, lr=0.003":  "resnet50_mocov2_mixup_tdann_swappedon_mixup_lw01_lowlr",
    "lw=0.1, lr=0.001":  "resnet50_mocov2_mixup_tdann_swappedon_mixup_lw01_lr001",
    "lw=0.25, lr=0.03":  "resnet50_mocov2_mixup_tdann_swappedon_mixup_lw025",
    "lw=0.25, lr=0.003": "resnet50_mocov2_mixup_tdann_swappedon_mixup_lw025_lowlr",
    "lw=0.25, lr=0.001": "resnet50_mocov2_mixup_tdann_swappedon_mixup_lw025_lr001",
    "lw=0.5, lr=0.003":  "resnet50_mocov2_mixup_tdann_swappedon_mixup_lw05_lowlr",
}

LAYERS = ["layer2.0", "layer2.1", "layer2.2"]
METRICS = ["angles", "sfs", "colors"]
METRIC_LABELS = {"angles": "Orientation", "sfs": "Spatial Freq.", "colors": "Color"}


def load_smoothness(model_dir: str):
    """Return dict: (layer, metric) -> (epochs_array, smoothness_array)
    Always reads from individual epoch folders to avoid stale npz files."""
    base = CKPT_BASE / model_dir
    result = {}

    for layer in LAYERS:
        for metric in METRICS:
            epochs, smoothness = [], []
            for ep_dir in sorted(base.glob("epoch*_analysis")):
                fpath = ep_dir / layer / "v1_smoothness_topk.npy"
                if not fpath.exists():
                    continue
                epoch_num = int(ep_dir.name.replace("epoch", "").replace("_analysis", ""))
                data = np.load(fpath, allow_pickle=True).item()
                metric_names = data["Metric"]
                smoothness_vals = data["Smoothness"]
                for m, s in zip(metric_names, smoothness_vals):
                    if m == metric:
                        epochs.append(epoch_num)
                        smoothness.append(s)
            if epochs:
                result[(layer, metric)] = (np.array(epochs), np.array(smoothness))

    return result


# ---- Load all data ----
all_data = {}
for label, model_dir in MODELS.items():
    all_data[label] = load_smoothness(model_dir)
    print(f"Loaded {label}: {len(all_data[label])} (layer, metric) pairs")

# ---- Plot: rows = layers, cols = metrics ----
fig, axes = plt.subplots(
    len(LAYERS), len(METRICS),
    figsize=(4 * len(METRICS), 3.5 * len(LAYERS)),
    sharex=False, sharey=False,
)

# lr=0.003 → blues; lr=0.001 → reds; lr=0.03 → green
# lower lw = darker shade within each lr group
MODEL_COLORS = {
    "lw=0.1, lr=0.003":   "navy",
    "lw=0.25, lr=0.003":  "cornflowerblue",
    "lw=0.5, lr=0.003":   "lightskyblue",
    "lw=0.1, lr=0.001":   "darkred",
    "lw=0.25, lr=0.001":  "tomato",
    "lw=0.25, lr=0.03":   "mediumseagreen",
}

for row, layer in enumerate(LAYERS):
    for col, metric in enumerate(METRICS):
        ax = axes[row, col]
        for label, data in all_data.items():
            if (layer, metric) not in data:
                continue
            epochs, smoothness = data[(layer, metric)]
            if label == "lw=0.25, lr=0.03":
                mask = epochs >= 119
                epochs, smoothness = epochs[mask], smoothness[mask]
            order = np.argsort(epochs)
            ax.plot(epochs[order], smoothness[order], marker="o", markersize=2,
                    color=MODEL_COLORS[label], label=label, linewidth=1.5)

        if row == 0:
            ax.set_title(METRIC_LABELS[metric], fontsize=12)
        if col == 0:
            ax.set_ylabel(f"{layer}\nSmoothness", fontsize=10)
        ax.set_xlabel("Epoch" if row == len(LAYERS) - 1 else "")
        ax.tick_params(labelsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(bottom=0)

# ---- Shared legend (grouped by lr family, lw ascending within each) ----
LEGEND_ORDER = [
    "lw=0.1, lr=0.003",
    "lw=0.25, lr=0.003",
    "lw=0.5, lr=0.003",
    "lw=0.1, lr=0.001",
    "lw=0.25, lr=0.001",
    "lw=0.25, lr=0.03",
]
handle_map = {lbl: h for h, lbl in zip(*axes[0, 0].get_legend_handles_labels())}
ordered_handles = [handle_map[lbl] for lbl in LEGEND_ORDER if lbl in handle_map]
ordered_labels  = [lbl for lbl in LEGEND_ORDER if lbl in handle_map]
fig.legend(ordered_handles, ordered_labels, loc="lower center", ncol=2, fontsize=9,
           bbox_to_anchor=(0.5, -0.07), frameon=True)

fig.suptitle("V1 Smoothness Across Epochs (MoCoV2, ResNet50)", fontsize=13, y=1.01)
plt.tight_layout()

out_path = CKPT_BASE.parent / "analyses" / "smoothness_across_epochs_comparison.png"
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\nSaved figure to: {out_path}")
plt.show()

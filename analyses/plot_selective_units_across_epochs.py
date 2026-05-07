"""
Plot % orientation-selective units across epochs for multiple lw/lr models.
Reads per_selective from circular_variance.npz in each epoch*_analysis/layer/ folder.
"""

import numpy as np
import matplotlib.pyplot as plt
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

# lower lw = darker shade within each lr group
MODEL_COLORS = {
    "lw=0.1, lr=0.003":   "navy",
    "lw=0.25, lr=0.003":  "cornflowerblue",
    "lw=0.5, lr=0.003":   "lightskyblue",
    "lw=0.1, lr=0.001":   "darkred",
    "lw=0.25, lr=0.001":  "tomato",
    "lw=0.25, lr=0.03":   "mediumseagreen",
}

LEGEND_ORDER = [
    "lw=0.1, lr=0.003",
    "lw=0.25, lr=0.003",
    "lw=0.5, lr=0.003",
    "lw=0.1, lr=0.001",
    "lw=0.25, lr=0.001",
    "lw=0.25, lr=0.03",
]


def load_selective(model_dir: str):
    """Return dict: layer -> (epochs_array, per_selective_array)"""
    base = CKPT_BASE / model_dir
    result = {}
    for layer in LAYERS:
        epochs, selective = [], []
        for ep_dir in sorted(base.glob("epoch*_analysis")):
            fpath = ep_dir / layer / "circular_variance.npz"
            if not fpath.exists():
                continue
            epoch_num = int(ep_dir.name.replace("epoch", "").replace("_analysis", ""))
            data = np.load(fpath, allow_pickle=True)
            epochs.append(epoch_num)
            selective.append(float(data["per_selective"]))
        if epochs:
            result[layer] = (np.array(epochs), np.array(selective))
    return result


# ---- Load all data ----
all_data = {}
for label, model_dir in MODELS.items():
    all_data[label] = load_selective(model_dir)
    print(f"Loaded {label}: {[(l, len(v[0])) for l, v in all_data[label].items()]}")

# ---- Plot: 1 row per layer, 1 col (or 3 cols = 1 per layer in a single row) ----
fig, axes = plt.subplots(
    len(LAYERS), 1,
    figsize=(6, 3.5 * len(LAYERS)),
    sharex=False, sharey=False,
)

for row, layer in enumerate(LAYERS):
    ax = axes[row]
    for label, data in all_data.items():
        if layer not in data:
            continue
        epochs, selective = data[layer]
        order = np.argsort(epochs)
        ax.plot(epochs[order], selective[order], marker="o", markersize=2,
                color=MODEL_COLORS[label], label=label, linewidth=1.5)

    ax.set_ylabel(f"{layer}\n% Selective Units", fontsize=10)
    ax.set_xlabel("Epoch" if row == len(LAYERS) - 1 else "")
    ax.tick_params(labelsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)

# ---- Shared legend ----
handle_map = {lbl: h for h, lbl in zip(*axes[0].get_legend_handles_labels())}
ordered_handles = [handle_map[lbl] for lbl in LEGEND_ORDER if lbl in handle_map]
ordered_labels  = [lbl for lbl in LEGEND_ORDER if lbl in handle_map]
fig.legend(ordered_handles, ordered_labels, loc="lower center", ncol=2, fontsize=9,
           bbox_to_anchor=(0.5, -0.07), frameon=True)

fig.suptitle("% Orientation-Selective Units Across Epochs (MoCoV2, ResNet50)", fontsize=13, y=1.01)
plt.tight_layout()

out_path = CKPT_BASE.parent / "analyses" / "selective_units_across_epochs_comparison.png"
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\nSaved figure to: {out_path}")
plt.show()

#!/usr/bin/env python3
"""
Compare spatial loss across pipeline stages for pipeline_bootstrap_tdann_nrounds20.
Uses mixup data (/data2/seojinl/mixup_1_3M_384_v2) instead of ImageNet.

Stages evaluated:
  1. random_weights  + positions_init          (before any optimization)
  2. random_weights  + bootstrap/positions     (after initial swapopt on random features)
  3. checkpoint_XXXX + bootstrap/positions     (during training, all saved epochs)
  4. checkpoint_0199 + round_0/positions       (after final swapopt on trained features)

Run:
  python analyses/compare_spatial_loss_bootstrap_mixup.py \
      --gpu 0 --n-batches 50 --n-runs 10 --batch-size 64 \
      --output results/spatial_loss_bootstrap_stages_mixup.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as tv_models
import torchvision.transforms as T
import torchvision.datasets as datasets

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spacetorch.losses.losses_torch import spatial_correlation_loss, spatial_loss_batch
from spacetorch.variants.positions import NetworkPositions
from spacetorch.utils.torch_utils import resolve_sequential_module_from_str

# ── paths ──────────────────────────────────────────────────────────────────────
BASE = Path("/ccn2/u/seojinl/spacetorchv2/checkpoints/pipeline_bootstrap_tdann_nrounds20")
MIXUP_DIR = "/data2/seojinl/mixup_1_3M_384_v2"

POSITIONS_INIT      = BASE / "positions_init"
BOOTSTRAP_POSITIONS = BASE / "bootstrap" / "positions"
ROUND0_POSITIONS    = BASE / "round_0" / "positions"
ROUND0_CKPTS        = BASE / "round_0" / "checkpoints"


# ── model helpers ──────────────────────────────────────────────────────────────

def build_resnet50() -> nn.Module:
    """Fresh ResNet50 with random weights (no pretrained)."""
    return tv_models.resnet50(weights=None)


def load_resnet50_from_moco_ckpt(ckpt_path: Path) -> nn.Module:
    """Load encoder_q weights from a MoCo v2 checkpoint into a plain ResNet50."""
    model = tv_models.resnet50(weights=None)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    raw = ckpt["state_dict"]
    has_model_prefix = any(k.startswith("module.model.encoder_q") for k in raw)
    prefix = "module.model.encoder_q." if has_model_prefix else "module.encoder_q."
    state_dict = {k[len(prefix):]: v for k, v in raw.items() if k.startswith(prefix)}
    msg = model.load_state_dict(state_dict, strict=False)
    print(f"  loaded {ckpt_path.name}: missing={len(msg.missing_keys)} unexpected={len(msg.unexpected_keys)}")
    return model


# ── feature extraction ─────────────────────────────────────────────────────────

class FeatureHooks:
    def __init__(self, model: nn.Module, layer_names: list):
        self.features: dict = {}
        self._handles = []
        for name in layer_names:
            module = resolve_sequential_module_from_str(model, name)
            self._handles.append(
                module.register_forward_hook(self._make_hook(name))
            )

    def _make_hook(self, name):
        def hook(_, __, out):
            self.features[name] = out
        return hook

    def remove(self):
        for h in self._handles:
            h.remove()


# ── spatial loss eval ──────────────────────────────────────────────────────────

def eval_spatial_loss(model, net_positions, loader, n_batches, n_runs, device):
    """
    Returns {layer_name: mean_spatial_loss} averaged over n_batches mini-batches.
    Each batch contributes n_runs neighborhood samples per layer.
    """
    model.eval().to(device)
    layer_names = sorted(net_positions.layer_positions.keys())
    hooks = FeatureHooks(model, layer_names)

    accum = {name: [] for name in layer_names}

    with torch.no_grad():
        for i, (images, _) in enumerate(loader):
            if i >= n_batches:
                break
            model(images.to(device))

            for name in layer_names:
                feat = hooks.features[name].float()
                pos  = net_positions.layer_positions[name]
                coords = pos.coordinates.to(device)
                nbrs   = pos.neighborhood_indices.to(device)
                loss = spatial_loss_batch(
                    spatial_correlation_loss, feat, coords, nbrs, n_runs=n_runs
                )
                accum[name].append(loss.item())

            if (i + 1) % 10 == 0:
                print(f"    batch {i+1}/{n_batches}", flush=True)

    hooks.remove()
    return {name: float(np.mean(vals)) for name, vals in accum.items()}


# ── main ───────────────────────────────────────────────────────────────────────

def get_loader(batch_size, workers):
    val_tf = T.Compose([
        T.Resize(256),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    dataset = datasets.ImageFolder(str(Path(MIXUP_DIR) / "val"), transform=val_tf)
    return torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True,
        num_workers=workers, pin_memory=False, drop_last=True,
    )


def load_positions(pos_dir: Path) -> NetworkPositions:
    net_pos = NetworkPositions.load_from_dir(pos_dir)
    net_pos.to_torch()
    return net_pos


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu",       type=int,  default=0)
    parser.add_argument("--n-batches", type=int,  default=50)
    parser.add_argument("--n-runs",    type=int,  default=10,
                        help="neighborhood samples per batch per layer")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers",   type=int,  default=8)
    parser.add_argument("--output",    type=str,
                        default="results/spatial_loss_bootstrap_stages_mixup.json")
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    loader = get_loader(args.batch_size, args.workers)

    results = {}  # stage_label -> {layer_name: mean_loss}

    # ── stage 1: random weights + initial positions ────────────────────────────
    print("\n[Stage 1] random weights + positions_init")
    pos = load_positions(POSITIONS_INIT)
    model = build_resnet50()
    results["1_random_weights+positions_init"] = eval_spatial_loss(
        model, pos, loader, args.n_batches, args.n_runs, device
    )

    # ── stage 2: random weights + bootstrap positions ─────────────────────────
    print("\n[Stage 2] random weights + bootstrap/positions")
    pos_bootstrap = load_positions(BOOTSTRAP_POSITIONS)
    # reuse same random model
    results["2_random_weights+bootstrap_positions"] = eval_spatial_loss(
        model, pos_bootstrap, loader, args.n_batches, args.n_runs, device
    )

    # ── stage 3: training checkpoints + bootstrap positions ───────────────────
    ckpt_files = sorted(ROUND0_CKPTS.glob("checkpoint_*.pth"))
    for ckpt_path in ckpt_files:
        epoch_tag = ckpt_path.stem  # e.g. checkpoint_0009
        label = f"3_{epoch_tag}+bootstrap_positions"
        print(f"\n[Stage 3] {epoch_tag} + bootstrap/positions")
        m = load_resnet50_from_moco_ckpt(ckpt_path)
        results[label] = eval_spatial_loss(
            m, pos_bootstrap, loader, args.n_batches, args.n_runs, device
        )

    # ── stage 4: final checkpoint + round_0 positions ─────────────────────────
    print("\n[Stage 4] checkpoint_0199 + round_0/positions")
    pos_round0 = load_positions(ROUND0_POSITIONS)
    m_final = load_resnet50_from_moco_ckpt(ROUND0_CKPTS / "checkpoint_0199.pth")
    results["4_checkpoint_0199+round0_positions"] = eval_spatial_loss(
        m_final, pos_round0, loader, args.n_batches, args.n_runs, device
    )

    # ── save & print ───────────────────────────────────────────────────────────
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to {out_path}")

    # summary: mean loss across all layers per stage
    print("\n=== Summary (mean spatial loss across all layers) ===")
    for stage, layer_losses in results.items():
        mean = np.mean(list(layer_losses.values()))
        print(f"  {stage}: {mean:.4f}")


if __name__ == "__main__":
    main()

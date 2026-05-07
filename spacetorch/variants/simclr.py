import os
import torch
import torchvision.models as models
from pathlib import Path
import argparse
import torch.multiprocessing as mp
try:
    from vissl.models.trunks.vision_transformer import VisionTransformer
    from vissl.data.dataset_catalog import VisslDatasetCatalog
    from vissl.utils.distributed_launcher import launch_distributed
    from vissl.utils.hydra_config import compose_hydra_configuration, convert_to_attrdict
except Exception:
    VisionTransformer = None
    VisslDatasetCatalog = None
    launch_distributed = None
    compose_hydra_configuration = None
    convert_to_attrdict = None
from spacetorch.variants.base_arch import BaseArch
from spacetorch.variants.positions import NetworkPositions
from spacetorch.variants.assets.vissl.hooks import spatial_hook_generator
from spacetorch.variants.assets.simclr.main_lincls import main_worker as simclr_eval_worker


class SimCLR(BaseArch):
    """
    Implements the SimCLR self-supervised learning objective with spatial constraints.
    """
    def __init__(self):
        super().__init__()
        self.cfg = None
        self.eval_cfg = None
        self.model = None
        self.eval_model = None

    def get_model_layernames(self, args):
        return list(args.spatial_loss.spatial_weight.keys())

    def set_cfg(self, args):
        # Build the list of overrides including your custom ones
        overrides = [f"config={args.variant.params.config}"]

        # Add config_override from yaml if present
        if hasattr(args.variant.params, 'config_override') and args.variant.params.config_override:
            overrides.extend(args.variant.params.config_override)

        cfg = compose_hydra_configuration(overrides)
        _, config = convert_to_attrdict(cfg)

        config["CHECKPOINT"]["DIR"] = str(Path(args.output_dir) / "checkpoints")

        # ------------------------------------------------
        # Ensure TRUNK_PARAMS exists (ResNet configs don't have it)
        # ------------------------------------------------
        config["MODEL"]["TRUNK"].setdefault("TRUNK_PARAMS", {})
        config["MODEL"]["TRUNK"]["TRUNK_PARAMS"]["position_dir"] = args.spatial_loss.position_dir
        config["MODEL"]["TRUNK"]["TRUNK_PARAMS"].setdefault("layer_weights", {})

        # ------------------------------------------------
        # Only set layer_weights if using spatial loss
        # ------------------------------------------------
        loss_name = config["LOSS"]["name"]
        if "spatial" in loss_name.lower():
            config["LOSS"][loss_name].setdefault("layer_weights", {})

            for layername, layer_weight in args.spatial_loss.spatial_weight.items():
                # set weights in loss
                config["LOSS"][loss_name]["layer_weights"][layername] = layer_weight

                # set weights in trunk params (used by hooks)
                config["MODEL"]["TRUNK"]["TRUNK_PARAMS"]["layer_weights"][layername] = layer_weight

        # Try to register dataset, but don't fail if already registered
        try:
            VisslDatasetCatalog.register_data(
                name="custom_dataset",
                data_dict={
                    "train": [
                        str(Path(args.variant.params.dataset_path) / "train"),
                        str(Path(args.variant.params.dataset_path) / "train")
                    ],
                    "val": [
                        str(Path(args.variant.params.dataset_path) / "val"),
                        str(Path(args.variant.params.dataset_path) / "val")
                    ],
                }
            )
            print("Dataset registered successfully")
        except AssertionError as e:
            if "already registered" in str(e):
                print("Dataset already registered, skipping...")
            else:
                raise
        # Store run name so WandbMetricsHook can init inside the worker process
        config["NAME"] = args.name

        print("Training config:", config)
        self.cfg = config

    def set_eval_cfg(self, args):
        self.eval_cfg = argparse.Namespace(
            data=args.variant.params.dataset_path,
            arch=args.variant.architecture,
            resume=args.variant.params.pretrained_weights,
            num_classes=1000,

            epochs=100,
            start_epoch=0,
            batch_size=256,

            # FIX: lr=0.1 absolute (not 30).
            # Scale linearly if you increase batch_size: lr = 0.1 * (bs / 256)
            lr=0.1,
            momentum=0.9,
            weight_decay=0.0,

            workers=16,
            print_freq=10,

            dist_backend="nccl",
            dist_url="tcp://127.0.0.1:29500",

            save_dir=Path(args.output_dir) / "eval",
            output_dir=str(args.output_dir),
        )

    def _load_pretrained_weights(self, args, model):
        if not args.variant.params.pretrained_weights:
            print("No pretrained weights specified, using random initialization")
            return

        state_dict = torch.load(args.variant.params.pretrained_weights, map_location="cpu")

        # Handle different checkpoint formats
        if "classy_state_dict" in state_dict:
            state_dict = state_dict["classy_state_dict"]["base_model"]["model"]["trunk"]
        elif "model" in state_dict:
            state_dict = state_dict["model"]

        # Clean up state dict keys
        new_state = {}
        for k, v in state_dict.items():
            k = k.replace("base_model.", "")
            k = k.replace("_feature_blocks.", "")
            k = k.replace("module.", "")
            new_state[k] = v

        msg = model.load_state_dict(new_state, strict=False)
        print(f"Loaded pretrained weights from {args.variant.params.pretrained_weights}")
        print(f"Load message: {msg}")

    def _load_positions(self, position_dir):
        """Load neural network positions from directory"""
        network_positions = NetworkPositions.load_from_dir(position_dir)
        network_positions.to_torch()
        return network_positions.layer_positions

    def set_model(self, args):
        """Set up the training model - this is called by the VISSL framework"""
        print("Model will be created by VISSL distributed launcher")
        pass

    def set_eval_model(self, args):
        import torchvision.models as torchvision_models

        ckpt_path = args.variant.params.pretrained_weights
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if not ckpt_path:
            raise AssertionError("SimCLR eval requires pretrained_weights")

        print(f"[SimCLR eval] Loading weights from {ckpt_path}")

        model = torchvision_models.__dict__[args.variant.architecture](num_classes=1000)

        checkpoint = torch.load(ckpt_path, map_location="cpu")

        if "classy_state_dict" in checkpoint:
            state_dict = checkpoint["classy_state_dict"]["base_model"]["model"]["trunk"]
        elif "model" in checkpoint:
            state_dict = checkpoint["model"]
        else:
            state_dict = checkpoint

        clean_sd = {}
        for k, v in state_dict.items():
            k = k.replace("base_model.", "")
            k = k.replace("_feature_blocks.", "")
            k = k.replace("module.", "")
            clean_sd[k] = v

        msg = model.load_state_dict(clean_sd, strict=False)
        print("[SimCLR eval] load msg:", msg)

        for name, p in model.named_parameters():
            if not name.startswith("fc"):
                p.requires_grad = False

        model.eval()

        self.eval_model = model.to(device)

    def start_training_protocol(self, args):
        """Launch distributed training"""
        if self.cfg is None:
            raise RuntimeError("Config not set. Call set_cfg() first.")

        print("Starting SimCLR training with spatial constraints...")
        launch_distributed(
            cfg=self.cfg,
            node_id=0,
            engine_name="train",
            hook_generator=spatial_hook_generator,
        )

    def set_eval_protocol(self, args):
        print(">>> USING SimCLR LINEAR EVAL (fixed) <<<")

        # ensure backbone is built
        if self.eval_model is None:
            self.set_eval_model(args)

        self.eval_main = simclr_eval_worker

    def start_eval_protocol(self):
        print(">>> Running SimCLR linear eval <<<")

        Path(self.eval_cfg.save_dir).mkdir(parents=True, exist_ok=True)

        ngpus = torch.cuda.device_count()
        if ngpus < 1:
            raise RuntimeError("No CUDA GPUs available for linear eval.")

        # Move backbone to CPU before spawning so each worker can move it to its own GPU
        self.eval_model.cpu()

        mp.spawn(
            self.eval_main,
            nprocs=ngpus,
            args=(ngpus, self.eval_cfg, self.eval_model),
        )
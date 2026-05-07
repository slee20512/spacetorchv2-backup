#!/usr/bin/env python3
import argparse
import torch

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in-ckpt", required=True)
    p.add_argument("--out-ckpt", required=True)
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    ckpt = torch.load(args.in_ckpt, map_location="cpu")
    raw_sd = ckpt.get("state_dict", ckpt)

    new_sd = {}
    kept = 0

    for k, v in raw_sd.items():
        # We want anything that contains encoder_q.<...>
        if "encoder_q." not in k:
            continue

        # Take everything after the first occurrence of "encoder_q."
        suffix = k.split("encoder_q.", 1)[1]

        # Drop fc if it exists (usually it doesn't for MoCo pretrain)
        if suffix.startswith("fc."):
            continue

        # main_lincls expects keys that start with "module.encoder_q."
        new_k = "module.encoder_q." + suffix
        new_sd[new_k] = v
        kept += 1

    if kept == 0:
        raise RuntimeError(
            "No encoder_q weights found. "
            "Print a few keys from your checkpoint and adjust the split rule."
        )

    out = {"state_dict": new_sd}
    torch.save(out, args.out_ckpt)

    if args.verbose:
        print(f"Loaded: {args.in_ckpt}")
        print(f"Saved:  {args.out_ckpt}")
        print(f"Kept encoder_q params: {kept}")
        # show a few example keys
        ex = list(new_sd.keys())[:10]
        print("Example keys:", ex)

if __name__ == "__main__":
    main()
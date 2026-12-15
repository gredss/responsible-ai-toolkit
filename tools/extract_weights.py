"""Extract only the model weights from each best_model.pt (drops AdamW/scheduler state, ~3x smaller).

Usage (run from the repo root, ths_test/):
    python tools/extract_weights.py ../drive/checkpoints ../drive/weights_only

Output layout mirrors the input: <out>/<model>/<Domain>/best_model.pt
Each output file is a plain {"model_state_dict": {...}, "model_name": str} that loads
with torch.load(..., weights_only=True).
"""
import os
import sys

import torch

MODELS = ["lite", "base", "large"]
DOMAINS = ["Education", "Health", "Politics", "Sport", "Technology"]


def main(src: str, dst: str) -> None:
    for model in MODELS:
        for domain in DOMAINS:
            path = os.path.join(src, model, domain, "best_model.pt")
            if not os.path.exists(path):
                print(f"SKIP (missing): {path}")
                continue
            out = os.path.join(dst, model, domain, "best_model.pt")
            if os.path.exists(out):
                print(f"SKIP (exists):  {out}")
                continue
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            slim = {
                "model_state_dict": ckpt["model_state_dict"],
                "model_name": ckpt.get("model_name"),
            }
            os.makedirs(os.path.dirname(out), exist_ok=True)
            torch.save(slim, out)
            print(f"OK {model}/{domain}: {os.path.getsize(path)/1e9:.2f} GB -> {os.path.getsize(out)/1e9:.2f} GB", flush=True)
            del ckpt, slim


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])

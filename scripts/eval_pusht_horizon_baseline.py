"""Evaluate an existing one-step JEPA via autoregressive 1-3-step rollout."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import Subset

from plan import load_model
from scripts.train_pusht_horizon3 import batch_loss, loader, make_dataset, select_windows


@torch.no_grad()
def evaluate(model, data_loader, device):
    total = torch.zeros(3, dtype=torch.float64)
    count = 0
    for obs, actions, _ in data_loader:
        losses = batch_loss(model, obs, actions, device)
        batch = actions.shape[0]
        total += losses.detach().cpu().double() * batch
        count += batch
    return (total / count).tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-model-dir", type=Path, required=True)
    parser.add_argument("--source-epoch", required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-val-windows", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    np.random.seed(args.seed)
    device = torch.device(args.device)
    cfg = OmegaConf.load(args.source_model_dir / "hydra.yaml")
    checkpoint = args.source_model_dir / "checkpoints" / f"model_{args.source_epoch}.pth"
    model = load_model(checkpoint, cfg, cfg.num_action_repeat, device).eval()
    _, default_slicer = make_dataset(args.data_root, "val", cfg, "default", args.seed)
    _, red_slicer = make_dataset(args.data_root, "val", cfg, "redBlock", args.seed)
    if len(default_slicer) != len(red_slicer):
        raise ValueError("Unpaired validation windows")
    red_slicer.slices = default_slicer.slices
    _, indices = select_windows(default_slicer, args.max_val_windows, args.seed + 1)
    result = {"source_checkpoint": str(checkpoint.resolve()), "n_windows": len(indices)}
    for color, slicer in (("default", default_slicer), ("redBlock", red_slicer)):
        data_loader = loader(Subset(slicer, indices), args.batch_size,
                             args.num_workers, False, args.seed + 2)
        result[f"val_{color}_horizon_mse"] = evaluate(model, data_loader, device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

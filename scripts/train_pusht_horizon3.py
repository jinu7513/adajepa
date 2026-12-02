"""Fine-tune a frozen-encoder PushT predictor with 1- or 3-step rollout loss.

The two arms use identical six-frame physical windows and identical action chunks.
Only observed input frames (0:3) enter the rollout. Frames 3:6 are encoded
under no_grad exclusively as loss targets; future observations never enter the
predictor context.
"""

import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Subset

from datasets.img_transforms import default_transform
from datasets.pusht_dset import ColorPairPushTDataset, FixedColorPushTDataset, PushTDataset
from datasets.traj_dset import TrajSlicerDataset
from plan import load_model


def make_dataset(root, split, cfg, kind, seed):
    common = dict(n_rollout=None, transform=default_transform(cfg.img_size),
                  data_path=str(root / split), normalize_action=cfg.normalize_action,
                  with_velocity=True)
    if kind == "cross":
        base = ColorPairPushTDataset(color_domains=("default", "blue", "green"),
                                     color_pair_mode="cross_window_random", color_seed=seed,
                                     **common)
    elif kind == "redBlock":
        base = FixedColorPushTDataset(color_domain="redBlock", **common)
    elif kind == "default":
        base = PushTDataset(**common)
    else:
        raise ValueError(kind)
    return base, TrajSlicerDataset(base, num_frames=6, frameskip=cfg.frameskip)


def select_windows(dataset, maximum, seed):
    generator = torch.Generator().manual_seed(seed)
    count = min(maximum, len(dataset))
    indices = torch.randperm(len(dataset), generator=generator)[:count].tolist()
    return Subset(dataset, indices), indices


def batch_loss(model, obs, actions, device):
    obs = {key: value.to(device, non_blocking=True) for key, value in obs.items()}
    actions = actions.to(device, non_blocking=True)
    if obs["visual"].shape[1] != 6 or actions.shape[1] != 6:
        raise ValueError("Expected six frames and six five-action chunks")
    source = {"visual": obs["visual"][:, :3], "proprio": obs["proprio"][:, :3]}
    future = {"visual": obs.get("visual_target", obs["visual"])[:, 3:6],
              "proprio": obs["proprio"][:, 3:6]}
    with torch.no_grad():
        target = model.encode_obs(future)
    # Context uses only actual frames 0:3. Chunk a_2 leads to z_3; a_3 and a_4
    # lead to z_4 and z_5. The model autoregresses through its own z_3 and z_4.
    rollout, _ = model.rollout(source, actions[:, :5], known_observed_actions=True)
    pred_visual = rollout["visual"][:, 3:6]
    pred_proprio = rollout["proprio"][:, 3:6]
    if pred_visual.shape != target["visual"].shape or pred_proprio.shape != target["proprio"].shape:
        raise ValueError("Rollout/target latent shape mismatch")
    visual_dim = pred_visual.shape[-1]
    proprio_dim = pred_proprio.shape[-1]
    losses = []
    for i in range(3):
        visual = F.mse_loss(pred_visual[:, i], target["visual"][:, i])
        proprio = F.mse_loss(pred_proprio[:, i], target["proprio"][:, i])
        losses.append((visual_dim * visual + proprio_dim * proprio) / (visual_dim + proprio_dim))
    return torch.stack(losses)


def loader(dataset, batch_size, workers, shuffle, seed):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=workers, pin_memory=True,
                      generator=torch.Generator().manual_seed(seed),
                      persistent_workers=workers > 0)


@torch.no_grad()
def evaluate(model, data_loader, device, max_batches):
    model.eval()
    totals = torch.zeros(3, dtype=torch.float64)
    count = 0
    for i, (obs, actions, _) in enumerate(data_loader):
        if i >= max_batches:
            break
        losses = batch_loss(model, obs, actions, device)
        batch = actions.shape[0]
        totals += losses.detach().cpu().double() * batch
        count += batch
    return (totals / count).tolist() if count else [None] * 3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-model-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--loss-horizons", type=int, choices=(1, 3), required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-train-windows", type=int, default=100000)
    parser.add_argument("--max-val-windows", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--wandb-project", default=None)
    args = parser.parse_args()
    if min(args.epochs, args.max_train_windows, args.max_val_windows, args.batch_size) < 1:
        raise ValueError("Epoch/window/batch counts must be positive")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    cfg = OmegaConf.load(args.source_model_dir / "hydra.yaml")
    if (cfg.num_hist, cfg.num_pred, cfg.frameskip) != (3, 1, 5):
        raise ValueError("Expected the released-style 3-history, 1-step, frameskip-5 model")
    checkpoint_path = args.source_model_dir / "checkpoints/model_3.pth"
    model = load_model(checkpoint_path, cfg, cfg.num_action_repeat, device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in model.predictor.parameters():
        parameter.requires_grad_(True)
    optimizer = torch.optim.AdamW(model.predictor.parameters(), lr=args.lr)

    train_base, train_slicer = make_dataset(args.data_root, "train", cfg, "cross", args.seed)
    train_subset, train_indices = select_windows(train_slicer, args.max_train_windows, args.seed)
    _, default_slicer = make_dataset(args.data_root, "val", cfg, "default", args.seed)
    _, red_slicer = make_dataset(args.data_root, "val", cfg, "redBlock", args.seed)
    if len(default_slicer) != len(red_slicer):
        raise ValueError("Unpaired validation window counts")
    red_slicer.slices = default_slicer.slices
    _, val_indices = select_windows(default_slicer, args.max_val_windows, args.seed + 1)
    val_loaders = {
        "default": loader(Subset(default_slicer, val_indices), args.batch_size,
                          args.num_workers, False, args.seed + 2),
        "redBlock": loader(Subset(red_slicer, val_indices), args.batch_size,
                           args.num_workers, False, args.seed + 2),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    config.update(source_checkpoint=str(checkpoint_path.resolve()),
                  train_window_count=len(train_indices), val_window_count=len(val_indices),
                  action_chunks_per_prediction=3, raw_actions_per_chunk=cfg.frameskip,
                  encoder_frozen=True, predictor_trainable=True)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in config.items()}
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (args.output / "train_indices.json").write_text(json.dumps(train_indices) + "\n")
    (args.output / "val_indices.json").write_text(json.dumps(val_indices) + "\n")
    wandb_run = None
    if args.wandb_project:
        import wandb
        wandb_run = wandb.init(project=args.wandb_project,
                               name=f"cross-window-horizon{args.loss_horizons}-seed{args.seed}",
                               dir=str(args.output), config=config)
    train_loader = loader(train_subset, args.batch_size, args.num_workers, True, args.seed)
    with (args.output / "metrics.jsonl").open("w") as metrics_file:
        for epoch in range(1, args.epochs + 1):
            train_base.set_epoch(epoch)
            model.eval()
            model.predictor.train()
            totals = torch.zeros(3, dtype=torch.float64)
            seen = 0
            for step, (obs, actions, _) in enumerate(train_loader, start=1):
                optimizer.zero_grad(set_to_none=True)
                losses = batch_loss(model, obs, actions, device)
                loss = losses[:args.loss_horizons].mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite rollout loss")
                loss.backward()
                optimizer.step()
                batch = actions.shape[0]
                totals += losses.detach().cpu().double() * batch
                seen += batch
                if step % 100 == 0:
                    print(f"epoch={epoch} step={step}/{len(train_loader)} loss={loss.item():.6f}", flush=True)
            row = {"epoch": epoch, "train_windows": seen,
                   "train_horizon_mse": (totals / seen).tolist()}
            for color, val_loader in val_loaders.items():
                row[f"val_{color}_horizon_mse"] = evaluate(model, val_loader, device,
                                                            max_batches=10**9)
            metrics_file.write(json.dumps(row) + "\n")
            metrics_file.flush()
            print(json.dumps(row), flush=True)
            if wandb_run is not None:
                wandb_run.log({"epoch": epoch,
                               **{f"train/h{i+1}_mse": value for i, value in enumerate(row["train_horizon_mse"])},
                               **{f"val/{color}_h{i+1}_mse": value
                                  for color in ("default", "redBlock")
                                  for i, value in enumerate(row[f"val_{color}_horizon_mse"])}})
            ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            ckpt["predictor"] = copy.deepcopy(model.predictor).cpu()
            ckpt["epoch"] = epoch
            ckpt["horizon_finetune"] = {"loss_horizons": args.loss_horizons,
                                        "source_checkpoint": str(checkpoint_path.resolve())}
            (args.output / "checkpoints").mkdir(exist_ok=True)
            torch.save(ckpt, args.output / "checkpoints" / f"model_{epoch}.pth")
    (args.output / "hydra.yaml").write_text((args.source_model_dir / "hydra.yaml").read_text())
    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()

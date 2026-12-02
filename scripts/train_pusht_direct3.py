"""Train a direct 3-step action-conditioned predictor with a frozen encoder.

The h1 control and h1+h2+h3 arm use identical six-frame windows and source
checkpoint. Future visual observations enter only the detached loss targets.
"""

import argparse
import copy
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import Subset

from models.direct_horizon_predictor import DirectHorizonPredictor
from plan import load_model
from scripts.train_pusht_horizon3 import loader, make_dataset, select_windows


def losses_for_batch(world_model, direct, obs, actions, device, *, train_encoder=False,
                     train_action_embedders=False):
    obs = {key: value.to(device, non_blocking=True) for key, value in obs.items()}
    actions = actions.to(device, non_blocking=True)
    if obs["visual"].shape[1] != 6 or actions.shape[1] != 6:
        raise ValueError("Expected six frames and six action chunks")
    source = {"visual": obs["visual"][:, :3], "proprio": obs["proprio"][:, :3]}
    target_obs = {"visual": obs.get("visual_target", obs["visual"])[:, 3:6],
                  "proprio": obs["proprio"][:, 3:6]}
    # a_0,a_1 are executed history. a_2,a_3,a_4 are the candidate sequence.
    if train_encoder or train_action_embedders:
        history = world_model.encode(source, actions[:, :3])
    else:
        with torch.no_grad():
            history = world_model.encode(source, actions[:, :3])
    if train_action_embedders:
        action_emb = world_model.encode_act(actions[:, 2:5])
    else:
        with torch.no_grad():
            action_emb = world_model.encode_act(actions[:, 2:5])
    with torch.no_grad():
        target = world_model.encode_obs(target_obs)
    predicted = direct(history, action_emb)[:, :, 0]
    target_visual = target["visual"][:, :, 0]
    # encode_obs returns visual [B,T,P,D] and proprio [B,T,D].
    target_proprio = target["proprio"]
    visual_dim = direct.visual_dim
    proprio_dim = direct.proprio_dim
    if target_proprio.shape != (*predicted.shape[:2], proprio_dim):
        raise ValueError(f"Unexpected proprio target shape: {target_proprio.shape}")
    losses = []
    persistence_losses = []
    current = history[:, -1, 0]
    for horizon in range(3):
        visual = F.mse_loss(predicted[:, horizon, :visual_dim], target_visual[:, horizon])
        proprio = F.mse_loss(predicted[:, horizon, visual_dim:visual_dim + proprio_dim],
                             target_proprio[:, horizon])
        losses.append((visual_dim * visual + proprio_dim * proprio) / (visual_dim + proprio_dim))
        still_visual = F.mse_loss(current[:, :visual_dim], target_visual[:, horizon])
        still_proprio = F.mse_loss(current[:, visual_dim:visual_dim + proprio_dim],
                                  target_proprio[:, horizon])
        persistence_losses.append((visual_dim * still_visual + proprio_dim * still_proprio)
                                  / (visual_dim + proprio_dim))
    return torch.stack(losses), torch.stack(persistence_losses)


@torch.no_grad()
def evaluate(world_model, direct, data_loader, device):
    direct.eval()
    totals = torch.zeros(3, dtype=torch.float64)
    persistence_totals = torch.zeros(3, dtype=torch.float64)
    count = 0
    for obs, actions, _ in data_loader:
        losses, persistence = losses_for_batch(world_model, direct, obs, actions, device)
        batch = actions.shape[0]
        totals += losses.detach().cpu().double() * batch
        persistence_totals += persistence.detach().cpu().double() * batch
        count += batch
    mse = totals / count
    baseline = persistence_totals / count
    skill = 1 - mse / baseline.clamp_min(1e-12)
    return mse.tolist(), baseline.tolist(), skill.tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-model-dir", type=Path, required=True)
    parser.add_argument("--source-epoch", default="3")
    parser.add_argument("--train-color-mode", choices=("default", "cross"), required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--loss-horizons", type=int, choices=(1, 3), required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-train-windows", type=int, default=100000)
    parser.add_argument("--max-val-windows", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--train-encoder", action="store_true")
    parser.add_argument("--encoder-lr", type=float, default=1e-5)
    parser.add_argument("--train-action-embedders", action="store_true")
    parser.add_argument("--action-lr", type=float, default=5e-4)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--mixed-precision", choices=("no", "bf16"), default="no")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--wandb-project", default=None)
    args = parser.parse_args()
    if min(args.epochs, args.max_train_windows, args.max_val_windows,
           args.batch_size, args.grad_accum_steps) < 1:
        raise ValueError("Epoch/window/batch counts must be positive")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    cfg = OmegaConf.load(args.source_model_dir / "hydra.yaml")
    checkpoint_path = args.source_model_dir / "checkpoints" / f"model_{args.source_epoch}.pth"
    world_model = load_model(checkpoint_path, cfg, cfg.num_action_repeat, device).eval()
    for parameter in world_model.parameters():
        parameter.requires_grad_(False)
    if args.train_encoder:
        for parameter in world_model.encoder.parameters():
            parameter.requires_grad_(True)
    if args.train_action_embedders:
        for module in (world_model.action_encoder, world_model.proprio_encoder):
            for parameter in module.parameters():
                parameter.requires_grad_(True)
    direct = DirectHorizonPredictor(
        world_model.predictor, visual_dim=world_model.encoder.emb_dim,
        proprio_dim=world_model.proprio_dim, action_dim=world_model.action_dim,
    ).to(device)
    groups = [{"params": direct.parameters(), "lr": args.lr}]
    if args.train_encoder:
        groups.append({"params": world_model.encoder.parameters(), "lr": args.encoder_lr})
    if args.train_action_embedders:
        groups.append({"params": list(world_model.action_encoder.parameters())
                       + list(world_model.proprio_encoder.parameters()), "lr": args.action_lr})
    optimizer = torch.optim.AdamW(groups)
    start_epoch = 1
    if args.resume:
        completed = sorted((args.output / "checkpoints").glob("direct_*.pth"),
                           key=lambda path: int(path.stem.split("_")[-1]))
        if completed:
            saved = torch.load(completed[-1], map_location=device, weights_only=False)
            direct.load_state_dict(saved["direct_predictor"].state_dict())
            world_model.encoder.load_state_dict(saved["encoder"].state_dict())
            world_model.action_encoder.load_state_dict(saved["action_encoder"].state_dict())
            world_model.proprio_encoder.load_state_dict(saved["proprio_encoder"].state_dict())
            optimizer.load_state_dict(saved["optimizer"])
            start_epoch = int(saved["epoch"]) + 1
            print(f"Resuming after epoch {start_epoch - 1}", flush=True)

    train_base, train_slicer = make_dataset(args.data_root, "train", cfg,
                                           args.train_color_mode, args.seed)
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
                  future_action_chunks=3, raw_actions_per_chunk=cfg.frameskip,
                  encoder_frozen=not args.train_encoder,
                  action_encoder_frozen=not args.train_action_embedders,
                  direct_simultaneous_predictions=True)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in config.items()}
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    train_index_bytes = np.asarray(train_indices, dtype=np.int64).tobytes()
    (args.output / "train_indices_sha256.txt").write_text(
        hashlib.sha256(train_index_bytes).hexdigest() + "\n")
    (args.output / "val_indices.json").write_text(json.dumps(val_indices) + "\n")
    wandb_run = None
    if args.wandb_project:
        import wandb
        wandb_run = wandb.init(project=args.wandb_project,
                               name=f"{args.train_color_mode}-direct-horizon{args.loss_horizons}-seed{args.seed}",
                               dir=str(args.output), config=config)
    with (args.output / "metrics.jsonl").open("a" if args.resume and start_epoch > 1 else "w") as metrics_file:
        for epoch in range(start_epoch, args.epochs + 1):
            if hasattr(train_base, "set_epoch"):
                train_base.set_epoch(epoch)
            train_loader = loader(train_subset, args.batch_size, args.num_workers,
                                  True, args.seed + epoch)
            direct.train()
            world_model.encoder.eval()
            totals = torch.zeros(3, dtype=torch.float64)
            seen = 0
            optimizer.zero_grad(set_to_none=True)
            for step, (obs, actions, _) in enumerate(train_loader, start=1):
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                    enabled=device.type == "cuda" and args.mixed_precision == "bf16"):
                    losses, _ = losses_for_batch(world_model, direct, obs, actions, device,
                                                train_encoder=args.train_encoder,
                                                train_action_embedders=args.train_action_embedders)
                    loss = losses[:args.loss_horizons].mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite direct horizon loss")
                (loss / args.grad_accum_steps).backward()
                if step % args.grad_accum_steps == 0 or step == len(train_loader):
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                batch = actions.shape[0]
                totals += losses.detach().cpu().double() * batch
                seen += batch
                if step % 100 == 0:
                    print(f"epoch={epoch} step={step}/{len(train_loader)} loss={loss.item():.6f}", flush=True)
            row = {"epoch": epoch, "train_windows": seen,
                   "train_horizon_mse": (totals / seen).tolist()}
            for color, val_loader in val_loaders.items():
                mse, baseline, skill = evaluate(world_model, direct, val_loader, device)
                row[f"val_{color}_horizon_mse"] = mse
                row[f"val_{color}_persistence_mse"] = baseline
                row[f"val_{color}_skill"] = skill
            metrics_file.write(json.dumps(row) + "\n")
            metrics_file.flush()
            print(json.dumps(row), flush=True)
            if wandb_run is not None:
                wandb_run.log({"epoch": epoch,
                               **{f"train/h{i+1}_mse": value for i, value in enumerate(row["train_horizon_mse"])},
                               **{f"val/{color}_h{i+1}_mse": value
                                  for color in ("default", "redBlock")
                                  for i, value in enumerate(row[f"val_{color}_horizon_mse"])}})
            (args.output / "checkpoints").mkdir(exist_ok=True)
            torch.save({"direct_predictor": copy.deepcopy(direct).cpu(),
                        "encoder": copy.deepcopy(world_model.encoder).cpu(), "epoch": epoch,
                        "action_encoder": copy.deepcopy(world_model.action_encoder).cpu(),
                        "proprio_encoder": copy.deepcopy(world_model.proprio_encoder).cpu(),
                        "optimizer": optimizer.state_dict(),
                        "source_checkpoint": str(checkpoint_path.resolve()),
                        "loss_horizons": args.loss_horizons},
                       args.output / "checkpoints" / f"direct_{epoch}.pth")
    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()

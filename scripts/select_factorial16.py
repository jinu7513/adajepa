"""Training-color-only checkpoint selection for a completed factorial run."""

import argparse
import hashlib
import json
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Subset

from datasets.pusht_dset import ColorPairPushTDataset
from datasets.traj_dset import TrajSlicerDataset
from plan import load_model
from scripts.factorial16 import sha256, SOURCE


SOURCE_DIR = SOURCE.parent.parent


def stats(model, loader, device):
    model.eval()
    latent, targets, squared = [], [], []
    with torch.no_grad():
        for obs, act, _ in loader:
            obs = {k: v.to(device) for k, v in obs.items()}
            act = act.to(device)
            source = model.encode(obs, act)
            target_obs = {'visual': obs['visual_target'], 'proprio': obs['proprio']}
            target = model.encode(target_obs, act)
            prediction = model.predict(source[:, :model.num_hist])
            pred_visual = model.visual_only(prediction)
            tgt_visual = model.visual_only(target[:, 1:]).detach()
            squared.append((pred_visual - tgt_visual).float().square().mean((1, 2, 3)).cpu())
            latent.append(model.visual_only(source)[:, 0].mean(1).cpu())
            targets.append(tgt_visual.float().cpu())
    x = torch.cat(latent).float()
    centered = x - x.mean(0)
    singular = torch.linalg.svdvals(centered)
    power = singular.square()
    prob = power / power.sum().clamp_min(1e-12)
    effective_rank = torch.exp(-(prob * prob.clamp_min(1e-12).log()).sum()).item()
    variance = centered.square().mean().item()
    mse = torch.cat(squared).mean().item()
    target_var = torch.cat(targets).var(dim=0, unbiased=False).mean().item()
    return {'visual_mse': mse, 'feature_variance': variance,
            'effective_rank': effective_rank,
            'normalized_error': mse / max(target_var, 1e-12),
            'windows': len(loader.dataset)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('run_dir', type=Path)
    p.add_argument('--sample-windows', type=int, default=256)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()
    run = args.run_dir.resolve()
    override = run.parent / 'execution_protocol.json'
    protocol = json.loads(override.read_text()) if override.is_file() else None
    cfg = OmegaConf.load(run / 'hydra.yaml')
    source_cfg = OmegaConf.load(SOURCE_DIR / 'hydra.yaml')
    transform = hydra.utils.instantiate(cfg.env.dataset.transform)
    dataset = ColorPairPushTDataset(
        data_path=str(Path(cfg.env.dataset.data_path) / 'val'),
        transform=transform, normalize_action=bool(cfg.normalize_action),
        with_velocity=True, color_domains=('default', 'blue', 'green'),
        color_pair_mode=str(cfg.training.color_pair_mode), color_seed=int(cfg.training.seed),
    )
    dataset.set_epoch(0)
    np.random.seed(20261123)
    slicer = TrajSlicerDataset(dataset, num_frames=4, frameskip=5)
    rng = np.random.default_rng(20261123)
    indices = sorted(rng.choice(len(slicer), min(args.sample_windows, len(slicer)), replace=False).tolist())
    loader = DataLoader(Subset(slicer, indices), batch_size=16, num_workers=0)
    baseline = load_model(SOURCE_DIR / 'checkpoints/model_latest.pth', source_cfg,
                          int(source_cfg.num_action_repeat), torch.device(args.device))
    baseline_stats = stats(baseline, loader, args.device)
    del baseline
    rows = {}
    candidate_epochs = (protocol['deployment_epoch'],) if protocol else (3, 5, 10)
    for epoch in candidate_epochs:
        checkpoint = run / f'checkpoints/model_{epoch}.pth'
        if not checkpoint.is_file():
            continue
        model = load_model(checkpoint, cfg, int(cfg.num_action_repeat), torch.device(args.device))
        rows[epoch] = stats(model, loader, args.device)
        rows[epoch]['sha256'] = sha256(checkpoint)
        metadata = torch.load(checkpoint, map_location='cpu', weights_only=False)
        rows[epoch]['optimizer_steps'] = metadata.get('optimizer_steps')
        rows[epoch]['checkpoint_epoch'] = int(metadata['epoch'])
        if rows[epoch]['checkpoint_epoch'] != epoch:
            raise AssertionError('Checkpoint filename and stored epoch disagree')
        del model
    if not rows or (protocol and protocol['deployment_epoch'] not in rows):
        raise RuntimeError('No epoch 3/5/10 checkpoint; selection remains incomplete')
    eligible = [epoch for epoch, row in rows.items()
                if row['feature_variance'] >= 0.5 * baseline_stats['feature_variance']
                and row['effective_rank'] >= 0.5 * baseline_stats['effective_rank']]
    chosen = min(eligible, key=lambda epoch: (rows[epoch]['normalized_error'], epoch)) if eligible else None
    result = {'selected_epoch': chosen, 'baseline': baseline_stats,
              'checkpoint_metrics': rows, 'eligible_epochs': eligible,
              'selection_rule': 'variance and effective rank each at least 50% of released baseline on the same training-color val windows; among eligible minimize normalized error, tie earliest',
              'validation_color': cfg.training.color_pair_mode,
              'sample_seed': 20261123, 'sample_indices_sha256': hashlib.sha256(np.asarray(indices, dtype=np.int64).tobytes()).hexdigest()}
    if protocol:
        result['execution_protocol'] = protocol
        result['selection_rule'] = ('Fixed epoch 5 requested by user on 2026-11-24, '
                                    'subject to the existing variance/effective-rank eligibility gates')
    pending = run / 'selection.tmp'
    pending.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    pending.replace(run / 'selection.json')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

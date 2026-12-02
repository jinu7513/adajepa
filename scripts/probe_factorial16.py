"""Train-color physical-state probes and paired default/red representation checks."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import hydra
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset

from datasets.pusht_dset import FixedColorPushTDataset
from datasets.traj_dset import TrajSlicerDataset
from plan import load_model
from scripts.factorial16 import sha256


class FrameSamples(Dataset):
    def __init__(self, data_root, split, samples, colors, transform):
        self.samples = samples
        self.datasets = {color: FixedColorPushTDataset(data_path=str(data_root / split),
                                                       color_domain=color, transform=transform)
                         for color in set(colors)}
        self.colors = colors

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        episode, frame = self.samples[idx]
        obs, _, state, _ = self.datasets[self.colors[idx]].get_frames(episode, range(frame, frame+1))
        return obs['visual'][0], state[0, 2:5].float()


def sample_states(dataset, count, seed):
    rng = np.random.default_rng(seed)
    episodes = rng.choice(len(dataset), size=count, replace=count > len(dataset))
    return [(int(ep), int(rng.integers(int(dataset.seq_lengths[ep])))) for ep in episodes]


def encode(model, loader, device):
    x, y = [], []
    model.eval()
    with torch.no_grad():
        for image, state in loader:
            feature = model.encoder(model.encoder_transform(image.to(device))).mean(1)
            x.append(feature.float().cpu())
            y.append(state.float())
    return torch.cat(x), torch.cat(y)


def effective_rank(x):
    centered = x - x.mean(0)
    values = torch.linalg.svdvals(centered).square()
    p = values / values.sum().clamp_min(1e-12)
    return float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum()))


@torch.no_grad()
def dynamics(model, root, color, device, count, transform):
    dataset = FixedColorPushTDataset(data_path=str(root / 'val'), color_domain=color,
                                     transform=transform)
    # Same seeded physical windows and within-batch action permutation for each color.
    np.random.seed(20261125)
    windows = TrajSlicerDataset(dataset, 4, 5)
    loader = DataLoader(torch.utils.data.Subset(windows, range(min(count, len(windows)))),
                        batch_size=16, num_workers=0)
    records, rollout_errors = [], []
    for obs, action, states in loader:
        obs = {key: value.to(device) for key, value in obs.items()}
        action = action.to(device)
        encoded = model.encode(obs, action)
        source = model.visual_only(encoded[:, :-1]).float()
        target = model.visual_only(encoded[:, 1:]).float()
        pred = model.visual_only(model.predict(encoded[:, :-1])).float()
        permuted = model.encode(obs, action.roll(1, dims=0))
        wrong = model.visual_only(model.predict(permuted[:, :-1])).float()
        initial_obs = {key: value[:, :1] for key, value in obs.items()}
        rollout_obs, _ = model.rollout(initial_obs, action[:, :-1])
        rollout_errors.append((rollout_obs['visual'][:, 1:].float() - target)
                              .square().mean((-1, -2)).cpu())
        delta, observed = pred - source, target - source
        motion = (states[:, 1:, 2:4] - states[:, :-1, 2:4]).norm(dim=-1)
        angle = states[:, 1:, 4] - states[:, :-1, 4]
        moving = (motion >= 2) | (torch.atan2(angle.sin(), angle.cos()).abs() >= 0.02)
        features = [
            (pred-target).square().mean((-1, -2)),
            (wrong-target).square().mean((-1, -2)),
            observed.square().mean((-1, -2)),
            delta.square().mean((-1, -2)).sqrt(),
            observed.square().mean((-1, -2)).sqrt(),
            torch.nn.functional.cosine_similarity(delta.flatten(2), observed.flatten(2), dim=-1),
        ]
        records.append((moving.flatten(), torch.stack(features, dim=-1).reshape(-1, 6).cpu()))
    moving = torch.cat([item[0] for item in records])
    values = torch.cat([item[1] for item in records])
    keys = ('prediction_mse', 'shuffled_action_mse', 'identity_mse',
            'predicted_delta_rms', 'observed_delta_rms', 'delta_cosine')
    result = {}
    for label, mask in [('all', torch.ones_like(moving)), ('block_moving', moving),
                        ('block_nearly_stationary', ~moving)]:
        subset = values[mask]
        metrics = dict(zip(keys, subset.mean(0).tolist())) if len(subset) else {}
        if metrics:
            metrics['prediction_over_identity'] = metrics['prediction_mse'] / max(metrics['identity_mse'], 1e-12)
        result[label] = {'n': len(subset), **metrics}
    result['all']['open_loop_mse_h1_h2_h3'] = torch.cat(rollout_errors).mean(0).tolist()
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('run_dir', type=Path)
    p.add_argument('--train-samples', type=int, default=1024)
    p.add_argument('--val-samples', type=int, default=256)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()
    run = args.run_dir.resolve()
    cfg = OmegaConf.load(run / 'hydra.yaml')
    selection = json.loads((run / 'selection.json').read_text())
    selected = selection['selected_epoch']
    checkpoint = run / f'checkpoints/model_{selected}.pth'
    checkpoint_hash = sha256(checkpoint)
    if checkpoint_hash != selection['checkpoint_metrics'][str(selected)]['sha256']:
        raise RuntimeError(f'Checkpoint changed after selection: {checkpoint}')
    model = load_model(checkpoint, cfg,
                       int(cfg.num_action_repeat), torch.device(args.device))
    root = Path(cfg.env.dataset.data_path)
    transform = hydra.utils.instantiate(cfg.env.dataset.transform)
    train_base = FixedColorPushTDataset(data_path=str(root / 'train'), color_domain='default')
    val_base = FixedColorPushTDataset(data_path=str(root / 'val'), color_domain='default')
    train_pairs = sample_states(train_base, args.train_samples, 20261123)
    val_pairs = sample_states(val_base, args.val_samples, 20261124)
    if cfg.training.color_pair_mode == 'default_only':
        train_colors = ['default'] * len(train_pairs)
    else:
        train_colors = [['default', 'blue', 'green'][i % 3] for i in range(len(train_pairs))]
    def get(split, pairs, colors):
        ds = FrameSamples(root, split, pairs, colors, transform)
        return encode(model, DataLoader(ds, batch_size=32, num_workers=4), args.device)
    x_train, y_train = get('train', train_pairs, train_colors)
    x_default, y_default = get('val', val_pairs, ['default'] * len(val_pairs))
    x_red, y_red = get('val', val_pairs, ['redBlock'] * len(val_pairs))
    if not torch.allclose(y_default, y_red):
        raise AssertionError('Paired default/red physical state mismatch')
    mean, scale = x_train.mean(0), x_train.std(0).clamp_min(1e-4)
    xt = (x_train - mean) / scale
    # Separate block position and sin/cos angle targets; no red observation fits probes.
    yt = torch.cat((y_train[:, :2] / 512, y_train[:, 2:3].sin(),
                    y_train[:, 2:3].cos()), dim=1)
    ridge = torch.eye(xt.shape[1])
    weights = torch.linalg.solve(xt.T @ xt + ridge, xt.T @ yt)
    bias = yt.mean(0) - xt.mean(0) @ weights
    def probe_metrics(x, y):
        prediction = ((x - mean) / scale) @ weights + bias
        position_rmse_px = float(((prediction[:, :2] * 512 - y[:, :2]).square().mean()).sqrt())
        angle = torch.atan2(prediction[:, 2], prediction[:, 3])
        error = torch.atan2((angle-y[:, 2]).sin(), (angle-y[:, 2]).cos()).abs()
        return {'position_rmse_px': position_rmse_px, 'angle_mae_rad': float(error.mean()),
                'feature_variance': float(x.var(0, unbiased=False).mean()),
                'effective_rank': effective_rank(x)}
    result = {'selected_epoch': selected, 'checkpoint_sha256': checkpoint_hash,
              'train_samples': len(train_pairs),
              'validation_samples': len(val_pairs),
              'probe_training_colors': sorted(set(train_colors)),
              'default': probe_metrics(x_default, y_default),
              'redBlock': probe_metrics(x_red, y_red),
              'paired_default_red_cosine': float(torch.nn.functional.cosine_similarity(x_default, x_red, dim=-1).mean()),
              'paired_default_red_mse': float((x_default-x_red).square().mean()),
              'probe_rule': 'ridge lambda=1 on standardized source-color visual embeddings; train trajectories only; same paired validation states in default/red'}
    result['dynamics'] = {color: dynamics(model, root, color, args.device, args.val_samples, transform)
                          for color in ('default', 'redBlock')}
    pending = run / 'probes.tmp'
    pending.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    pending.replace(run / 'probes.json')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

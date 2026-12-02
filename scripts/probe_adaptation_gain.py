"""Fixed-data adaptation curves; query transitions never enter optimization."""
import argparse
import json
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf
from datasets.pusht_dset import FixedColorPushTDataset
from datasets.traj_dset import TrajSlicerDataset
from plan import load_model
from planning.adajepa import AdaJEPATrainer
from scripts.factorial16 import sha256


def split_segments(obs, actions):
    # Support transitions 0..4; query transitions 5..9. Only boundary frame shared.
    assert actions.shape[1] >= 10 and all(v.shape[1] == 11 for v in obs.values())
    return ({k: v[:, :6] for k, v in obs.items()}, actions[:, :5],
            {k: v[:, 5:11] for k, v in obs.items()}, actions[:, 5:10])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('run', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--samples', type=int, default=64)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    cfg = OmegaConf.load(args.run/'hydra.yaml')
    selection = json.loads((args.run/'selection.json').read_text())
    epoch = selection['selected_epoch']
    checkpoint = args.run/'checkpoints'/f'model_{epoch}.pth'
    digest = sha256(checkpoint)
    assert digest == selection['checkpoint_metrics'][str(epoch)]['sha256']
    model = load_model(checkpoint, cfg, int(cfg.num_action_repeat), torch.device(args.device))
    model.eval()
    trainer = AdaJEPATrainer(model, lr=5e-4, steps=1, finetune_encoder=False,
                            finetune_predictor=True, last_layer_only=True)
    records = []
    for color in ('default', 'redBlock'):
        dataset = FixedColorPushTDataset(data_path=str(Path(cfg.env.dataset.data_path)/'val'),
                                        color_domain=color,
                                        transform=hydra.utils.instantiate(cfg.env.dataset.transform))
        np.random.seed(20261129)
        windows = TrajSlicerDataset(dataset, 11, 5)
        for index in range(min(args.samples, len(windows))):
            obs, act, _ = windows[index]
            support, actions, query, query_actions = split_segments(
                {k: v.unsqueeze(0) for k, v in obs.items()}, act.unsqueeze(0))
            trainer.reset()
            torch.manual_seed(20261129 + index)
            for step in range(11):
                if step:
                    trainer.finetune([support], [actions])
                if step in (0, 1, 5, 10):
                    record = dict(color=color, window=index, physical_slice=windows.slices[index].tolist(),
                                  updates=step,
                                  support_mse=trainer.score_segments([support], [actions])[0],
                                  query_mse=trainer.score_segments([query], [query_actions])[0])
                    records.append(record)
            print(f'{color} window {index+1}/{args.samples}', flush=True)
    payload = dict(checkpoint_sha256=digest, epoch=epoch, samples=args.samples,
                   protocol='fixed-data-v1; seed20261129; val 11 frames stride5; support transitions0:5; query5:10; '
                            'predictor last block+norm Adam lr5e-4; reset per window; repeated single-step optimizer; '
                            'same support reused, not a simulation of recent5 online replay; no query training',
                   records=records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix('.tmp')
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False)+'\n')
    temp.replace(args.output)


if __name__ == '__main__':
    main()

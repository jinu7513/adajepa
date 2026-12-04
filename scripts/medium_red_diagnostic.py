"""Fixed epoch-20 paired validation diagnostic; no training or model selection."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

from epoch_geometry import atomic_json, digest, geometry


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--project', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    sys.path.insert(0, args.project)
    import hydra
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from plan import load_model
    from datasets.medium_color import MediumColorDataset
    torch.set_num_threads(2)
    torch.manual_seed(20261203)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    common = None
    started = time.monotonic()
    for name in ['D0', 'D7', 'S7']:
        target = out / (name + '.json')
        if target.exists():
            raise FileExistsError(target)
        run = Path(args.project) / 'outputs/epochs20' / name
        checkpoint = run / 'checkpoints/model_20.pth'
        cfg = OmegaConf.load(run / 'hydra.yaml')
        cp_hash = digest(checkpoint)
        prior = json.loads((run / 'geometry/epoch_020.json').read_text())
        assert prior['checkpoint_sha256'] == cp_hash
        model = load_model(checkpoint, cfg, cfg.num_action_repeat, 'cpu').eval()
        assert cfg.num_pred == 1 and model.concat_dim == 1
        transform = hydra.utils.instantiate(cfg.env.dataset.transform)
        ds = MediumColorDataset(cfg.env.dataset.data_path, 'val', transform,
                                ['default'], 'default_only', 0, cfg.normalize_action)
        manifest = json.loads((Path(cfg.env.dataset.data_path) / 'manifest.json').read_text())
        assert manifest['test_color'] == 'redBlock'
        assert not set(manifest['train_episodes']) & set(ds.source_ids)
        length = int((cfg.num_hist + 1) * cfg.frameskip)
        valid = [i for i in range(len(ds)) if ds.get_seq_length(i) >= length]
        rng = np.random.default_rng(20261203)
        episodes = rng.choice(valid, 256, replace=False)
        items = [(int(i), int(rng.integers(ds.get_seq_length(i)-length+1))) for i in episodes]
        identities = [(int(ds.source_ids[i]), t) for i, t in items]
        if common is None:
            common = identities
        assert identities == common
        result = dict(protocol='medium-red-val-v1', model=name, epoch=20,
                      checkpoint_sha256=cp_hash, config_sha256=digest(run/'hydra.yaml'),
                      script_sha256=digest(__file__), split='val', seed=20261203,
                      red_cache_domain='redBlock', manifest_sha256=digest(Path(cfg.env.dataset.data_path)/'manifest.json'),
                      source_episode_start_pairs=identities, colors={}, device='cpu',
                      note='256 distinct validation episodes; paired colors and models. '
                           'Pooled visual-token one-step prediction with observed actions and proprio. '
                           'No adaptation, red calibration, epoch/rank selection, or planning.')
        arrays = {}
        for color in ['default', 'red']:
            cache_color = 'redBlock' if color == 'red' else color
            chunks = []
            with torch.inference_mode():
                for start in range(0, len(items), 8):
                    obs, actions = [], []
                    for i, t in items[start:start+8]:
                        ix = list(range(t, t+length, int(cfg.frameskip)))
                        obs.append(dict(visual=ds.visual(i, ix, cache_color), proprio=ds.proprios[i, ix]))
                        actions.append(ds.actions[i, t:t+length].reshape(cfg.num_hist+1, -1))
                    batch = {k: torch.stack([x[k] for x in obs]) for k in ['visual', 'proprio']}
                    z = model.encode(batch, torch.stack(actions))
                    v = model.visual_only(z).float().mean(2)
                    pred = model.visual_only(model.predict(z[:, :cfg.num_hist]))[:, -1].float().mean(1)
                    chunks.append(np.stack([v[:, -2].numpy(), v[:, -1].numpy(), pred.numpy()]))
            features = np.concatenate(chunks, axis=1).astype(np.float64)
            metrics, _ = geometry(*features)
            arrays[color+'_features'] = features
            result['colors'][color] = metrics
            print(name, color, 'prediction/copy', metrics['prediction_over_copy'], flush=True)
        assert digest(checkpoint) == cp_hash
        result['elapsed_cumulative_seconds'] = time.monotonic() - started
        np.savez_compressed(out/(name+'.npz'), **arrays)
        atomic_json(target, result)


if __name__ == '__main__':
    main()

"""Frozen trained inverse heads on corrected, held-out replay features.

No new readout fitting or model updates. Observed visual delta matches the
training head input; predicted delta is a separately labelled transfer check.
"""
import gc
import json
from pathlib import Path
import numpy as np
import torch
from scripts.factorial16 import OUT, sha256
from scripts.adaptation_gain import save
from scripts.probe_transition_subspaces import action_metrics

ROOT = OUT / 'robustness_suite_20261201'
DEST = ROOT / 'inverse_head_audit'
IDS = ['C2', 'C3', 'C6', 'C7', 'D2', 'D3', 'D6', 'D7']
CONDITIONS = ['default', 'redBlock', 'snp1', 'snp5', 'L']


def main():
    torch.set_num_threads(2)
    DEST.mkdir(exist_ok=True)
    results, errors, identities = {}, {}, {}
    for name in IDS:
        directory = ROOT / 'analysis' / name
        meta = json.loads((directory/'results.json').read_text())
        assert (directory/'complete.json').exists() and not meta['smoke']
        cp = OUT / name / 'checkpoints/model_5.pth'
        digest = sha256(cp)
        assert digest == meta['checkpoint_sha256']
        raw = torch.load(cp, map_location='cpu', weights_only=False)
        assert int(raw['epoch']) == 5
        head = raw['factorial_inverse_head'].eval()
        if hasattr(head, 'module'):
            head = head.module
        bank = dict(np.load(directory/'features.npz'))
        records = {}
        saved = {}
        for c in CONDITIONS:
            truth = bank[c+'_actions']
            episode = bank[c+'_episode']
            contact = bank[c+'_contact'].astype(bool)
            records[c] = dict(n=len(truth), trajectories=len(np.unique(episode)))
            for kind in ['observed', 'predicted']:
                delta = torch.from_numpy(bank[c+'_'+kind+'_delta']).float()
                with torch.no_grad():
                    prediction = head.net(delta).numpy()
                assert prediction.shape == truth.shape and np.isfinite(prediction).all()
                loss = .5*np.square(prediction-truth).mean(axis=1)
                records[c][kind] = dict(action_metrics(prediction, truth), half_mse=float(loss.mean()),
                    by_contact={label:dict(n=int(mask.sum()), **action_metrics(prediction[mask], truth[mask]))
                                for label, mask in [('contact', contact), ('no_contact', ~contact)] if mask.any()})
                errors[name, c, kind] = dict(loss=loss, episode=episode, truth=truth, transition=bank[c+'_transition'])
                saved[c+'_'+kind+'_actions'] = prediction
                saved[c+'_'+kind+'_half_mse'] = loss
            saved[c+'_true_actions'] = truth
            saved[c+'_episode'] = episode
            saved[c+'_transition'] = bank[c+'_transition']
        np.savez_compressed(DEST/(name+'_predictions.npz'), **saved)
        results[name] = records
        identities[name] = dict(checkpoint_sha256=digest, features_sha256=sha256(directory/'features.npz'))
        print(name, {c:round(records[c]['observed']['r2'], 4) for c in CONDITIONS}, flush=True)
        del raw, head, bank
        gc.collect()
    comparisons = []
    for direct, residual in [('C2', 'C3'), ('C6', 'C7'), ('D2', 'D3'), ('D6', 'D7')]:
        for c in CONDITIONS:
            for kind in ['observed', 'predicted']:
                before, after = errors[direct, c, kind], errors[residual, c, kind]
                for k in ['episode', 'transition', 'truth']:
                    assert np.array_equal(before[k], after[k])
                eps = np.unique(before['episode'])
                difference = np.array([(after['loss']-before['loss'])[before['episode']==e].mean() for e in eps])
                ix = np.random.default_rng(20261201).integers(0, len(eps), (20000, len(eps)))
                comparisons.append(dict(direct=direct, residual=residual, condition=c, input=kind,
                    trajectories=len(eps), delta_half_mse=float(difference.mean()),
                    trajectory_bootstrap_ci95=np.quantile(difference[ix].mean(1), [.025,.975]).tolist()))
    payload = dict(protocol='Trained checkpoint inverse MLP, frozen epoch5; no refit, no adaptive updates. Input=mean-pooled same-color visual delta; target=5 consecutive normalized2D actions (10D). Observed delta is the trained input; predicted delta transfer is secondary and its predictor receives action. Features use corrected no-physics-tick pose rendering. 15 held-out trajectories,270 windows/condition; actualL physics. No training-seed generality claim. Negative paired delta_half_mse favors residual. Exploratory unadjusted trajectory bootstrap.',
                   source_sha256=sha256(Path(__file__)), identities=identities, results=results, comparisons=comparisons)
    save(DEST/'results.json', payload)
    lines = ['# Trained inverse head audit', '', payload['protocol'], '',
             '| Model | Input | Default R2 | Red R2 | SNP1 R2 | SNP5 R2 | L R2 |',
             '|---|---|---:|---:|---:|---:|---:|']
    for name, rec in results.items():
        for kind in ['observed', 'predicted']:
            lines.append('| '+' | '.join([name, kind]+[f"{rec[c][kind]['r2']:.4f}" for c in CONDITIONS])+' |')
    lines += ['', 'Primary residual comparison: observed input, trained heads.', '',
              '| Pair | Condition | Residual minus direct half-MSE | Trajectory bootstrap95% |',
              '|---|---|---:|---|']
    for item in comparisons:
        if item['input'] != 'observed':
            continue
        lo, hi = item['trajectory_bootstrap_ci95']
        lines.append(f"| {item['direct']} to {item['residual']} | {item['condition']} | {item['delta_half_mse']:+.5f} | [{lo:+.5f}, {hi:+.5f}] |")
    (DEST/'report.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    main()

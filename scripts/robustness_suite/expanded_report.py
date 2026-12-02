"""Update paired contrasts as cells finish; keep training seeds separate."""
import argparse
import json
import time
import zipfile
import numpy as np
from scripts.robustness_suite.expanded import DEST, CONDITIONS, CORE, read
from scripts.adaptation_gain import save


def compute(payload):
    lookup = {(c['training_seed'], c['id'], c['condition'], c['planner'], c['adaptive']):
              np.array([c['outcomes'][str(i)] for i in range(50)], dtype=float)
              for c in payload['cells'] if c['successes'] is not None}
    index = np.random.default_rng(20261201).integers(0, 50, (10000, 50))
    results = []

    def contrast(label, terms, **context):
        if not all(key in lookup for key, weight in terms):
            return
        x = sum(weight*lookup[key] for key, weight in terms)
        bs = x[index].mean(1)*100
        results.append(dict(contrast=label, **context, pp=float(x.mean()*100),
                            task_bootstrap_ci95=np.quantile(bs, [.025, .975]).tolist()))

    for seed in (0, 1):
        names = sorted({k[1] for k in lookup if k[0] == seed})
        for c in CONDITIONS:
            for name in names:
                for p in ('cem', 'gd'):
                    contrast('adaptive ON minus OFF', [((seed, name, c, p, True), 1), ((seed, name, c, p, False), -1)],
                             training_seed=seed, id=name, condition=c, planner=p)
                for a in (False, True):
                    contrast('GD minus CEM', [((seed, name, c, 'gd', a), 1), ((seed, name, c, 'cem', a), -1)],
                             training_seed=seed, id=name, condition=c, adaptive=a)
                contrast('adaptive gain: GD minus CEM', [((seed, name, c, p, a), (1 if p == 'gd' else -1)*(1 if a else -1))
                         for p in ('cem', 'gd') for a in (False, True)], training_seed=seed, id=name, condition=c)
            for p in ('cem', 'gd'):
                for a in (False, True):
                    for high, low in [('C7', 'C0'), ('D7', 'D0'), ('C7', 'D7'), ('C0', 'D0'), ('C7', 'C5'), ('C7', 'C6'), ('D7', 'D5'), ('D7', 'D6')]:
                        contrast(high+' minus '+low, [((seed, high, c, p, a), 1), ((seed, low, c, p, a), -1)],
                                 training_seed=seed, condition=c, planner=p, adaptive=a)
                    contrast('C minus D bundled 7-0 gain', [((seed, name, c, p, a), w) for name, w in [('C7', 1), ('C0', -1), ('D7', -1), ('D0', 1)]],
                             training_seed=seed, condition=c, planner=p, adaptive=a)
                    for sigreg in (False, True):
                        offset = 4 if sigreg else 0
                        for prefix in ('C', 'D'):
                            contrast(prefix+' residual x inverse', [((seed, prefix+str(offset+i), c, p, a), w)
                                     for i, w in [(3, 1), (1, -1), (2, -1), (0, 1)]],
                                     training_seed=seed, condition=c, planner=p, adaptive=a, sigreg=sigreg)
                for prefix in ('C', 'D'):
                    contrast(prefix+' adaptive gain: model7 minus model0', [((seed, prefix+str(n), c, p, a), w*(1 if a else -1))
                             for n, w in [(7, 1), (0, -1)] for a in (False, True)],
                             training_seed=seed, condition=c, planner=p)
    seed_summary = []
    for name in CORE:
        for c in CONDITIONS:
            for p in ('cem', 'gd'):
                for a in (False, True):
                    keys = [(seed, name, c, p, a) for seed in (0, 1)]
                    if not all(k in lookup for k in keys):
                        continue
                    rates = [float(lookup[k].mean()*100) for k in keys]
                    seed_summary.append(dict(id=name, condition=c, planner=p, adaptive=a, training_seeds=[0, 1],
                        rates_percent=rates, mean_percent=float(np.mean(rates)), sample_std_pp=float(np.std(rates, ddof=1))))
    return dict(completed=payload['completed'], total=400, bootstrap_seed=20261201, bootstrap_samples=10000,
        caution='Exploratory, unadjusted paired task bootstrap within each training seed. Not confidence intervals over training seeds. Two-seed mean/std is descriptive. Tasks paired within condition; T/L are distinct physical tasks. C/D also differs in training color exposure.',
        contrasts=results, two_seed_summary=seed_summary)


def refresh(payload):
    stats = compute(payload)
    save(DEST/'paired_statistics.json', stats)
    lines = ['# Matched adaptive/planner/seed contrasts', '', stats['caution'], '',
             f"Deployment completion: {payload['completed']}/400.", '',
             '| Seed | Contrast | Model | Environment | Planner | Adaptive | SIGReg | Difference(pp) | Task bootstrap95% |',
             '|---|---|---|---|---|---|---|---:|---:|']
    for r in stats['contrasts']:
        lo, hi = r['task_bootstrap_ci95']
        lines.append('| ' + ' | '.join([str(r['training_seed']), r['contrast'], r.get('id', '—'), r['condition'],
            r.get('planner', 'both'), str(r.get('adaptive', 'both')), str(r.get('sigreg', '—')),
            f"{r['pp']:+.1f}", f'[{lo:+.1f}, {hi:+.1f}]']) + ' |')
    (DEST/'paired_report.md').write_text('\n'.join(lines)+'\n')
    if payload['completed'] == 400:
        with zipfile.ZipFile(DEST/'gpt_handoff.zip', 'w', zipfile.ZIP_DEFLATED) as z:
            for name in ['report.md', 'results.json', 'paired_report.md', 'paired_statistics.json', 'protocol.json', 'source_hashes.json']:
                z.write(DEST/name, name)
    save(DEST/'statistics_status.json', dict(state='complete' if payload['completed'] == 400 else 'watching',
         completed=payload['completed'], contrasts=len(stats['contrasts']), updated_unix=time.time()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--once', action='store_true')
    args = p.parse_args()
    previous = None
    while True:
        payload = read(DEST/'results.json')
        if payload and payload['completed'] != previous:
            refresh(payload)
            previous = payload['completed']
        if args.once or previous == 400:
            return
        time.sleep(30)


if __name__ == '__main__':
    main()

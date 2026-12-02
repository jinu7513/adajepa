"""Aggregate only completed paired MPC evaluations; leave missing cells explicit."""

import argparse
import fcntl
import csv
import json
import math
import statistics
from pathlib import Path

if __package__:
    from .factorial16 import evaluation_identity
else:
    from factorial16 import evaluation_identity


def wilson(n, k):
    z = 1.96
    p = k / n
    denominator = 1 + z*z/n
    center = (p + z*z/(2*n))/denominator
    radius = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/denominator
    return center-radius, center+radius


def outcomes(path, require_marker=True, expected=None, episodes=50):
    if require_marker:
        marker = path / 'complete.json'
        if not marker.is_file():
            return None
        if expected is not None and json.loads(marker.read_text()) != expected:
            return None
    log = path / 'per_iter_logs.json'
    if not log.is_file():
        return None
    latest = {}
    for line in log.read_text().splitlines():
        row = json.loads(line)
        sample = int(row['sample_idx'])
        prior = latest.get(sample)
        if row['step'] != (prior['step'] + 1 if prior else 1) or type(row['success']) is not bool:
            return None
        latest[sample] = row
    if sorted(latest) != list(range(episodes)):
        return None
    return {i: bool(row['success']) for i, row in latest.items()}


def contrast(rates, appearance, color, sigreg):
    prefix = 'D' if appearance == 'default_only' else 'C'
    base = 4 * sigreg
    keys = [f'{prefix}{base+n}' for n in range(4)]
    vals = [rates.get((key, color)) for key in keys]
    if any(v is None for v in vals):
        return None
    d, r, i, ri = vals
    return {'appearance': appearance, 'environment': color, 'sigreg': bool(sigreg),
            'effect_residual_at_inverse_off': r-d,
            'effect_inverse_at_direct': i-d,
            'interaction_residual_inverse': ri-r-i+d}


def marginal_contrasts(rates, appearance, color):
    prefix = 'D' if appearance == 'default_only' else 'C'
    values = [rates.get((f'{prefix}{n}', color)) for n in range(8)]
    if any(v is None for v in values):
        return None
    result = {'appearance': appearance, 'environment': color}
    bits = {'residual': 1, 'inverse': 2, 'sigreg': 4}
    for name, bit in bits.items():
        result[f'marginal_{name}'] = sum(values[n] for n in range(8) if n & bit)/4 - sum(values[n] for n in range(8) if not n & bit)/4
    for a, b in (('residual', 'inverse'), ('residual', 'sigreg'), ('inverse', 'sigreg')):
        ba, bb = bits[a], bits[b]
        means = {(ia, ib): sum(values[n] for n in range(8) if bool(n & ba) == bool(ia) and bool(n & bb) == bool(ib))/2
                 for ia in (0, 1) for ib in (0, 1)}
        result[f'interaction_{a}_{b}'] = means[1, 1]-means[1, 0]-means[0, 1]+means[0, 0]
    return result


def feedback_summary(path, episode_outcomes):
    rows = [json.loads(line) for line in (path / 'per_iter_logs.json').read_text().splitlines()]
    first = [row for row in rows if row['step'] == 1 and 'feedback_mse_after_update' in row]
    groups = {}
    for label, success in [('eventual_success', True), ('eventual_failure', False)]:
        group = [row for row in first if episode_outcomes[row['sample_idx']] == success]
        info = {'episodes': len(group)}
        if group:
            info['median_initial_feedback_mse'] = statistics.median(
                row['fresh_feedback_mse_before_update'] for row in group)
            info['median_same_feedback_mse_drop'] = statistics.median(
                row['fresh_feedback_mse_before_update'] - row['feedback_mse_after_update'] for row in group)
            info['median_executed_action_rms'] = statistics.median(row['executed_action_rms'] for row in group)
        groups[label] = info
    return groups


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    args = p.parse_args()
    root = args.root
    report_lock = (root / '.report.lock').open('a')
    fcntl.flock(report_lock, fcntl.LOCK_EX)
    manifest = json.loads((root / 'manifest.json').read_text())
    protocol_path = root / 'execution_protocol.json'
    protocol = json.loads(protocol_path.read_text()) if protocol_path.is_file() else None
    rows, paired, rates = [], [], {}
    feedback, paired_colors, probes = {}, {}, {}
    for item in manifest:
        run = Path(item['output'])
        selected = run / 'selection.json'
        epoch = json.loads(selected.read_text())['selected_epoch'] if selected.is_file() else None
        expected = evaluation_identity(item) if epoch is not None else None
        probe_path = run / 'probes.json'
        if expected is not None and probe_path.is_file():
            probe = json.loads(probe_path.read_text())
            if probe.get('checkpoint_sha256') == expected['checkpoint_sha256']:
                probes[item['id']] = probe
        episodes = item['evaluation_episodes_per_color']
        for color in ('default', 'redBlock'):
            eval_path = run / 'eval' / color
            result = (outcomes(eval_path, expected=expected, episodes=episodes)
                      if expected is not None else None)
            n = sum(result.values()) if result is not None else None
            if result is not None:
                paired_colors[(item['id'], color)] = result
                feedback.setdefault(item['id'], {})[color] = feedback_summary(eval_path, result)
                rates[(item['id'], color)] = n / episodes
                low, high = wilson(episodes, n)
                for episode, success in sorted(result.items()):
                    paired.append({'id': item['id'], 'environment': color,
                                   'episode': episode, 'success': int(success)})
            else:
                low = high = None
            rows.append({'id': item['id'], 'appearance': item['appearance'],
                         'forward': item['forward'], 'inverse': item['inverse'],
                         'sigreg': item['sigreg'], 'environment': color,
                         'selected_epoch': epoch,
                         'successes': n, 'episodes': episodes if n is not None else None,
                         'rate': n / episodes if n is not None else None,
                         'ci95_low': low, 'ci95_high': high})
    with (root / 'results.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    with (root / 'paired_outcomes.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=('id', 'environment', 'episode', 'success'))
        writer.writeheader(); writer.writerows(paired)
    contrasts = [c for appearance in ('default_only', 'cross_window')
                 for color in ('default', 'redBlock') for sig in (0, 1)
                 if (c := contrast(rates, appearance, color, sig)) is not None]
    marginals = [c for appearance in ('default_only', 'cross_window')
                 for color in ('default', 'redBlock')
                 if (c := marginal_contrasts(rates, appearance, color)) is not None]
    color_discordance = {}
    for item in manifest:
        name = item['id']
        default = paired_colors.get((name, 'default'))
        red = paired_colors.get((name, 'redBlock'))
        if default is not None and red is not None:
            color_discordance[name] = {
                'default_only_success': sum(default[i] and not red[i] for i in default),
                'red_only_success': sum(red[i] and not default[i] for i in default),
                'both_success': sum(default[i] and red[i] for i in default),
                'both_failure': sum(not default[i] and not red[i] for i in default),
            }
    report = {'execution_protocol': protocol,
              'rows': rows, 'contrasts': contrasts, 'marginal_contrasts': marginals,
              'paired_color_discordance': color_discordance, 'deployment_feedback': feedback,
              'probes': probes,
              'completed_evaluations': sum(r['successes'] is not None for r in rows),
              'required_evaluations': len(rows),
              'warning': 'Single-seed descriptive contrasts only; 50 paired trials per environment do not establish interactions.'}
    (root / 'results.json').write_text(json.dumps(report, indent=2) + '\n')
    lines = ['# AdaJEPA 16-condition factorial study', '',
             f"Completed adaptive MPC cells: {report['completed_evaluations']}/{report['required_evaluations']}.", '',
             '| ID | Appearance | Forward | Inverse | SIGReg | Default | Red |',
             '|---|---|---|---|---|---:|---:|']
    if protocol:
        lines[2:2] = [
            f"Current training budget is {protocol['training_epochs']} epochs per condition. "
            f"Deployment uses epoch {protocol['deployment_epoch']} subject to the representation eligibility gates.",
            '',
        ]
    for item in manifest:
        dd = next(r for r in rows if r['id'] == item['id'] and r['environment'] == 'default')
        rr = next(r for r in rows if r['id'] == item['id'] and r['environment'] == 'redBlock')
        def fmt(row):
            return 'pending' if row['successes'] is None else f"{row['successes']}/{row['episodes']} ({row['rate']:.0%}; Wilson 95% {row['ci95_low']:.0%}–{row['ci95_high']:.0%})"
        lines.append(f"| {item['id']} | {item['appearance']} | {item['forward']} | {item['inverse']} | {item['sigreg']} | {fmt(dd)} | {fmt(rr)} |")
    lines.extend(['', '## Descriptive factorial contrasts', '',
                  'Effects are differences in success proportions. They are shown only when all four matched cells exist.', ''])
    for c in contrasts:
        lines.append(f"- {c['appearance']}, {c['environment']}, SIGReg={c['sigreg']}: "
                     f"residual {c['effect_residual_at_inverse_off']:+.3f}; "
                     f"inverse {c['effect_inverse_at_direct']:+.3f}; "
                     f"R×I {c['interaction_residual_inverse']:+.3f}.")
    if not contrasts:
        lines.append('Pending: no four-cell contrast is complete.')
    lines.extend(['', '## Balanced marginal contrasts', '',
                  'Each main effect averages the four cells with the factor on minus the four with it off. Pair interactions average over the third factor.', ''])
    for c in marginals:
        lines.append(f"- {c['appearance']}, {c['environment']}: " +
                     ', '.join(f'{key}={value:+.3f}' for key, value in c.items() if key.startswith(('marginal_', 'interaction_'))))
    if not marginals:
        lines.append('Pending: no complete eight-cell appearance-by-environment slice.')
    lines.extend(['', '## Physical-state probes and paired appearance alignment', '',
                  'Probe fitting uses training trajectories and training colors only. Red is used only after checkpoint selection.', '',
                  '| ID | Default position RMSE (px) | Red position RMSE (px) | Default/red cosine | Default/red MSE |',
                  '|---|---:|---:|---:|---:|'])
    for item in manifest:
        probe = probes.get(item['id'])
        if probe is None:
            lines.append(f"| {item['id']} | pending | pending | pending | pending |")
        else:
            lines.append(f"| {item['id']} | {probe['default']['position_rmse_px']:.2f} | "
                         f"{probe['redBlock']['position_rmse_px']:.2f} | "
                         f"{probe['paired_default_red_cosine']:.3f} | "
                         f"{probe['paired_default_red_mse']:.4f} |")
    lines.extend(['', '## Limits', '',
                  '- The released checkpoint is the shared initialization. Earlier 3-epoch checkpoints and historical success rates are reference values only.',
                  '- A small inverse loss or high same-state cosine does not alone establish physical-state preservation.',
                  '- No multi-seed uncertainty estimate is available until replication completes.', ''])
    lines.extend(['## Why these probes were run', '',
                  '- Paired default/red cosine and MSE test visual alignment on the same states. Feature variance, effective rank, and train-only position/orientation probes test whether the representation also retains information about the block.',
                  '- True-action versus shuffled-action MSE tests sensitivity to the action channels on held-out transitions. Shuffling can produce implausible state/action combinations, so an error increase is evidence of action usage and does not establish correct counterfactual dynamics.',
                  '- Identity MSE and delta RMS/cosine test persistence shortcuts. Prediction/identity below 1 means the predictor beats copying the source on that subset. Block-moving subsets use ≥2 pixels translation or ≥0.02 radians rotation over the five-control window. They measure motion rather than collision events.',
                  '- Open-loop errors at horizons 1–3 use only the first observed frame and logged actions. They check whether predictions deteriorate as the planner must reuse its own latents. These short rollouts do not reproduce the full CEM horizon.',
                  '- The first observed feedback segment is equally early for every episode. Its pre-update MSE and action RMS contextualize eventual success/failure. The same-segment MSE drop after updating measures fit on observed data, and gives no estimate of generalization to a future segment.',
                  '- Success/failure group comparisons are descriptive. Planner actions, trajectory difficulty, and adaptation can all affect the measured errors.', ''])
    for name, cells in feedback.items():
        lines.append(f'### {name} deployment diagnostics')
        lines.append('')
        if name in color_discordance:
            pairs = color_discordance[name]
            lines.append(f"Matched {sum(pairs.values())} tasks give {pairs['default_only_success']} default-only successes, "
                         f"{pairs['red_only_success']} red-only successes, {pairs['both_success']} successes in both "
                         f"and {pairs['both_failure']} failures in both.")
            lines.append('')
        probe = probes.get(name)
        if probe:
            default_probe, red_probe = probe['default'], probe['redBlock']
            pos_change = red_probe['position_rmse_px'] - default_probe['position_rmse_px']
            angle_change = red_probe['angle_mae_rad'] - default_probe['angle_mae_rad']
            lines.append(f"- Red minus default was {pos_change:+.2f} px for position RMSE "
                         f"and {angle_change:+.3f} rad for orientation MAE. "
                         f"Default/red effective ranks were {default_probe['effective_rank']:.1f}/"
                         f"{red_probe['effective_rank']:.1f}. These quantify physical-state "
                         "readout alongside the embedding alignment above.")
        for color, groups in cells.items():
            for group, record in groups.items():
                n = record['episodes']
                if n:
                    lines.append(f"- {color} {group} (n={n}) had median initial feedback MSE "
                                 f"{record['median_initial_feedback_mse']:.4g}, same-segment MSE reduction "
                                 f"{record['median_same_feedback_mse_drop']:.4g}, and action RMS "
                                 f"{record['median_executed_action_rms']:.4g}.")
        for color, strata in probes.get(name, {}).get('dynamics', {}).items():
            for label, item in strata.items():
                if item['n']:
                    ratio = item['prediction_over_identity']
                    shuffle_delta = item['shuffled_action_mse'] - item['prediction_mse']
                    verdict = 'beats' if ratio < 1 else 'does not beat'
                    lines.append(f"- {color} {label} (n={item['n']}) {verdict} persistence "
                                 f"(error ratio {ratio:.3f}). Shuffling actions changes MSE by "
                                 f"{shuffle_delta:+.4g}. Predicted/observed delta RMS is "
                                 f"{item['predicted_delta_rms']:.3g}/{item['observed_delta_rms']:.3g}, "
                                 f"with cosine {item['delta_cosine']:.3f}.")
                if 'open_loop_mse_h1_h2_h3' in item:
                    sequence = ', '.join(f'{value:.4g}' for value in item['open_loop_mse_h1_h2_h3'])
                    lines.append(f'- {color} open-loop visual MSE at horizons 1–3 was {sequence}.')
        lines.append('')
    (root / 'report.md').write_text('\n'.join(lines))
    print(root / 'report.md')


if __name__ == '__main__':
    main()

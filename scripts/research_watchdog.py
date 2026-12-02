"""Hourly local health checks, with Codex repair only for detected incidents."""

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import tarfile
import time

from scripts.factorial16 import evaluation_identity
from scripts.report_factorial16 import outcomes


REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / 'two_track_outputs/seed0_a5500/factorial16'
FATAL = re.compile(r'Traceback \(most recent call last\):|CUDA out of memory|No space left on device|command not found|Error executing job with overrides|GD deployment failed|Some corruption evaluations failed')
PROGRESS = re.compile(r'Epoch \d+ (?:Train|Valid):|epoch=\d+ step=|MPC iter \d+ Eval|Resuming after epoch')


def tail(path):
    with path.open('rb') as stream:
        stream.seek(max(0, path.stat().st_size - 65536))
        return stream.read().decode(errors='replace')


def log_failure(text):
    # An appended new attempt supersedes earlier failed attempts.
    text = text[text.rfind('COMMAND '):] if 'COMMAND ' in text else text
    errors = list(FATAL.finditer(text))
    if not errors:
        return False
    return not any(match.start() > errors[-1].start() for match in PROGRESS.finditer(text))


def complete_evaluation(path, expected):
    try:
        return outcomes(path, expected=expected, episodes=expected['episodes']) is not None
    except (OSError, ValueError, KeyError, TypeError):
        return False


def safe_inspect(repo=REPO):
    try:
        return inspect(repo)
    except Exception as error:
        return {'checked_at': dt.datetime.now(dt.timezone.utc).isoformat(),
                'issues': [f'Health inspection failed: {type(error).__name__}: {error}']}


def inspect(repo=REPO):
    root = repo / 'two_track_outputs/seed0_a5500/factorial16'
    manifest = json.loads((root/'manifest.json').read_text())
    issues = []
    process = subprocess.run(['tmux', 'list-sessions', '-F', '#{session_name}'],
                             text=True, capture_output=True)
    sessions = process.stdout.splitlines()
    training_done = all((Path(row['output'])/'checkpoints/model_5.pth').is_file()
                        for row in manifest)
    gd_default_done, gd_red_done, selections_ready = True, True, True
    cem_done, probes_done = True, True
    valid_evaluations = set()
    for row in manifest:
        run = Path(row['output'])
        selection = run/'selection.json'
        if not selection.is_file():
            selections_ready = False
            continue
        value = json.loads(selection.read_text())
        if value['selected_epoch'] is None:
            continue
        expected = evaluation_identity(row)
        gd_expected = dict(expected, planner='gd', max_replans=20,
                           action_optimization_steps=100, horizon=25, action_lr=0.1,
                           paired_episode_rng=True)
        for folder, color, identity in [
            ('eval','default',expected), ('eval','redBlock',expected),
            ('eval_gd','default',gd_expected), ('eval_gd','redBlock',gd_expected),
        ]:
            path = run/folder/color
            valid = complete_evaluation(path, identity)
            if valid:
                valid_evaluations.add(path)
            if folder == 'eval':
                cem_done &= valid
            elif color == 'default':
                gd_default_done &= valid
            else:
                gd_red_done &= valid
        probe = run/'probes.json'
        probes_done &= (probe.is_file() and
                        json.loads(probe.read_text()).get('checkpoint_sha256') == expected['checkpoint_sha256'])
    pipeline_done = training_done and selections_ready and cem_done and probes_done
    for session in ('adajepa_factorial16_queue', 'adajepa_factorial16_second'):
        if not pipeline_done and session not in sessions:
            issues.append(f'Training/evaluation worker session missing: {session}')
    for session, finished in [
        ('adajepa_factorial16_gd', selections_ready and gd_default_done and gd_red_done),
        ('adajepa_factorial16_gd_red', selections_ready and gd_red_done),
    ]:
        if not finished and session not in sessions:
            issues.append(f'GD worker session missing: {session}')
    ood_done = False
    c7 = next((row for row in manifest if row['id'] == 'C7'), None)
    if c7 and (Path(c7['output'])/'selection.json').is_file():
        expected = evaluation_identity(c7)
        checks = []
        for name, level in (('blur',2.0),('snp1',.01),('snp5',.05)):
            path = Path(c7['output'])/'eval_ood'/name
            identity = dict(expected, corruption=name, level=level, corruption_seed=20261126,
                            planner='cem', max_replans=20, base_color='default')
            complete = complete_evaluation(path, identity)
            checks.append(complete)
            if complete:
                valid_evaluations.add(path)
        ood_done = all(checks)
    if not ood_done and 'adajepa_c7_ood' not in sessions:
        issues.append('C7 corruption worker session missing')
    paths = list(root.glob('*/train.log'))
    paths += list(root.glob('*/eval*/*/eval.log'))
    paths += [root/name for name in ('worker_gpu0.log', 'worker_gpu2.log',
                                     'gd_worker.log', 'gd_red_worker.log',
                                     'c7_ood_worker.log')]
    for path in paths:
        if not path.is_file():
            continue
        if path.name == 'train.log' and (path.parent/'checkpoints/model_5.pth').is_file():
            continue
        if path.name == 'eval.log' and path.parent in valid_evaluations:
            continue
        content = tail(path)
        if log_failure(content):
            issues.append(f'Fatal error in {path.relative_to(repo)}\n{content[-5000:]}')
        elif (path.name in ('train.log', 'eval.log') and PROGRESS.search(content)
              and time.time() - path.stat().st_mtime > 5400):
            issues.append(f'Active log has not advanced for 90 minutes: {path.relative_to(repo)}')
    if shutil.disk_usage(repo).free < 8 * 1024**3:
        issues.append('Output filesystem has less than 8 GiB free')
    return {'checked_at': dt.datetime.now(dt.timezone.utc).isoformat(),
            'sessions': sessions, 'issues': issues, 'training_done': training_done,
            'gd_done': selections_ready and gd_default_done and gd_red_done,
            'ood_done': ood_done}


def save(path, value):
    pending = path.with_suffix('.tmp')
    pending.write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')
    pending.replace(path)


def repair_prompt(health):
    return """The user authorized hourly unattended diagnosis, code fixes, tests and
restarting failed AdaJEPA experiments on this server. Investigate these detected
incidents, verify each against current logs and processes, then fix actual errors
and resume affected work. A missing session may be a completed task or an
intentional wait. Verify before restarting. Do not launch subagents.

Repository /home/jinwoo/adajepa-two-track has legitimate uncommitted research
changes. Preserve them and other users' work. Read reports/factorial16/README.md,
the immutable manifest and execution_protocol.json. Current budget is five
epochs for all 16 factorial cells, fixed epoch5 deployment under recorded
representation gates, predictor final Transformer block and LayerNorm adaptation,
paired tasks and seeds. Preserve algorithms, splits, hyperparameters, checkpoint
and evaluation identities. Do not tune against red or change success criteria.
Do not delete checkpoints or invent results. Do not access credentials.

GPU0 and GPU2 run factorial training. GPU1 runs GD default/red deployments and
C7 corruption evaluations. Respect per-run and GPU locks, existing processes and
other users. Do not interrupt healthy training. Before editing a running shell
script, wait for or stop only the affected failed launcher. Preserve saved
progress and confirm fresh progress after recovery. Available environment is
/home/jinwoo/.venvs/adajepa/bin/python3. Prefer CPU tests. Do not create expensive
GPU runs beyond authorized experiments. Validate relevant tests, Hydra
composition, checkpoint identity and shell syntax after a fix.

Inspect tail logs and check live process state before diagnosing a fault.
Do not treat historical errors superseded by successful retries as active.
Update the appropriate research runbook with root cause, exact edits, validation,
restarted sessions, and unresolved blockers. End with a concise factual status.
If repair needs approval or changes experimental assumptions, record blocked and
stop that repair. Do not alter this watchdog, its prompt or cron schedule.

Detected health state follows:
""" + json.dumps(health, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    directory = ROOT/'watchdog'
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/'.run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        health = safe_inspect()
        health['repair_status'] = 'not_needed' if not health['issues'] else 'detected'
        save(directory/'status.json', health)
        with (directory/'checks.jsonl').open('a') as stream:
            stream.write(json.dumps(health, ensure_ascii=False)+'\n')
        print(json.dumps(health, ensure_ascii=False), flush=True)
        if not health['issues']:
            save(directory/'attempts.json', {'fingerprint': None, 'count': 0})
        if args.check_only or not health['issues']:
            return
        fingerprint = hashlib.sha256(json.dumps(sorted(
            issue.splitlines()[0] for issue in health['issues'])).encode()).hexdigest()
        history_path = directory/'attempts.json'
        history = json.loads(history_path.read_text()) if history_path.exists() else {}
        count = history.get('count', 0) if history.get('fingerprint') == fingerprint else 0
        if count >= 3:
            health['repair_status'] = 'needs_attention_retry_limit'
            save(directory/'status.json', health)
            return
        save(history_path, {'fingerprint': fingerprint, 'count': count + 1})
        codex = shutil.which('codex')
        if codex is None:
            paths = sorted(Path('/home/jinwoo/.vscode-server/extensions').glob(
                'openai.chatgpt-*/bin/linux-x86_64/codex'), key=lambda path: path.stat().st_mtime)
            codex = str(paths[-1]) if paths else None
        if codex is None:
            health['repair_status'] = 'blocked_codex_unavailable'
            save(directory/'status.json', health)
            raise RuntimeError('Codex CLI is unavailable')
        stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        attempt = directory/stamp
        attempt.mkdir()
        (attempt/'prompt.txt').write_text(repair_prompt(health))
        subprocess.run(['git', 'diff', '--binary'], cwd=REPO,
                       stdout=(attempt/'source_before.patch').open('w'), check=True)
        with tarfile.open(attempt/'source_before.tar.gz', 'w:gz') as archive:
            sources = [REPO/'train.py', REPO/'plan.py']
            for folder in ('scripts', 'models', 'planning', 'datasets', 'conf', 'tests'):
                sources.extend(path for path in (REPO/folder).rglob('*')
                               if path.is_file() and path.suffix in ('.py', '.yaml', '.sh', '.bash'))
            for path in sources:
                archive.add(path, arcname=str(path.relative_to(REPO)), recursive=False)
        health['repair_status'] = 'running'
        health['attempt'] = str(attempt)
        save(directory/'status.json', health)
        # Match the user's existing unrestricted SSH/IDE host profile. The local
        # workspace sandbox could not execute the tmux-based host health check.
        command = [codex, 'exec', '--ephemeral', '-s', 'danger-full-access',
                   '-c', 'approval_policy="never"', '-C', str(REPO), '--json',
                   '-o', str(attempt/'repair_report.txt'), '-']
        with (attempt/'prompt.txt').open() as source, (attempt/'events.jsonl').open('w') as out, (attempt/'stderr.log').open('w') as err:
            process = subprocess.Popen(command, stdin=source, stdout=out, stderr=err,
                                       cwd=REPO, start_new_session=True)
            timed_out = False
            try:
                returncode = process.wait(timeout=2700)
            except subprocess.TimeoutExpired:
                timed_out = True
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    returncode = process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    returncode = process.wait()
        usage = {}
        for line in (attempt/'events.jsonl').read_text().splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            for key, count in event.get('usage', {}).items():
                if isinstance(count, (int, float)):
                    usage[key] = usage.get(key, 0) + count
        after = safe_inspect()
        after.update(repair_exit_code=returncode, repair_timed_out=timed_out, attempt=str(attempt),
                     token_usage=usage,
                     repair_status='completed' if returncode == 0 and not after['issues'] else 'needs_attention')
        save(directory/'status.json', after)


if __name__ == '__main__':
    main()

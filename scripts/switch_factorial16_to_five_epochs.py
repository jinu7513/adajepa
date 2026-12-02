"""Transition existing ten-epoch processes at a saved epoch-five boundary."""

import argparse
import json
import os
import signal
import subprocess
import time
from pathlib import Path

import torch


def descendants(root):
    output = subprocess.check_output(['ps', '-u', str(os.getuid()), '-o', 'pid=,ppid='], text=True)
    pairs = [tuple(map(int, line.split())) for line in output.splitlines()]
    found = {root}
    while True:
        extended = found | {pid for pid, parent in pairs if parent in found}
        if extended == found:
            return found
        found = extended


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--condition', required=True)
    parser.add_argument('--session', required=True)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    repo = args.repo.resolve()
    run = repo / 'two_track_outputs/seed0_a5500/factorial16' / args.condition
    checkpoint = run / 'checkpoints/model_5.pth'
    while True:
        if checkpoint.is_file():
            try:
                saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
                assert saved['epoch'] == 5 and saved.get('partial_batch') is None
                break
            except (EOFError, RuntimeError, OSError, AssertionError):
                pass
        if subprocess.call(['tmux', 'has-session', '-t', '=' + args.session],
                           stderr=subprocess.DEVNULL):
            raise RuntimeError(f'Session stopped before epoch 5: {args.session}')
        time.sleep(15)
    del saved
    pane_pid = int(subprocess.check_output(
        ['tmux', 'display-message', '-p', '-t', args.session, '#{pane_pid}'], text=True))
    processes = descendants(pane_pid)
    subprocess.run(['tmux', 'kill-session', '-t', '=' + args.session], check=True)
    for pid in processes:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    # A process can retain inherited file locks while it exits. Check that
    # the entire former pane tree has exited before launching its replacement.
    for _ in range(30):
        live = []
        for pid in processes:
            try:
                os.kill(pid, 0)
                status = Path(f'/proc/{pid}/stat').read_text().split(')')[-1].split()[0]
                if status != 'Z':
                    live.append(pid)
            except (ProcessLookupError, FileNotFoundError):
                pass
        if not live:
            break
        time.sleep(1)
    else:
        raise RuntimeError(f'Old worker processes still alive: {live}')
    subprocess.run(
        ['tmux', 'new-session', '-d', '-s', args.session, '-c', str(repo),
         f'bash scripts/run_factorial16_second_gpu.sh {args.gpu}'],
        check=True,
    )
    marker = run / 'five_epoch_switch.json'
    marker.write_text(json.dumps({'gpu': args.gpu, 'checkpoint': str(checkpoint),
                                  'epoch': 5, 'session': args.session}, indent=2) + '\n')
    print(f'GPU{args.gpu} switched to five-epoch deployment pipeline', flush=True)


if __name__ == '__main__':
    main()

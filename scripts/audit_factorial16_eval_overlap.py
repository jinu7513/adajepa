"""Check for exact evaluation trajectory reuse in PushT training/validation assets."""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch


from scripts.factorial16 import DATA, TARGETS


def audit(split, segments):
    states = torch.load(DATA / split / 'states.pth', map_location='cpu', weights_only=False).numpy()
    states = np.ascontiguousarray(states[:, :, :5], dtype=np.float32)
    first = np.ascontiguousarray([e['states'][0] for e in segments], dtype=np.float32)
    first_bytes = first.view(np.dtype((np.void, first.shape[1]*4))).ravel()
    state_bytes = states.view(np.dtype((np.void, 20))).ravel()
    shared = np.intersect1d(first_bytes, state_bytes)
    matched_segments = []
    exact_26_frame_matches = []
    for key in shared:
        value = np.frombuffer(key.tobytes(), dtype=np.float32)
        eval_indices = np.where(np.all(first == value, axis=1))[0]
        train_indices = np.argwhere(np.all(states == value, axis=-1))
        for eval_idx in eval_indices:
            segment = np.asarray(segments[int(eval_idx)]['states'], dtype=np.float32)
            matched_segments.append(int(eval_idx))
            for episode, start in train_indices:
                length = len(segment)
                if start + length <= states.shape[1] and np.array_equal(
                    states[episode, start:start+length], segment
                ):
                    exact_26_frame_matches.append({'eval_segment': int(eval_idx),
                                                    'source_episode': int(episode),
                                                    'source_start': int(start)})
    return {'split': split, 'evaluation_segments': len(segments),
            'shared_initial_state_segments': sorted(set(matched_segments)),
            'shared_initial_state_count': len(set(matched_segments)),
            'exact_26_frame_matches': exact_26_frame_matches}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    segments = pickle.loads(TARGETS.read_bytes())['segments']
    result = {'comparison': 'float32 exact five-dimensional physical state equality, all 1000 evaluation segment starts against all stored training/validation frames; full 26-frame check for common starts',
              'results': [audit(split, segments) for split in ('train', 'val')]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({r['split']: {'shared_initial_state_count': r['shared_initial_state_count'],
                                  'exact_26_frame_matches': len(r['exact_26_frame_matches'])}
                      for r in result['results']}, indent=2))
    if any(r['exact_26_frame_matches'] for r in result['results']):
        raise RuntimeError('Exact evaluation trajectory overlap detected')


if __name__ == '__main__':
    main()

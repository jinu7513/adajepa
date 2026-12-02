"""Recover evaluation summaries from complete per-goal logs, then write the report."""

import json
import time
from pathlib import Path

from scripts.summarize_cross_adaptation_ablation import ROOT, main as summarize


CASES = [(mode, condition)
         for mode in ("predictor_only", "encoder_only", "encoder_projection_only")
         for condition in ("default", "redBlock")]


def finalize(case):
    attempts = sorted(case.glob("attempt-*"))
    if not attempts:
        return False
    attempt = attempts[-1]
    per_goal = attempt / "per_iter_logs.json"
    if not per_goal.exists():
        return False
    try:
        records = [json.loads(line) for line in per_goal.read_text().splitlines() if line.strip()]
    except json.JSONDecodeError:
        return False
    last = {int(record["sample_idx"]): record for record in records}
    if sorted(last) != list(range(50)):
        return False
    successes = sum(bool(record["success"]) for record in last.values())
    payload = {"targets": 50, "successes": successes, "success_rate_pct": 2 * successes}
    (attempt / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    (case / "done.txt").write_text(str(attempt.resolve()) + "\n")
    return True


def main():
    while True:
        complete = [finalize(ROOT / "adaptation_ablation" / mode / condition)
                    for mode, condition in CASES]
        if all(complete):
            summarize()
            return
        time.sleep(30)


if __name__ == "__main__":
    main()

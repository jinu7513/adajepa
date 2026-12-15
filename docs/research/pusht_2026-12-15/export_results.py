"""Export verified deployment cells from the original runtime layout."""
import csv
import json
import sys
from pathlib import Path
from shutil import copyfile

root = Path.home() / "adajepa-visual-robustness"
here = Path(__file__).resolve().parent
live = root / "joint_deployment_20261214"
out = here / live.name
sys.path.insert(0, str(live))
from deploy import base, ood


def export(src, dst):
    with src.open() as f:
        rows = list(csv.DictReader(f))
    with dst.open("w") as f:
        writer = csv.DictWriter(f, [k for k in rows[0] if k != "path"],
                                extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows


rows = export(live / "cells.csv", out / "cells.csv")
old = "deployment_D7_S7_C7_20261214.csv"
export(root / old, here / old)
targets = {}
counts = {}
with (out / "outcomes.csv").open("w") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["model", "train", "color", "eval", "task", "success"])
    for r in rows:
        key = r["model"], r["train"], r["color"], r["eval"]
        assert key not in counts and key[-1] == "100"
        path = Path(r["path"])
        runner = base if key[2] in ("default", "redBlock") else ood
        outcomes = runner.terminal_outcomes(path)
        digest = runner.physical_targets(path / "plan_targets.pkl")
        assert targets.setdefault(key[2], digest) == digest
        assert len(outcomes) == int(r["tasks"]) == 50
        counts[key] = sum(outcomes.values())
        assert counts[key] == int(r["success"])
        writer.writerows([*key, i, int(v)] for i, v in outcomes.items())

summary = export(live / "summary.csv", out / "summary.csv")
assert len(summary) == 20
for r in summary:
    for i in "012":
        n = counts.get((r["model"], i, r["color"], "100"))
        pct = r[f"seed{i}_pct"]
        assert (not pct if n is None else float(pct) == n * 2)
copyfile(live / "progress.json", out / "progress.json")
progress = json.loads((out / "progress.json").read_text())
assert progress["complete"] == len(rows) - 20
print(progress)

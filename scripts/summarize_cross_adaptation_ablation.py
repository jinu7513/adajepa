"""Summarize completed paired cross-window online adaptation evaluations."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "two_track_outputs/seed0_a5500/cross_color_jepa"


def load(mode, condition):
    case = ROOT / "adaptation_ablation" / mode / condition
    attempt = Path((case / "done.txt").read_text().strip())
    result = json.loads((attempt / "summary.json").read_text())
    return result["successes"]


def main():
    values = {(mode, condition): load(mode, condition)
              for mode in ("predictor_only", "encoder_only", "encoder_projection_only")
              for condition in ("default", "redBlock")}
    frozen = {"default": 30, "redBlock": 13}
    both = {"default": 38, "redBlock": 21}  # existing matched evaluation; no new run
    lines = ["# Cross-window online adaptation ablation", "",
             "Same epoch-3 checkpoint, 50 paired goals per condition, seed 100, GD planner max_iter=30, one online update step. Only completed goals are included.", "",
             "| Updated parameters | Default | Red T-block |", "|---|---:|---:|"]
    for label, row in (("None (frozen)", frozen),
                       ("Predictor last layer only", {c: values[("predictor_only", c)] for c in frozen}),
                       ("Encoder all layers only", {c: values[("encoder_only", c)] for c in frozen}),
                       ("Encoder projection only", {c: values[("encoder_projection_only", c)] for c in frozen}),
                       ("Predictor last layer + encoder projection (previous run)", both)):
        lines.append(f"| {label} | {row['default']}/50 ({2*row['default']}%) | {row['redBlock']}/50 ({2*row['redBlock']}%) |")
    lines += ["", "The final row is the pre-existing evaluation and was not rerun for this ablation.",
              "Encoder-all mode freezes all predictor weights and adapts all 52 encoder parameter tensors; encoder-projection mode freezes all predictor weights and adapts 6 projection tensors; predictor-only mode freezes all encoder weights and adapts 13 predictor parameter tensors.", ""]
    output = ROOT / "adaptation_ablation" / "summary.md"
    output.write_text("\n".join(lines))
    print(output)


if __name__ == "__main__":
    main()

# D0 and C0 baseline robustness evaluation — 2026-11-29

The user explicitly requested evaluation of D0 as a necessary baseline even though
it failed the original representation eligibility gate. This is a separate fixed
epoch5 baseline study, not a change to the main factorial selection rule. Preserve
the original `selection.json` and checkpoint hashes. D0 remains marked ineligible
in the original report and is labelled gate-failed in this additional comparison.

Evaluate D0 and C0 under clean T, SNP1, SNP5 and real L; CEM, adaptive ON only,
50 tasks per cell, seed100, horizon25, maximum20 replans, predictor last block and
normalization updated at lr0.0005 for one step with the production recent5 replay.
Encoder remains frozen. No retraining, checkpoint search or test-condition tuning.
Reuse C0 clean and C7 reference results only when completion identities validate.
New work comprises four D0 cells and three C0 cells,350 episodes total.

SNP1/SNP5 exactly match C7 corruption settings (.01/.05,seed20261126). They corrupt
initial, goal and feedback images; per-salt/per-pepper density is not an exact
total changed-pixel fraction. L uses the exact same L target pool and shape replay
as the completed C7 L experiment, whose task audit and target hashes are verified.
All models are paired within each condition. T versus L goals/difficulty differ;
clean-to-L differences are not a pure appearance-shift effect. Report the same
45 moving-object L tasks separately, without choosing subsets based on outcomes.

Execution: `python -m scripts.eval_baseline_shape_noise --gpu 1`. Order is D0 clean,
SNP1,SNP5,L, then the missing C0 cells. One bounded worker checks GPU memory
headroom between jobs, coexisting with existing workers without stopping them.
It validates checkpoint hashes, keeps original selection hashes immutable, skips
matching completed outputs and stops with a failure status if a subprocess fails.

Outputs: `two_track_outputs/seed0_a5500/factorial16/baseline_shape_noise/` contains
immutable protocol, status/log, per-cell evaluations and markers, a D0/C0/C7
comparison report, Wilson intervals, clean-to-noise differences and paired outcomes
against C7. Reduced smoke runs are isolated and never count toward full results.
Single training seed; success differences do not establish adaptive gain without
OFF controls or a uniquely identified contribution from any individual loss.

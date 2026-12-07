# PointMaze Medium: completed deployment results, December7

**Baseline qualification:** [D0 reproduction audit](BASELINE_AUDIT.md). Our D0 is a from-scratch factorial control with straightening disabled, not a verified reproduction of the paper's pretrained Medium model. The16% versus83.3% discrepancy remains unresolved; technical success does not establish protocol equivalence.

All30 cells /1,500 task outcomes are complete and independently rechecked. These are original joint models, training seed0, fixed epoch20, evaluation seed100,50 tasks/cell. They are **not fresh-predictor deployment**. [Machine-readable audit](audit.json).

Native CEM adaptation is ON: one update, predictor and encoder last-layer adaptation, recent5 replay. The native goal objective is visual-only (alpha0); proprioception remains an input to the world model. These results do not isolate frozen representation robustness or adaptation-OFF performance.

|Model|Default|Red|SNP1|SNP5|Held-out maze|
|---|---:|---:|---:|---:|---:|
|D0|16% (8/50)|2% (1/50)|14% (7/50)|14% (7/50)|14% (7/50)|
|D7|48% (24/50)|6% (3/50)|40% (20/50)|30% (15/50)|16% (8/50)|
|S7|60% (30/50)|0% (0/50)|60% (30/50)|56% (28/50)|24% (12/50)|
|C7|34% (17/50)|4% (2/50)|32% (16/50)|32% (16/50)|12% (6/50)|
|S0|12% (6/50)|8% (4/50)|10% (5/50)|12% (6/50)|10% (5/50)|
|C0|16% (8/50)|2% (1/50)|18% (9/50)|18% (9/50)|12% (6/50)|

## Main observations

S7 has the highest observed success in this sweep on Default (60%), SNP1 (60%), SNP5 (56%) and the held-out layout (24%). In contrast, S7 Red is0/50. D0/D7/C7 Red are2%/6%/4%; all six models have low Red success (0–8%). PushT Red robustness therefore does not transfer to this tested PointMaze Medium deployment configuration. This is an environment/protocol-specific result, not evidence that S7 always fails under appearance shifts.

The S7 Default-to-Red difference is60 percentage points on matched initial/goal tasks. This establishes a large deployment deterioration in the observed cohort; it does not identify encoder information loss, predictor incompatibility, online adaptation, goal-cost geometry or CEM search as its cause. No new mechanism is claimed from the success table alone. Small differences such as0/50 versus2/50 are not a reliable model ranking from a single seed.

SNP conditions use the original Medium physical targets, with corruption applied to initial, goal and feedback images while retaining proprioception. `medium_eval` is a predefined held-out layout with its own valid start/goal cohort. Its success rate is descriptive; it is **not a matched physical-task estimate of a pure visual shift**. Connectivity was checked, but reachability within the finite planning budget was not established.

## Verification

For every cell, the audit checked the completion marker, actual fixed-checkpoint digest, contiguous per-task replanning logs, all50 terminal outcomes, agreement with final evaluation summary, target verification marker, and agreement with the success array in saved physical trajectories. All trajectory states are finite. The previous failed Hydra pilot remains preserved separately and is excluded.

## Other new completion and current queue

Since the preceding December6 update, PushT S7 seed1, C7 seed1 and D0 seed2 completed all5 epochs. S7/C7 retain original gate selection5; D0 seed2 retains a null original gate. Fixed epoch5 checkpoints are preserved. Training completion is not new deployment evidence.

Five of eight newly authorized joint fits are now complete. D7/S7/C7 seed2 are running on the three GPUs. Matched fresh S7/C7 training/deployment, the visual-oracle pilot and the five-step open-loop evaluation have not started; they have no scientific results yet. No jobs were restarted or reprioritized by this audit.

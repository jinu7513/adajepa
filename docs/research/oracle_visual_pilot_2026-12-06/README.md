> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

# S7 visual-oracle planning pilot — December 6

**Implemented, CPU-validated and queued; not a completed deployment experiment.** The user explicitly requested implementation and registration after reviewing feasibility and interpretation limits.

The pilot tests whether simulator-derived visual predictions change closed-loop physical success when native predicted proprioception and the existing objective remain in use. It uses the original joint S7 seed0 epoch5 checkpoint, not fresh predictors. Default and Red each compare baseline A with visual-only oracle D on eight paired tasks:four cells,32 episodes. B/C are implemented for the prerequisite candidate-bank diagnostic only.

This is deliberately a smaller search:32 candidates,2 CEM iterations,top5. Both arms retain the native25-simulator-control horizon,5-control execution per replan and maximum20 replans, with adaptation OFF. Frameskip5 means horizon5 model steps and execution1 model step. Its success rate must not be compared directly to existing200-candidate/10-iteration deployment as if only the oracle changed.

## Completed engineering validation

- Independent full-prefix simulator replay matched states and pixels exactly in16 task/color cases. All had block movement; an additional separated stationary-block control also passed. Candidate queries left the reference environment unchanged.
- Four real Hydra wrapper entrypoints resolve exactly to the saved configurations, with CUDA disabled.
- Five targeted tests passed: factorial error algebra/reference dependence, RNG isolation, replay prefix/frameskip indexing, terminal/physical-outcome validation, and queue admission rejection.
- The actual S7 checkpoint passed a native-horizon32-candidate CPU diagnostic in Default.
- In Red, the actual checkpoint completed an oracle CEM search, executed its chosen action prefix, and passed the next-replan32-candidate diagnostic. Every queried branch matched the native current visual/proprio feedback. Frozen model weight hashes were identical. This technical check took approximately38 seconds on CPU; it is not a full episode or a success-rate estimate.
- Full private pinned-input validation passed at registration; public/private runner bytes match. The registry contains exactly one new job. Existing three GPUs still ran PushT training at the snapshot.

An initial test harness mistakenly used horizon2 in simulator-control units, which the native workspace divided by frameskip5 to zero model steps. It failed before oracle evaluation; the failed technical output was retained. Corrected tests used the actual configured25 controls. The registered scientific protocol never used horizon2.

## Registered execution

Job: `s7_visual_oracle_pilot_20261206`. One serial exclusive-GPU pipeline, priority11000, below existing eligible work including the matched fresh-predictor job. No existing worker, job, priority, checkpoint or experiment result was changed. A free GPU may admit it while an earlier job continues on a different GPU; there is no forced synchronization or preemption.

Two GPU candidate diagnostics (Default/Red) gate the four closed-loop cells. The job stops on mismatched targets/renders, replay disagreement, weight changes, invalid terminal records, or inconsistent final physical replay. It has an8-hour exclusive GPU-wall ceiling and8GiB storage ceiling; partial output is retained and not automatically retried. This ceiling is not a completion guarantee or a measured runtime estimate.

Current completion evidence: **no four-cell deployment result, no B/C deployment, no D7/C7 sweep**. The CPU technical checks establish feasibility on tested cases; later-state GPU feedback parity is checked again during every oracle query. This is a partial visual oracle, not perfect dynamics or a guaranteed success upper bound.

## Artifacts

- [Scientific protocol and interpretation limits](PROTOCOL.md)
- [Pinned protocol](protocol.json), [registration](registration.json), [queue snapshot](queue_snapshot.json)
- [CPU replay gate](cpu_replay_gate.json), [entrypoint and smoke gate](entrypoint_gate.json)
- [Runner](../../../scripts/oracle_visual_pilot.py)
- [Targeted tests](../../../tests/test_oracle_visual_pilot.py), [explicit CPU integration checks](../../../tests/check_oracle_pilot_runtime.py)

Private outputs are under `factorial16/oracle_visual_pilot_20261206`. Full action sequences, model paths and simulator images remain private. Subsequent reports must separate diagnostics, partial/budget-stopped episodes and complete closed-loop outcomes.

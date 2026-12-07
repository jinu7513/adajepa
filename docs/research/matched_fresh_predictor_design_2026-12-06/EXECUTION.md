> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

# Approved execution: matched frozen encoders, fresh predictors and data efficiency

December6: the user approved the data-efficiency-inclusive option. This supersedes the preparation-stage approval boundary **only for this bounded study**. [Protocol](PROTOCOL.md), [registration snapshot](registration.json), [runner](../../../scripts/matched_fresh_predictor.py), [tests](../../../tests/test_matched_fresh_predictor.py).

## Exact scope and current state

36 predictor fits: frozen S7/C7 seed0 epoch5 × Direct/Residual × predictor initialization seeds0/1/2 × nested1024/4096/8192 physical windows. Each fit has10000 updates. Checkpoints at0,100,300,1000,3000,10000 support default/red prediction and fixed-history H1/H3 action-response evaluation. Training uses only default/blue/green, with identical source/target color per physical window. The full8192-window core is unchanged by adding the smaller subsets.

Only the12 full-data models proceed to default/red OFF deployment:24 cells,50 tasks each,1200 tasks total. The smaller-data models receive prediction/action-response evaluation, not closed-loop deployment. No fresh C6 training, encoder updates, adaptation-ON sweep or visual-only-input training is included.

**Registered, waiting; no new GPU result yet.** Current three GPUs still run D7/S7/C7 joint seed1. One serial study job was appended to the existing dynamic registry with family `fresh`, priority10000. Existing preferred families and lower-numbered priorities retain precedence; no worker restart, preemption or duplicate GPU process was introduced. The current worker releases resources only between its existing jobs. Queue delays are outside the compute ceiling.

## Execution and budget enforcement

The exclusive queue validates its parent process/GPU assignment. A supervisor then runs only this study's child process group and monitors elapsed exclusive GPU reservation time and generated storage every2seconds. The ceiling is16 GPU-hours and40GiB; enforcement uses a20-second time margin and1GiB storage margin. All preparation/inference/validation during the reservation counts toward the elapsed budget. Existing symlinked C7 caches are not charged as newly created storage.

The initial cache phase verifies checkpoint/module identities, reuses unchanged C7 feature files, materializes S7 features and common-interface candidate histories, and checks native versus cached autoregression. Training updates only the predictor; the frozen modules are absent from the optimizer. The first100 updates check finite loss/gradients and peak allocated memory, while recording elapsed time. All fits use a separate fixed minibatch/color RNG; paired initial weights and complete schedule digests are checked before deployment. Evaluation preserves dropout RNG state.

The study runs36 fits serially, then24 deployments. The first deployment must pass target identity, terminal50-task validation and unchanged-model hashes before the next can run. This is a technical gate, independent of success rate. Any exception stops this study; partial checkpoints, diagnostics and logs remain preserved. No automatic failed-run restart is permitted. A budget stop is an incomplete study, not a completed negative result. A new authorization is needed only to expand the approved ceiling or scope.

## Measurement interpretation

Validation reports visual MSE, copy and variance denominators, normalized errors, proprio error and physical readout error. Candidate analysis uses identical simulator banks and common frozen action/proprio embeddings, with fresh float32 autoregressive prediction. The final-slot validation path uses CUDA bf16; report this precision distinction.

Candidate metrics include centered response NSE/cosine, amplitude ratio, per-action magnitude error, common centroid error, analytical expected shuffle NSE and zero-response reference. Agent/block endpoint and response errors are decoded separately; decoded actual endpoints are retained to expose readout transfer error. Angle errors and candidate contact arrays remain available. H3 candidate0 is retained in response statistics but excluded from primary ranking. The endpoint-native diagnostic cost uses separate visual/proprio means; it is not a full25-control CEM evaluation.

Physical readouts are fixed ridge probes fitted on the full8192-window TRAIN/default reference, shared across predictor data budgets. Thus the small-data claim concerns **fresh predictor learning**, not an end-to-end system with only1024 physical labels available. No red readout fit, red checkpoint choice or red hyperparameter selection occurs.

All24 deployment overrides were resolved on CPU. Six tests passed, including real native Direct/Residual H1/H3 rollout equivalence, response/anchor controls, visual/proprio cost scaling and a real subprocess budget-stop check. Previous CPU synthetic CEM tests remain compatibility evidence. Full GPU memory/runtime and simulator deployment are still gated future work, not established results.

## Operational artifacts

Private root: `/home/jinwoo/adajepa-two-track/two_track_outputs/seed0_a5500/factorial16/matched_fresh_predictor_20261206`.

Registry: `/home/jinwoo/adajepa-visual-robustness/long_training_20261202/matched_fresh_predictor_jobs.json`.

Watch `progress.json`, `budget_ledger.json`, each fit's `status.json` / `complete.json`, deployment terminal logs and the final study `complete.json`. Absence of the final marker does not erase individually completed fits. The private runner and input hashes are frozen; public edits do not hot-reload it. An earlier unregistered supervisor draft is preserved under `preparation_versions`, with no GPU work or scientific results attached.

The public runner removes trailing whitespace from the pinned private copy; executable statements are identical. Registration records the private execution hash.

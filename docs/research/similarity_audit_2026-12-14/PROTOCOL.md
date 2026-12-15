# Controlled coordinate changes in PushT

## Population and provenance

- Joint models are original epoch 5, training seed 0 for D7, S7, C7, C5 and D4, D5, D6, C4, C6. Additional D7/S7/C7 joint seeds 1 and 2 are replications. D trains on Default. S and C sample Default/Blue/Green, with the same versus different source and target colors respectively. Red is held out of predictor training. Each model retains its own encoder, predictor, proprio and action modules. Joint temporal evaluation uses 270 H1 origins from 15 episodes of the audited exact-pose replay. TRAIN normalization uses the 864 Default origins from 48 other episodes.
- Frozen C7 and S7 visual encoders come from joint seed 0. Use 12 matched fresh predictors from matched_fresh_predictor_20261206 at 10,000 updates with 8,192 training windows. Each Direct/Residual pair shares the initialization hash, sampling schedule and frozen features. There are three predictor initializations per architecture per encoder. The frozen evaluation uses stored videos with 1,024 windows in 21 validation episodes. Train and validation episode IDs refer to separate directories. Differences in training, auxiliary encoders and sampling rule out treating joint and frozen Q as paired.
- Both studies evaluate a separate H1 action bank with 15 physical starts and 32 candidate chunks each. No new simulator branches, planner, adaptation or model training. All variants use the same physical state and controls. See the [replay protocol](../objective_appearance_dynamics_2026-12-14/PROTOCOL.md), [candidate bank](../oracle_equivariance_2026-12-14/README.md) and [matched predictor study](../appearance_offset_2026-12-14/README.md).
- Each of the three observed slots has 384 visual, ten proprio and ten action coordinates. Each chunk covers five raw actions. Only the visual coordinates change. The predictor takes only these three slots. Native predictions are absolute endpoints after any residual addition. Apply the exact inverse to the final visual output before Red scoring. Forward passes use FP32. Matrix estimation and sums use float64. [Preparation](prepared.json) and [validation](validation.json) contain hashes, held-out episode assignments, scales and reference parity checks.

## Three distinct sources of transformations

All maps operate on row vectors as T(z) = (z − a) R α + b, with inverse (u − b) Rᵀ / α + a. The same map acts on each history slot. A and B below refer to source and destination calibration centroids. Translation uses a=A, b=B, R=I, α=1. Scale and rotation alone use a=b=A to hold the source center fixed. Translation plus scale and translation plus rotation are separate controls. Similarity uses a=A, b=B and both linear factors. A fitted translation is global within a fold. The earlier per-window origin offset used a different intervention.

1. **Oracle correction** uses five folds assigned by shuffling unique validation episode IDs with seed 20261214. Fit paired Red→Default on the other four folds using only the visual origin (slot 2). All 32 actions at a start inherit its source episode's held-out map. No endpoint is used to fit. Source and destination mean-center separately. Set α to the destination/source RMS radius ratio to match spread without conflating a low correlation with scale shrinkage. This is a moment match, not the least-squares slope. A proper Procrustes rotation uses the SVD of XᵀY, with a final sign flip for positive determinant. The primary tie-break adds 1e−7 times the Frobenius norm of that matrix times identity before SVD. This favors identity in unconstrained directions. The alternative similarity_free omits this tie-break. For joint calibration, 216 points give rank at most 215. Even a stable held-out result does not identify a unique 384D rotation.
2. **Train-only transfer** uses a single pooled fit from paired TRAIN Blue and Green origins to the matching Default origins, reused unchanged on Red. No Red inputs or statistics enter this fit. The two colors appear equally often. It is a specific transfer control, with no model selection.
3. **Synthetic interventions** use the TRAIN/default center and radius only. Scale takes 0.8, 0.9, 1, 1.1, 1.2. Translation and rotation have strengths 0.1 and 0.2 TRAIN radii. For each strength, average four random directions or coordinate pairings and their opposite signs. Rotation applies the same angle in 192 mutually orthogonal planes, with chord length equal to the specified strength on the unit sphere. All interventions match displacement RMS on TRAIN/default by construction. Realized Red displacement may differ and is recorded as shift. Neither calibration quality nor Red targets define these perturbations.

## Scores

- Q is pooled endpoint squared prediction error divided by pooled actual Red displacement energy. One equals copying the current state. gap is RMS ‖T(Red origin) − Default origin‖ divided by TRAIN/default radius. shift is RMS induced origin displacement in the same units.
- E_equiv is mean ‖f(Tx) − T(f(x))‖². equiv_norm divides by TRAIN variance. change_norm is mean ‖T⁻¹f(Tx) − f(x)‖² divided by TRAIN variance. change_over_obs uses Red transition energy instead. The raw equivariance error scales by α² relative to the squared inverse-output difference for each window. Residual addition cancels only the identity component. The learned increment must still transform under the linear part.
- pred_energy is predicted over observed Red displacement energy. cross is twice the mean inner product of baseline prediction error and inverse-output change, normalized by Red transition energy. The pipeline checks ΔQ = change_over_obs + cross. Lower sensitivity alone need not improve Q.
- response_NSE centers predicted and actual endpoints separately over 32 actions within each start and divides total centered error energy by total actual centered energy. A constant response scores one. response_gain is the predicted/actual RMS ratio. response_change is centered prediction change energy relative to actual response energy. These are action-dependent visual effects. They do not measure closed-loop success.
- Each bootstrap draw samples entire validation episodes or action starts with replacement using the same counts across compared conditions. Recompute ratios and average over predictor initializations or joint replications. Percentile 95% intervals use 3,000 draws and RNG 20261214. They condition on fitted folds, sampled synthetic directions and fixed models. They exclude transformation refit uncertainty and training population uncertainty. No multiplicity adjustment. In architecture.csv, values are Residual minus Direct on the same encoder. The delta_Q column there is the paired difference of correction effects.

## Reproduction

From this directory with private data available, use a free GPU 0 after checking locks and compute. The inference scripts acquire native locks. The final two steps use CPU. If the private episodes.csv is absent, decompress episodes.csv.gz to ~/adajepa-visual-robustness/similarity_cache_20261214/episodes.csv before running aggregate.py. No reconstruction is needed to read the CSVs.

```bash
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 SDL_VIDEODRIVER=dummy
P="$HOME/.venvs/adajepa/bin/python"
"$P" -m unittest -v test_transforms
"$P" prepare.py
"$P" -u evaluate.py
"$P" precision.py
"$P" aggregate.py
"$P" plots.py
```

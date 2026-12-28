# December 28 · H1 reference mismatch

**Finding.** The same checkpoint can pass or fail depending on which arithmetic backend produced the anchor and which one produced the new panel. In particular, changing everything to GPU solved the original six failures and introduced two others. This pattern is reproducible with fixed visual inputs. No threshold was changed. The original test compares all 394 coordinates for each endpoint, prediction and goal with atol .002 and rtol 1e−7. No anchor is replaced.

| Cell | First observed mismatch | Max after reference-compatible replay |
| --- | ---: | ---: |
| S6 seed 1 | .00341226 | 0 |
| S6 seed 2 | .00306976 | 0 |
| C6 seed 2 | .00376749 | 0 |
| P50 seed 0 | .00302309 | 0 |
| S7-SG seed 0 | .00850925 | 0 |
| C7-SG seed 0 | .00606286 | 0 |
| C4 seed 0 on GPU | .00257942 | 0 |
| C5 seed 0 on GPU | .00441146 | 0 |

## Why the model groups differ

The original D7/S7/C7 H1 producer [prepare.py](../action_offset_2026-12-14/prepare.py) imports [gpu.py](../oracle_equivariance_2026-12-14/gpu.py), which explicitly disables TF32 for both cuDNN and CUDA matrix multiplications. All nine CPU V5 comparisons were within .00001431. The later [features.py](../overnight_2026-12-15/features.py) path allows CPU or CUDA. It leaves the cuDNN flag at its process default. The installed PyTorch build permits convolution TF32 by default and disables matrix-multiply TF32 by default. A float32 tensor alone cannot distinguish these paths. V5 [panel.py](../paper_b_v5_20261218_2352/panel.py) used CPU FP32 with groups of eight endpoints. S6 seed 0 already showed a borderline .001957 deviation. C6 seed 0 reproduces the CPU reference exactly in its probe.

**Direct evidence.** For each of 13 models or seeds the [probe](backend_probes.csv) used the start and color with the largest recorded endpoint deviation. Checkpoint hashes, RGB and transformed visual and proprioceptive tensors were checked. The same ordered actions and normalization were used. At those points CPU batches of 8 versus 32 changed outputs by at most .00000573. CPU8 reproduced the archived V5 predictions and endpoints exactly where present. With batch 32 fixed, changing backend reproduced discrepancies in observed visual endpoints before predictor scoring. C4/C5 seed 0 also matched the original CPU history exactly in these probes. Training BF16 is distinct from the measured FP32 inference paths. The scripts do not enable BF16 autocast during evaluation.

**Mechanism still under test.** The leading explanation is cuDNN convolution precision. The archives do not log every CUDA kernel or flag. An exploratory CPU operand-rounding experiment selected one convolution mask on one C4 example, then reduced the discrepancy norm in seven additional checkpoints. Remaining relative norms were .159–.534. This is an approximation with a fitted mask, unsuitable for accepting caches. The mask digits select conv1, conv2 and skip via bits 1, 2 and 4 within each residual block. The BF16 rounding control is also a simulation. The reserved [on-device test](device28.py) varies only cuDNN TF32 with the same loaded weights, input tensors and batch. It records the first changed convolution and both residuals against H1. Until those measurements arrive, specific kernel attribution is provisional.

**Effect size.** In an exploratory comparison of eight cells, maximum per-color changes in A and E were .00004981 and .00005852. [Numerical sensitivity](numerical_sensitivity.csv) includes invalid attempts only to quantify discrepancies. Only complete, passing panels contribute to the scientific contrasts.

## Reproduction and admission

The [first gate](attempt1_preflight.json) and [first residuals](attempt1_residuals.csv) record 18/20 passing cells. The [second gate](block2_preflight.json) uses [revalidate28.py](revalidate28.py) to route C4/C5 seed 0 to new CPU batch-32 panels with their own hashes and producer check. The same gate logic compares to immutable reference archives, checks aligned actions, reproduces the Red dry run and runs the original scheduler verifier. The existing GPU caches, failed panels and scheduling order remain available. The 16-color count excludes the five additional anchors per start. See [per-cell residual summary](reference_summary.csv) and [all residuals](block2_residuals.csv).

Run from this directory with server assets. Preserve the failed gate and residual files under ~/adajepa-visual-robustness/rep27/ref28 as block2_preflight.json and block2_residuals.csv before the first replay. The archived attempt1 files contain those originals. Only regenerate into a clean versioned location when reconstructing the audit. The live scheduler checks pinned hashes.

```bash
./cpu fingerprint28.py
./cpu rounding28.py
./cpu replay28.py
./cpu sensitivity28.py
./cpu revalidate28.py
bash report28.sh
./cpu gate27.py verify
```

The new CPU panel replay uses 15 low-priority processes. The GPU test is reserved once through queue28.py after the current fit. Leave existing hardware leases intact. The automatic two-hour publisher includes its CSV when available.

## Scientific consequence

The [seed-0 dry run](dry_run_by_color.csv) passed on Red and yielded a materially different result over the frozen panel. On Red, S4→S5 changed A by −.1130 and S6→S7 by +.0337. The 16-color averages were **+.0493** and **+.0603**, respectively. Only 4/16 colors had the Red direction on both components. J_S(A) was +.1468 on Red versus +.0110 [−.0051,+.0256] on the panel. Red minus panel was +.1358 [.0975,.1742] in an exploratory paired comparison. The difference also appears with unnormalized energy. The Red sign reversal does not generalize to the seed-0 panel mean. These estimates condition on the fitted models and the fixed palette, using the same 15 start clusters for all colors and 10,000 paired draws. The primary replication remains the 16-color mean in seeds 1 and 2. No colors were removed. Reproduce with `./cpu dry28.py`.

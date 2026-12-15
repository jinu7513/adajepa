# Origin-offset intervention on eight joint PushT checkpoints

The same intervention helped D7 substantially but slightly hurt C7. Residual prediction alone does not ensure low sensitivity to this change. D7 still scores worse than copying the current feature after correction. C5 also improves, so the result depends on the auxiliary losses even within cross-color training.

|Joint model|Red Q|Corrected Red Q|ΔQ [paired 95% interval]|
|---|---:|---:|---:|
|D4|2.491|1.676|−0.815 [−1.213, −0.505]|
|D5|2.926|1.361|−1.565 [−1.829, −1.338]|
|D6|2.946|1.513|−1.432 [−2.003, −1.035]|
|D7|4.208|1.945|−2.263 [−2.825, −1.784]|
|C4|0.486|0.485|−0.001 [−0.035, 0.030]|
|C5|0.256|0.170|−0.087 [−0.106, −0.070]|
|C6|0.501|0.462|−0.039 [−0.083, −0.002]|
|C7|0.0658|0.0728|+0.0070 [0.0009, 0.0116]|

Each model uses its original jointly trained seed-0 epoch-5 predictor and its own encoded inputs. The [exact-pose replay](../objective_appearance_dynamics_2026-12-14/PROTOCOL.md) has 270 H1 windows on 15 trajectories. Compute b as Red minus Default visual latent at the final observed slot. Subtract b from all three Red visual history slots, preserve actions and proprioception, add b back to the predicted endpoint and score against the untouched Red target. The offset is specific to each window. It requires a paired Default counterpart, so it is an oracle diagnostic. All models use the same physical traces but the sizes and directions of the offsets vary across encoders. The intervention does not isolate an intrinsic predictor sensitivity coefficient.

Q is total endpoint squared error over observed transition energy. Predicted energy divided by observed energy fell from 4.729 to 2.671 for D7 and 0.959 to 0.904 for C7. The denominator remains identical within each Red comparison. Percentile intervals use 10,000 paired whole-trajectory draws with RNG 20261214, conditional on the original checkpoints. No multiplicity adjustment. These windows and predictors differ from the [fresh predictor analysis](../appearance_offset_2026-12-14/README.md). Additional training seeds are in progress and are excluded here.

[Summary](summary.csv) · [Differences in changes](pairs.csv) · [Trajectory contributions](trajectory.csv) · [Checks and input hashes](validation.json). All baseline Q values matched the prior exports within relative 1e-5 plus absolute 1e-6. Zero offset gave identical predictions. GPU 0 inference took 22.2 seconds. Reproduce from this directory with idle GPU 0 and access to the original replay files.

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 SDL_VIDEODRIVER=dummy
CUDA_VISIBLE_DEVICES=0 ~/.venvs/adajepa/bin/python joint.py
~/.venvs/adajepa/bin/python summary.py
```

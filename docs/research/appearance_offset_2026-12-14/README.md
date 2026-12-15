# Does a shared history offset explain the Red prediction gap?

**Direct improved on every initialization. Residual showed no clear average benefit.** This paired oracle intervention tests sensitivity to the visual history's absolute location while preserving its internal changes. It uses the frozen seed-0 C7 encoder and six matched fresh predictors at step 10,000 trained on 8,192 windows. It does not test the original jointly trained predictor.

|Predictor|Default Q|Red Q|Red after shift|Change [95% paired interval]|Predicted / observed energy before → after|
|---|---:|---:|---:|---:|---:|
|Direct|0.07895|0.14863|0.11398|−0.03465 [−0.04546, −0.02532]|0.9335 → 0.8692|
|Residual|0.07071|0.09790|0.09877|+0.00087 [−0.00392, +0.00549]|0.8948 → 0.8764|

The difference in changes (Residual minus Direct) was +0.03552 [0.02820, 0.04415]. Direct recovered 49.7% of the descriptive Red–Default Q gap and reduced its Red Q by 23.3%. The two colors have different Q denominators, so recovery is a descriptive comparison. Direct still trails Residual after the intervention. Energy ratios moved farther below one in both models. Direct's Q gain therefore does not reflect a closer aggregate energy match. Residual energy changed measurably even though its Q interval includes zero. This rules out interpreting a null average Q change as exact translation equivariance.

## Method

Use 1,024 matched validation windows from 21 PushT trajectories, with three observed slots and a one-step target five raw controls later. For each window take b = Red visual origin − Default visual origin using only the last observed state. Subtract this same 384D vector from all three Red history slots. Leave 10 proprio and 10 action coordinates untouched. Run the saved native predictor in eval mode, restore b to its absolute visual endpoint and score against the original Red target. This shift varies by physical window and uses a paired Default image unavailable in ordinary deployment. No outcome information enters b.

Q is summed squared forecast error divided by summed squared observed displacement. Energy replaces the numerator with summed squared predicted displacement from the original origin. Recompute ratios within each initialization then average the three. Resample 21 whole trajectories with replacement 10,000 times, paired across conditions and predictors, RNG 20261214. Intervals condition on one encoder and the six given predictors. They do not estimate training population uncertainty.

The model receives an artificial combination of a Default origin and Red history differences. The result supports differential sensitivity to this intervention. It does not identify a causal fraction of the joint C7 advantage or establish a control benefit.

## Reproduction

Run from this directory with the existing private caches and an idle, unreserved GPU 0. The inference script takes both native GPU locks nonblockingly. The second command can run independently on CPU from trajectory.csv.

```bash
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 SDL_VIDEODRIVER=dummy
CUDA_VISIBLE_DEVICES=0 ~/.venvs/adajepa/bin/python intervention.py
~/.venvs/adajepa/bin/python summarize.py
```

[Per-initialization results](summary.csv) · [Trajectory sums](trajectory.csv) · [Published Q replay](parity.csv) · [Checks and SHA256s](validation.json). BF16 follows the saved evaluation. FP32 changes were −0.03465 and +0.00088. All 12 published references agreed within 2e-8. Zero offset returned identical outputs. State, action, episode/time, nonvisual features and delta invariants passed. No training, queue modification or deployment.

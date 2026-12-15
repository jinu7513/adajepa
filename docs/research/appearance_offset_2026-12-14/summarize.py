from pathlib import Path
import csv
import numpy as np

A = Path(__file__).resolve().parent
data = list(csv.DictReader((A / "trajectory.csv").open()))
assert len(data) == 756
w = np.vstack(
    [np.ones(21), np.random.default_rng(20261214).multinomial(21, [1 / 21] * 21, 10000)]
)
rows = []
for precision in ["bf16", "fp32"]:
    changes = {}
    for mode in ["direct", "residual"]:
        by_seed = []
        for seed in range(3):
            group = [
                r
                for r in data
                if (r["mode"], r["seed"], r["precision"])
                == (mode, str(seed), precision)
            ]
            vals = {}
            for arm in ("default", "redBlock", "offset"):
                lines = [r for r in group if r["arm"] == arm]
                assert [int(r["episode"]) for r in lines] == list(range(21)) and sum(
                    int(r["n"]) for r in lines
                ) == 1024
                obs, err, energy = (
                    w @ np.array([float(r[k]) for r in lines])
                    for k in ("obs", "err", "energy")
                )
                assert np.all(obs > 0)
                if arm == "redBlock":
                    base = obs
                if arm == "offset":
                    np.testing.assert_array_equal(obs, base)
                vals[arm + "_Q"] = err / obs
                vals[arm + "_energy"] = energy / obs
            by_seed.append(vals)
        mean = {k: np.mean([v[k] for v in by_seed], axis=0) for k in vals}
        for seed, v in enumerate(by_seed + [mean]):
            r = dict(precision=precision, mode=mode, seed=seed if seed < 3 else "mean")
            r.update({k: x[0] for k, x in v.items()})
            for k in ("Q", "energy"):
                diff = v["offset_" + k] - v["redBlock_" + k]
                r[k + "_change"] = diff[0]
                r[k + "_lo"], r[k + "_hi"] = np.quantile(diff[1:], [0.025, 0.975])
            rows.append(r)
            if seed == 3:
                print(r)
        changes[mode] = mean["offset_Q"] - mean["redBlock_Q"]
    interaction = changes["residual"] - changes["direct"]
    print("interaction", interaction[0], np.quantile(interaction[1:], [0.025, 0.975]))
with (A / "summary.csv").open("w") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)

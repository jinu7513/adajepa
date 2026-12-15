from pathlib import Path
import sys, numpy as np

P = Path(__file__).resolve().parent
sys.path.insert(0, str(P.parent / "objective_appearance_dynamics_2026-12-14"))
from gate import rows, write

data = rows(P / "episodes.csv")
ids = sorted(set(int(t["episode"]) for t in data))
assert len(ids) == 15
w = (
    np.vstack(
        [
            np.ones(15),
            np.random.default_rng(20261214).multinomial(15, np.ones(15) / 15, 10000),
        ]
    )
    / 15
)
groups = {}
for t in data:
    groups.setdefault((t["model"], t["transform"], int(t["seed"])), []).append(t)


def metrics(g):
    g = sorted(g, key=lambda t: int(t["episode"]))
    assert [int(t["episode"]) for t in g] == ids

    def avg(k):
        return w @ np.array([float(t[k]) for t in g])

    a, p, e, v, r = map(avg, ["actual", "pred", "error", "radius2", "red"])
    dot = (a + p - e) / 2
    np.testing.assert_allclose(avg("errR"), avg("errD") + e + avg("cross"), atol=1e-12)
    return dict(
        raw_actual=a,
        raw_pred=p,
        raw_error=e,
        radius2=v,
        A=a / v,
        P=p / v,
        E=e / v,
        NSE=e / a,
        skill=1 - e / a,
        cos=dot / np.sqrt(a * p),
        projection=dot / a,
        lag=avg("lag") / a,
        shuffle=avg("shuffle") / a,
        win=avg("win"),
        A_over_R=a / r,
        A_over_D=a / avg("default"),
        E_over_R=e / r,
        Q=avg("errR") / r,
        Q_default=avg("errD") / avg("default"),
    )


M = {k: metrics(g) for k, g in groups.items()}


def point(v):
    return {k: x[0] for k, x in v.items()}


write(
    P / "seeds.csv",
    [dict(model=m, transform=t, seed=i, **point(v)) for (m, t, i), v in M.items()],
)
means = {}
for m, t, i in M:
    if i:
        continue
    seeds = [v for (a, b, j), v in M.items() if (a, b) == (m, t)]
    assert len(seeds) == (3 if m.endswith("7") else 1)
    means[m, t] = {k: np.mean([v[k] for v in seeds], 0) for k in seeds[0]}


def save(name, d):
    rec = []
    for label, v in d.items():
        for k, x in v.items():
            lo, hi = np.quantile(x[1:], [0.025, 0.975])
            rec.append(dict(label=label, metric=k, value=x[0], lo=lo, hi=hi))
    write(P / name, rec)


save("intervals.csv", {m + "_" + t: v for (m, t), v in means.items()})
write(
    P / "summary.csv",
    [dict(model=m, transform=t, **point(v)) for (m, t), v in means.items()],
)
contrasts = {}
for (m, t), v in means.items():
    if t != "identity":
        contrasts[m + "_" + t + "_minus_identity"] = {
            k: x - means[m, "identity"][k] for k, x in v.items()
        }
for m, n in [("S7", "C7"), ("S7", "D7")]:
    contrasts[m + "_minus_" + n] = {
        k: x - means[n, "identity"][k] for k, x in means[m, "identity"].items()
    }
for m in "DC":
    for a, b in [(5, 4), (7, 6), (6, 4), (7, 5)]:
        contrasts[f"{m}{a}_minus_{m}{b}_seed0"] = {
            k: x - M[m + str(b), "identity", 0][k]
            for k, x in M[m + str(a), "identity", 0].items()
        }
save("contrasts.csv", contrasts)
for (m, t), v in means.items():
    print(
        m,
        t,
        *[
            f"{v[k][0]:.4f}"
            for k in "A P E NSE cos projection lag shuffle win A_over_R Q".split()
        ],
    )
oracle = rows(P.parent / "oracle_equivariance_2026-12-14" / "episode_errors.csv")
comparison = {}
for m in ["D7", "S7", "C7"]:
    estimates = []
    for i in range(3):

        def old(arm):
            v = sorted(
                [
                    t
                    for t in oracle
                    if t["model"] == m and int(t["seed"]) == i and t["arm"] == arm
                ],
                key=lambda t: int(t["episode"]),
            )
            assert [int(t["episode"]) for t in v] == ids
            return (w @ np.array([float(t["err"]) for t in v])) / (
                w @ np.array([float(t["obs"]) for t in v])
            )

        np.testing.assert_allclose(old("baseline"), M[m, "identity", i]["Q"], atol=1e-5)
        estimates.append(old("framewise"))
    transfer = np.mean(estimates, 0)
    comparison[m] = dict(
        Q_transfer=transfer,
        Q_native_minus_transfer=means[m, "identity"]["Q"] - transfer,
    )
save("transfer.csv", comparison)

import csv, sys, gzip, shutil
from pathlib import Path
from collections import defaultdict

P = Path(__file__).resolve().parent
sys.path.insert(0, str(P.parent / "objective_appearance_dynamics_2026-12-14"))
from gate import read, write, rows, np, sha

W = Path.home() / "adajepa-visual-robustness/similarity_cache_20261214"
src = W / "episodes.csv"
assert sha(src) == read(P / "validation.json")["results_hash"]
with src.open("rb") as f, gzip.open(P / "episodes.csv.gz", "wb") as dest:
    shutil.copyfileobj(f, dest)
groups = defaultdict(lambda: defaultdict(list))
keys = ["study", "model", "training_seed", "predictor", "init", "scope", "transform"]
for r in rows(src):
    if r["scope"] == "synthetic":
        r["transform"] = "_".join(r["transform"].split("_")[:2])
    groups[tuple(r[k] for k in keys)][int(r["episode"])].append(r)


def weights(n):
    return np.vstack(
        [np.ones(n), np.random.default_rng(20261214).multinomial(n, [1 / n] * n, 3000)]
    )


ws = {n: weights(n) for n in [15, 21]}


def reductions(e):
    order = sorted(e)
    x = [e[k] for k in order]
    v = float(x[0][0]["variance"])

    def total(k):
        a = np.array([np.mean([float(r[k]) for r in items]) for items in x])
        if k in ("action", "actual", "response", "response_change"):
            idx = np.array([float(g[0]["actual"]) > 0 for g in x])
            a = a[idx]
            assert len(a) == 15
        return ws[len(a)] @ a

    den = total("obs")
    n = total("n")
    act = total("actual")
    assert np.all(den > 0) and np.all(act > 0)
    return dict(
        Q=total("err") / den,
        gap=np.sqrt(total("gap") / n / v),
        shift=np.sqrt(total("shift") / n / v),
        E_equiv=total("equiv") / n,
        equiv_norm=total("equiv") / n / v,
        change_norm=total("change") / n / v,
        change_over_obs=total("change") / den,
        pred_energy=total("pred") / den,
        response_NSE=total("action") / act,
        response_gain=np.sqrt(total("response") / act),
        response_change=total("response_change") / act,
        cross=2 * total("dot") / den,
    )


allstats = {}
per = []
summ = []
contrast = []


def export(table, labels, values):
    r = labels.copy()
    for k, v in values.items():
        r[k] = v[0]
        r[k + "_lo"], r[k + "_hi"] = np.quantile(v[1:], [0.025, 0.975])
    table.append(r)


for key, e in groups.items():
    vals = reductions(e)
    base = allstats.get(key[:5] + ("baseline", "identity"), vals)
    for k in ("Q", "response_NSE", "gap"):
        vals["delta_" + k] = vals[k] - base[k]
    np.testing.assert_allclose(
        vals["delta_Q"], vals["change_over_obs"] + vals["cross"], atol=1e-7
    )
    allstats[key] = vals
    per.append(dict(zip(keys, key)) | {k: v[0] for k, v in vals.items()})
    assert len(e) == 15 if key[0] == "joint" else len(e) == 21


def avg(items):
    return {k: np.mean([item[k] for item in items], 0) for k in items[0]}


for key, v in allstats.items():
    study, m, i, mode, seed, scope, name = key
    if i != "0" or seed not in ("-1", "0"):
        continue
    labels = dict(study=study, model=m, predictor=mode, scope=scope, transform=name)
    if study == "joint":
        export(summ, labels, v)
        if m in ("C7", "S7", "D7"):
            vals = [
                allstats[study, m, str(j), mode, seed, scope, name] for j in range(3)
            ]
            export(summ, labels | dict(study="joint_3seed_mean"), avg(vals))
    else:
        vals = avg([allstats[study, m, i, mode, str(j), scope, name] for j in range(3)])
        export(summ, labels, vals)
        if mode == "residual":
            direct = avg(
                [allstats[study, m, i, "direct", str(j), scope, name] for j in range(3)]
            )
            export(
                contrast,
                labels | dict(predictor="residual_minus_direct"),
                {k: vals[k] - direct[k] for k in vals},
            )
write(P / "per_seed.csv", per)
write(P / "summary.csv", summ)
write(P / "architecture.csv", contrast)
for scope in ["oracle", "train_only", "synthetic"]:
    write(P / (scope + ".csv"), [r for r in summ if r["scope"] in ("baseline", scope)])
print(len(groups), len(summ), len(contrast))
interaction = []
for row in contrast:
    if row["model"] != "S7":
        continue
    scope, name = row["scope"], row["transform"]

    def architecture(m):
        direct, residual = [
            avg(
                [
                    allstats["frozen", m, "0", mode, str(i), scope, name]
                    for i in range(3)
                ]
            )
            for mode in ("direct", "residual")
        ]
        return {
            k: residual[k] - direct[k]
            for k in (
                "Q",
                "delta_Q",
                "equiv_norm",
                "change_over_obs",
                "response_NSE",
                "delta_response_NSE",
                "response_change",
            )
        }

    s, c = architecture("S7"), architecture("C7")
    export(interaction, dict(scope=scope, transform=name), {k: s[k] - c[k] for k in s})
write(P / "interaction.csv", interaction)

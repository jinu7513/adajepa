from common import *
from collections import defaultdict

tiny = 1e-12


def ratio(x, y):
    return np.divide(x, y, out=np.full_like(x, np.nan), where=y > tiny)


def metrics(v, temporal):
    r, p, e, d = [v[k] for k in ("R", "P", "E", "dot")]
    z = dict(
        R=r,
        P=p,
        E=e,
        dot=d,
        cross_term=-2 * d,
        g=np.sqrt(ratio(p, r)),
        cos=ratio(d, np.sqrt(r * p)),
        NSE=ratio(e, r),
        energy=ratio(p, r),
        alignment=ratio(2 * d, r),
    )
    z["cos"] = np.where((r > tiny) & (p > tiny), z["cos"], np.nan)
    np.testing.assert_allclose(
        z["NSE"], 1 + z["energy"] - z["alignment"], rtol=1e-8, atol=1e-9
    )
    z.update({k: v[k] for k in v if k.startswith("offset_")})
    z["offset_NSE"] = ratio(v["offset_E"], v["offset_R"])
    z["offset_cos"] = np.where(
        (v["offset_P"] > tiny) & (v["offset_R"] > tiny),
        ratio(v["offset_dot"], np.sqrt(v["offset_R"] * v["offset_P"])),
        np.nan,
    )
    if temporal:
        z["Q"] = z["NSE"]
        return z
    for k in ["common", "total", "valid", "switch100", "switch3000"]:
        z[k] = v[k]
    z["zero_NSE"] = np.ones_like(r)
    z["zero_cos"] = np.full_like(r, np.nan)
    for a in ["oracle", "cv", "local", "default", "default_all"]:
        z[a + "_k"] = v[a + "_k"]
        z[a + "_NSE"] = ratio(v[a + "_E"], r)
        z[a + "_cos"] = np.where(
            (v[a + "_P"] > tiny) & (r > tiny),
            ratio(v[a + "_dot"], np.sqrt(r * v[a + "_P"])),
            np.nan,
        )
        z[a + "_delta_NSE"] = z[a + "_NSE"] - z["NSE"]
    for k, x in v.items():
        if k.endswith(("_regret", "_block", "_changed")):
            z[k] = ratio(x, v["valid"])
            if not k.startswith("raw_") and not k.endswith("_changed"):
                z[k + "_delta"] = ratio(x - v["raw_" + k.split("_")[-1]], v["valid"])
    return z


def run(temporal):
    prefix = "temporal_" if temporal else ""
    records = rows(P / ("temporal_episodes.csv" if temporal else "starts.csv"))
    groups = defaultdict(list)
    for t in records:
        groups[
            t["model"], t["mode"], t["color"], int(t.get("h", 1)), int(t["step"])
        ].append(t)
    n = 21 if temporal else 15
    w = np.vstack(
        [
            np.ones(n),
            np.random.default_rng(20261214).multinomial(n, np.ones(n) / n, 10000),
            1 - np.eye(n),
        ]
    )
    names = [
        k
        for k in records[0]
        if k not in "model mode init step h color start episode n tiny_R tiny_P".split()
        and not k.endswith("_ids")
    ]
    result = []
    seeds = []
    loo = []
    paired = []
    keep = {}

    def emit(info, z, collection):
        for k, v in z.items():
            x = v.mean(0)
            ok = x[1:10001]
            ok = ok[np.isfinite(ok)]
            lo, hi = np.quantile(ok, [0.025, 0.975]) if len(ok) else (np.nan, np.nan)
            collection.append(
                dict(
                    **info,
                    metric=k,
                    mean=x[0],
                    lo=lo,
                    hi=hi,
                    defined=len(ok),
                    seed0=v[0, 0],
                    seed1=v[1, 0],
                    seed2=v[2, 0],
                )
            )
            if (
                not temporal
                and ("regret" in k or k.endswith("_block"))
                and collection is result
            ):
                loo.append(
                    dict(
                        **info,
                        metric=k,
                        min=x[10001:].min(),
                        max=x[10001:].max(),
                        **{f"omit_{ep}": a for ep, a in zip(ids, x[10001:])},
                    )
                )

    for m, a, c, h in itertools.product(
        models, modes, colors, [1] if temporal else [1, 3]
    ):
        prev = {}
        for s in steps:
            g = sorted(
                groups[m, a, c, h, s], key=lambda t: (int(t["init"]), int(t["episode"]))
            )
            ids = sorted(set(int(t["episode"]) for t in g))
            assert len(ids) == n and [
                (int(t["init"]), int(t["episode"])) for t in g
            ] == list(itertools.product(range(3), ids))
            weights = w * np.array([float(t["n"]) for t in g[:n]])
            weights /= weights.sum(1, keepdims=True)
            x = np.array([[float(t[k] or 0) for t in g] for k in names]).reshape(
                len(names), 3, n
            )
            z = metrics(dict(zip(names, x @ weights.T)), temporal)
            info = dict(model=m, mode=a, color=c, h=h, step=s)
            emit(info, z, result)
            for i in range(3):
                seeds.append(dict(**info, init=i, **{k: v[i, 0] for k, v in z.items()}))
            if s in (100, 3000):
                prev[s] = z
            if s == 10000:
                for old, y in prev.items():
                    emit(
                        dict(**info, contrast=f"10000-{old}"),
                        {
                            k: v - y[k]
                            for k, v in z.items()
                            if not k.startswith("switch")
                        },
                        paired,
                    )
                keep[m, a, c, h] = {
                    k: v
                    for k, v in z.items()
                    if k
                    in [
                        "NSE",
                        "cos",
                        "g",
                        "Q",
                        "cv_NSE",
                        "oracle_NSE",
                        "local_NSE",
                        "default_NSE",
                        "raw_regret",
                        "cv_regret",
                        "raw_block",
                        "offset_NSE",
                        "offset_E",
                    ]
                }
        print(prefix, m, a, c, h, flush=True)
    for (m, a, c, h), z in keep.items():
        for label, key in [
            ("R-D", (m, "direct", c, h)),
            ("Red-Default", (m, a, "default", h)),
            ("D7-S7", ("S7", a, c, h)),
            ("D7-C7", ("C7", a, c, h)),
        ]:
            if (
                (label == "R-D" and a == "residual")
                or (label == "Red-Default" and c == "redBlock")
                or (label.startswith("D7-") and m == "D7")
            ):
                emit(
                    dict(model=m, mode=a, color=c, h=h, step=10000, contrast=label),
                    {k: v - keep[key][k] for k, v in z.items()},
                    paired,
                )
    for file, data in [
        ("summary", result),
        ("seeds", seeds),
        ("contrasts", paired),
        ("leave_one_out", loo),
    ]:
        if data:
            for t in data:
                for k, v in t.items():
                    if isinstance(v, float) and not np.isfinite(v):
                        t[k] = ""
            write(P / (prefix + file + ".csv"), data)


if __name__ == "__main__":
    run(False)
    run(True)

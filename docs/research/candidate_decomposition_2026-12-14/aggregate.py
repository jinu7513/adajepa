from analyze import *
from collections import defaultdict

w = (
    np.vstack(
        [
            np.ones(15),
            np.random.default_rng(20261214).multinomial(15, np.ones(15) / 15, 10000),
        ]
    )
    / 15
)


def load(f, keys):
    d = defaultdict(list)
    for t in rows(P / f):
        d[tuple(t[k] for k in keys.split())].append(t)
    for k, g in d.items():
        g.sort(key=lambda t: (int(t["seed"]), int(t["start"])))
        assert [(int(t["seed"]), int(t["start"])) for t in g] == [
            (i, j) for i in range(3) for j in range(15)
        ]
    return d


def calc(g):
    names = [
        k
        for k in g[0]
        if k not in ["model", "mode", "seed", "h", "color", "start", "step"]
        and not k.endswith(("_selected", "_ties"))
    ]
    x = np.array([[float(t[k]) for t in g] for k in names]).reshape(len(names), 3, 15)
    v = dict(zip(names, x @ w.T))
    if "err" in v:
        return dict(NSE=v["err"] / v["actual"], gain=np.sqrt(v["pred"] / v["actual"]))
    for a in ("", "prop_"):
        den = v[a + "actual"]
        gain = np.sqrt(v[a + "pred"] / den)
        cos = v[a + "dot"] / den / gain
        nse = v[a + "response"] / den
        v.update(
            pref(a[:-1], dict(nse=nse, gain=gain, cos=cos))
            if a
            else dict(
                nse=nse,
                gain=gain,
                cos=cos,
                amplitude=(gain - 1) ** 2,
                direction=2 * gain * (1 - cos),
            )
        )
    np.testing.assert_allclose(v["nse"], v["amplitude"] + v["direction"])
    for k in [
        "position2",
        "angle2",
        "observed_position2",
        "observed_angle2",
        "block_energy",
    ]:
        v[k + "_rms"] = np.sqrt(v[k])
    for k in [
        "fix_mean",
        "fix_response",
        "fix_visual_response",
        "fix_proprio_response",
        "oracle",
    ]:
        for j in ["regret", "pose", "block"]:
            v[k + "_delta_" + j] = v[k + "_" + j] - v["base_" + j]
    return v


def emit(d):
    for k, x in d.items():
        y = x.mean(0)
        lo, hi = np.quantile(y[1:], [0.025, 0.975])
        yield dict(
            metric=k,
            mean=y[0],
            lo=lo,
            hi=hi,
            seed0=x[0, 0],
            seed1=x[1, 0],
            seed2=x[2, 0],
        )


for f, keys, out in [
    ("steps.csv", "model h color step mode", "learning.csv"),
    ("starts.csv", "model h color mode", "summary.csv"),
]:
    groups = load(f, keys)
    rec = []
    for label, g in groups.items():
        if label[-1] != "direct":
            continue
        d = calc(g)
        r = calc(groups[(*label[:-1], "residual")])
        for mode, m in [
            ("direct", d),
            ("residual", r),
            ("R-D", {k: r[k] - d[k] for k in d}),
        ]:
            rec.extend(
                dict(**dict(zip(keys.split(), (*label[:-1], mode))), **t)
                for t in emit(m)
            )
            if f == "starts.csv" and label[2] == "redBlock":
                print(
                    *label[:2],
                    mode,
                    *[
                        round(m[k][:, 0].mean(), 5)
                        for k in "total common response nse gain cos amplitude direction base_regret base_pose base_block position2_rms angle2_rms fix_mean_regret fix_response_regret".split()
                    ],
                )
    write(P / out, rec)

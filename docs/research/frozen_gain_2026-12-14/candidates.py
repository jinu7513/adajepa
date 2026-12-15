from common import *

audit = load(P / "manifest.json")
eps = list(audit["episodes"].values())
assert len(set(eps)) == 15
tiny = 1e-12
rec = []
selections = {}


def scale(cross, power):
    return np.maximum(
        0,
        np.divide(
            cross, power, out=np.zeros_like(cross, dtype=float), where=power > tiny
        ),
    )


def gains(p, r):
    power = sq(p).sum(1)
    cross = (p * r).sum((1, 2))
    return (
        np.full(15, scale(cross.sum(), power.sum())),
        scale(cross.sum() - cross, power.sum() - power),
        scale(cross, power),
    )


def cost(z, g):
    return (
        sq(z[..., :384] - g[:, None, :384]) / 384
        + sq(z[..., 384:] - g[:, None, 384:]) / 10
    )


def get(path, k):
    with np.load(path) as f:
        return f[k].astype(float)


def add(d, pref, metrics):
    for k, v in metrics.items():
        d[pref + k] = v


for m, h in itertools.product(models, [1, 3]):
    cut = int(h == 3)
    sources = [
        [root(m) / "candidate_cache" / name(m, h, j, c) for j in range(15)]
        for c in colors
    ]

    def field(k):
        return np.array([[get(f, k) for f in fs] for fs in sources])

    Y = field("y")[:, :, cut:]
    G = field("goal")
    end = field("end")[0, :, cut:]
    gs = field("goal_state")[0]
    rel = end[:, :, :5] - gs[:, None, :5]
    phys = (
        sq(rel[:, :, 2:4]) / 400
        + (np.arctan2(np.sin(rel[:, :, 4]), np.cos(rel[:, :, 4])) / (np.pi / 9)) ** 2
    )
    r = center(Y[..., :384])
    for mode, i, s in itertools.product(modes, range(3), steps):
        folder = home(m, mode, i) / "candidate_predictions"
        Z = np.array(
            [
                [get(folder / f"step{s}_{a.name}", "predicted") for a in fs]
                for fs in sources
            ]
        )[:, :, cut:]
        p = center(Z[..., :384])
        paired = offset(p, r)
        gains0 = gains(p[0], r[0])
        for ci, c in enumerate(colors):
            ident = dict(model=m, mode=mode, init=i, step=s, h=h, color=c)
            y = Y[ci]
            z = Z[ci]
            goal = G[ci]
            native = cost(y, goal)
            span = np.ptp(native, axis=1)
            u, b = p[ci], r[ci]
            ora, cv, local = gains(u, b)
            mean = z[:, :, :384].mean(1, keepdims=True)
            e = z[:, :, :384] - y[:, :, :384]
            d = dict(
                n=np.full(15, 32 - cut),
                tiny_R=sq(b).sum(1) <= tiny,
                tiny_P=sq(u).sum(1) <= tiny,
                common=sq(e.mean(1)),
                total=sq(e).mean(1),
                oracle_k=ora,
                cv_k=cv,
                default_k=gains0[1],
                default_all_k=gains0[0],
                local_k=local,
            )

            def terms(v):
                return {k: x.mean(1) for k, x in stats(v, b).items()}

            d.update(terms(u))
            np.testing.assert_allclose(d["total"], d["common"] + d["E"], atol=1e-10)
            add(d, "offset_", {k: v.mean(1) for k, v in paired.items()})
            for key, k in [
                ("oracle", ora),
                ("cv", cv),
                ("default", gains0[1]),
                ("default_all", gains0[0]),
                ("local", local),
            ]:
                q = u * k[:, None, None]
                add(d, key + "_", {a: v for a, v in terms(q).items() if a != "R"})
            d["valid"] = (span > tiny).astype(int)
            arms = dict(
                raw=z[:, :, :384],
                zero=mean,
                cv=mean + u * cv[:, None, None],
                default=mean + u * gains0[1][:, None, None],
                mean=y[:, :, :384].mean(1, keepdims=True) + u,
                response=mean + b,
                visual=y[:, :, :384],
                swap=mean + p[1 - ci],
                all=y[:, :, :384],
            )
            for arm, v in arms.items():
                fixed = z.copy()
                fixed[:, :, :384] = v
                if arm == "all":
                    fixed = y
                else:
                    np.testing.assert_array_equal(fixed[:, :, 384:], z[:, :, 384:])
                pred = cost(fixed, goal)
                mask = pred == pred.min(1, keepdims=True)
                if arm == "raw":
                    base = mask
                w = mask / mask.sum(1, keepdims=True)
                regret = (w * (native - native.min(1, keepdims=True))).sum(
                    1
                ) / np.where(span > tiny, span, 1)
                block = (w * (phys - phys.min(1, keepdims=True))).sum(1)
                changed = np.any(mask != base, axis=1)
                if arm == "all":
                    assert np.max(regret) == 0
                for k, v0 in [
                    ("regret", regret),
                    ("block", block),
                    ("changed", changed.astype(float)),
                ]:
                    d[arm + "_" + k] = v0 * d["valid"]
                d[arm + "_ids"] = [
                    "|".join(map(str, np.flatnonzero(v) + cut)) for v in mask
                ]
                if arm == "raw" and s in (100, 3000):
                    selections[ci, s] = mask.copy()
                if arm == "raw" and s == 10000:
                    for old in [100, 3000]:
                        before = selections[ci, old]
                        d["switch" + str(old)] = np.any(mask != before, axis=1).astype(
                            float
                        )
            for old in (100, 3000):
                d.setdefault("switch" + str(old), np.zeros(15))
            for j in range(15):
                rec.append(
                    dict(
                        **ident,
                        start=j,
                        episode=eps[j],
                        **{k: v[j] for k, v in d.items()},
                    )
                )
        if s == 10000:
            selections.clear()
    print(m, h, flush=True)
write(P / "starts.csv", rec)

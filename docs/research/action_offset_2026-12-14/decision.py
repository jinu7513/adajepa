from offsets import *
from collections import defaultdict


def score(y, p, goal, state, goalstate, other):
    # Measure squared costs after weighting per modality.
    scale = np.sqrt(np.repeat([384.0, 10.0], [384, 10]))
    d = (y - goal) / scale
    e = (p - y) / scale
    r = center(e)
    dot = lambda x, z: (x * z).sum(1)
    norm = lambda x: dot(x, x)
    c = cost(y, goal)
    pred = cost(p, goal)
    delta = pred - c
    lin = 2 * dot(d, e)
    quad = norm(e)
    bias = 2 * dot(center(d), e.mean(0))
    resp = 2 * dot(d, r) + norm(r)
    inter = 2 * dot(r, e.mean(0))
    np.testing.assert_allclose(delta, lin + quad, atol=1e-11)
    np.testing.assert_allclose(center(delta), center(bias + resp + inter), atol=1e-11)
    order = c.argsort()
    opt, nextbest = order[:2]
    chosen = pred.argmin()
    a, b = np.triu_indices(len(y), 1)
    l, u = order[a], order[b]
    margin = c[u] - c[l]
    assert margin.min() > 0 and len(np.unique(pred)) == len(pred)
    inv = pred[l] > pred[u]
    np.testing.assert_array_equal(inv, delta[l] - delta[u] > margin)
    span = np.ptp(c)

    def rms(x):
        return np.sqrt(np.mean(x**2))

    pc = physical(state, goalstate)
    out = rank(pred, c, pc)
    out.update(
        hit=float(opt == chosen),
        true_rank=int(np.where(order == chosen)[0][0]) + 1,
        top5=float(chosen in order[:5]),
        best2_flip=float(pred[opt] > pred[nextbest]),
        margin=(c[nextbest] - c[opt]) / span,
        top5_inv=inv[b < 5].mean(),
        best_vs4_inv=inv[(a == 0) & (b < 5)].mean(),
        far_inv=inv[a >= 5].mean(),
        parallel2=np.mean(dot(d, e) ** 2 / c),
        perp2=np.mean(norm(e) - dot(d, e) ** 2 / c),
    )
    for name, x in dict(
        gap=delta,
        linear=lin,
        quadratic=quad,
        bias=bias,
        response=resp,
        interaction=inter,
    ).items():
        gap = (x[l] - x[u]) / span
        out[name + "_rms"] = rms(gap)
        out[name + "_top5_rms"] = rms(gap[b < 5])
        out[name + "_selected"] = (x[opt] - x[chosen]) / span
        out[name + "_second"] = (x[opt] - x[nextbest]) / span
    assert out["gap_selected"] + 1e-10 >= out["regret"]
    for name, q in [
        ("fix_mean", center(p) + y.mean(0)),
        ("fix_response", center(y) + p.mean(0)),
        ("oracle", y),
        ("transfer", center(other) + p.mean(0)),
    ]:
        z = rank(cost(q, goal), c, pc)
        for k in ("regret", "pose", "block"):
            out[name + "_" + k] = z[k]
    visual = dec(p[:, :384], y[:, :384])
    out.update({"vis_" + k: v for k, v in visual.items()})
    return out


def run():
    banks()
    rec = []
    groups = defaultdict(list)
    for m in ["S7", "C7", "D7"]:
        for mode in ["joint", "direct", "residual"]:
            if m == "D7" and mode != "joint" and not (D / "validated.json").exists():
                continue
            for h in (1, 3):
                sl = slice(h == 3 and 1 or 0, None)
                for i in range(3):
                    for j in range(15):
                        x, y, p, goal, gs = map(
                            np.stack,
                            zip(*(data(m, i, mode, h, j, c) for c in range(2))),
                        )
                        for c in [0, 1]:
                            for gi, n in enumerate((15, 10, 20)):
                                transfer = p[c, sl].copy()
                                transfer[:, :384] = center(p[1 - c, sl, :384]) + p[
                                    c, sl, :384
                                ].mean(0)
                                out = score(
                                    y[c, sl],
                                    p[c, sl],
                                    goal[c, gi],
                                    ends[h, j][sl],
                                    gs[c, gi],
                                    transfer,
                                )
                                oracle = transfer.copy()
                                oracle[:, :384] += center(
                                    y[c, sl, :384] - y[1 - c, sl, :384]
                                )
                                out["fix_offset_regret"] = rank(
                                    cost(oracle, goal[c, gi]),
                                    cost(y[c, sl], goal[c, gi]),
                                    {},
                                )["regret"]
                                groups[m, mode, h, c, n].append(out)
                                rec.append(
                                    dict(
                                        model=m,
                                        mode=mode,
                                        h=h,
                                        color=c,
                                        goal=n,
                                        seed=i,
                                        start=j,
                                        **out,
                                    )
                                )
                print(m, mode, h, flush=True)
    write(P / "decisions.csv", rec)
    w = boot()
    res = []
    for (m, mode, h, c, n), g in groups.items():
        if n == 10:
            continue
        for ng in [15] if n == 15 else [10, 20, "extra"]:

            def get(mode):
                def matrix(n):
                    z = groups[m, mode, h, c, n]
                    return np.array([[r[k] for r in z] for k in g[0]]).reshape(
                        len(g[0]), 3, 15
                    )

                values = (matrix(10) + matrix(20)) / 2 if ng == "extra" else matrix(ng)
                return dict(zip(g[0], values @ w.T))

            u = get(mode)
            ident = dict(model=m, mode=mode, h=h, color=c, goal=ng)
            res.extend(summary(ident, u))
            if mode == "residual":
                d = get("direct")
                res.extend(
                    summary(
                        dict(ident, mode="R-D"), {k: x - d[k] for k, x in u.items()}
                    )
                )
    write(P / "ranking.csv", res)


if __name__ == "__main__":
    run()

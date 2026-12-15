from offsets import *

banks()
checks = []
base = rows(P / "starts.csv")
reg = rows(P.parent / "candidate_decomposition_2026-12-14/starts.csv")
old = {
    (t["model"], t["mode"], t["h"], t["color"], t["seed"], t["start"]): t for t in reg
}
for t in rows(P / "decisions.csv"):
    if t["model"] == "D7" or t["mode"] == "joint" or t["goal"] != "15":
        continue
    o = old[
        t["model"],
        t["mode"],
        t["h"],
        ["default", "redBlock"][int(t["color"])],
        t["seed"],
        t["start"],
    ]
    for k, r in [
        ("regret", "base_regret"),
        ("fix_response_regret", "fix_response_regret"),
        ("block", "base_block"),
        ("vis_total", "total"),
    ]:
        assert abs(float(t[k]) - float(o[r])) < 1e-7
for m, mode, h in sorted(set((t["model"], t["mode"], int(t["h"])) for t in base)):
    g = [t for t in base if (t["model"], t["mode"], int(t["h"])) == (m, mode, h)]
    assert len(g) == 45
    a, p, e = [
        np.array([float(t[k]) for t in g]).reshape(3, 15)
        for k in ("actual", "pred", "response")
    ]
    rng = np.random.default_rng(20261214 + h)
    perm = np.zeros((3, 10000))
    for j in range(15):
        sh = rng.permuted(np.broadcast_to(np.arange(32), (10000, 32)), axis=1)
        for i in range(3):
            x, y, yp, *_ = map(
                np.stack, zip(*(data(m, i, mode, h, j, c) for c in range(2)))
            )
            t = center(y[1, :, :384] - y[0, :, :384])
            b = center(yp[1, :, :384] - yp[0, :, :384])
            cross = t @ b.T
            perm[i] += a[i, j] + p[i, j] - 2 * cross[np.arange(32), sh].mean(1)
            np.testing.assert_allclose(en(t - b), e[i, j])
    perm = (perm / a.sum(1)[:, None]).mean(0)
    expected = 1 + (p.sum(1) / a.sum(1)).mean()
    assert abs(perm.mean() - expected) < 0.005
    actual = (e.sum(1) / a.sum(1)).mean()
    loo = ((e.sum(1)[:, None] - e) / (a.sum(1)[:, None] - a)).mean(0)
    checks.append(
        dict(
            model=m,
            mode=mode,
            h=h,
            NSE=actual,
            exact_permutation=expected,
            MC_mean=perm.mean(),
            q025=np.quantile(perm, 0.025),
            q975=np.quantile(perm, 0.975),
            permutations_better=int((perm <= actual).sum()),
            loo_min=loo.min(),
            loo_max=loo.max(),
            starts_better_than_zero=int(((e / a).mean(0) < 1).sum()),
        )
    )
write(P / "permutation.csv", checks)
print("Passed", len(checks))

from analyze import *

g = rows(P / "starts.csv")
out = []
for m in ["S7", "C7"]:
    for h in ["1", "3"]:
        for c in ["default", "redBlock"]:
            a, b = [
                sorted(
                    [
                        t
                        for t in g
                        if (t["model"], t["h"], t["color"], t["mode"])
                        == (m, h, c, mode)
                    ],
                    key=lambda t: (t["seed"], int(t["start"])),
                )
                for mode in ("direct", "residual")
            ]
            assert len(a) == len(b) == 45
            for t, u in zip(a, b):
                assert t["base_ties"] == u["base_ties"] == "1"
                assert t["actual"] == u["actual"]
            for k in ["base_regret", "base_pose", "base_block", "base_disagree"]:
                v = np.array([float(u[k]) - float(t[k]) for t, u in zip(a, b)]).reshape(
                    3, 15
                )
                loo = (v.sum() - v.sum(0)) / 42
                out.append(
                    dict(
                        model=m,
                        h=h,
                        color=c,
                        metric=k,
                        better=(v < 0).sum(),
                        equal=(v == 0).sum(),
                        worse=(v > 0).sum(),
                        same_choice=sum(
                            t["base_selected"] == u["base_selected"]
                            for t, u in zip(a, b)
                        ),
                        min_leave_one_out=loo.min(),
                        max_leave_one_out=loo.max(),
                    )
                )
write(P / "stability.csv", out)
rng = np.random.default_rng(123)
x = rng.normal(size=(32, 394))
u = rng.normal(size=394)
np.testing.assert_allclose(dec(x + u, x)["response"], 0, atol=1e-25)
np.testing.assert_allclose(dec(x + u, x)["common"], u @ u)
np.testing.assert_allclose(dec(2 * x, x)["response"], en(center(x)))
assert rank(np.ones(3), np.arange(3.0), {})["regret"] == 0.5
assert rank(np.ones(3), np.arange(3.0), {})["disagree"] == 0.5
np.testing.assert_allclose(wrap(np.deg2rad(358)), np.deg2rad(-2))
for t in rows(P / "learning.csv"):
    if t["step"] == "10000" and t["metric"] == "NSE":
        ref = next(
            u
            for u in rows(P / "summary.csv")
            if u["h"] == "1"
            and u["metric"] == "nse"
            and all(t[k] == u[k] for k in ("model", "mode", "color"))
        )
        np.testing.assert_allclose(float(ref["mean"]), float(t["mean"]), atol=1e-6)
print("Checks passed")

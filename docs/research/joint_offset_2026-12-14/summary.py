from pathlib import Path
import sys

out = Path(__file__).resolve().parent
sys.path.insert(0, str(out.parent / "objective_appearance_dynamics_2026-12-14"))
from gate import A, primary, rows, write, np

data = rows(out / "trajectory.csv")
assert len(data) == 8 * 15 * 3
ref = {
    (r["model"], r["color"]): float(r["Q"])
    for r in rows(A / "metrics_per_model_color.csv")
    if r["seed"] == "0" and r["model"] in primary
}
w = np.vstack(
    [np.ones(15), np.random.default_rng(20261214).multinomial(15, [1 / 15] * 15, 10000)]
)


def estimate(x):
    return [float(x[0]), *np.quantile(x[1:], [0.025, 0.975])]


summary = []
changes = {}
pairs = []
for m in primary:
    v = {}
    r = dict(model=m)
    for arm in ("default", "redBlock", "offset"):
        rr = [t for t in data if t["model"] == m and t["arm"] == arm]
        episodes = [int(t["episode"]) for t in rr]
        if not v and m == primary[0]:
            ids = episodes
        assert episodes == ids and len(set(ids)) == 15
        obs, energy, err = [
            w @ np.array([float(t[k]) for t in rr]) for k in ("obs", "energy", "err")
        ]
        if arm == "redBlock":
            den = obs
        if arm == "offset":
            np.testing.assert_array_equal(obs, den)
        v[arm] = err / obs, energy / obs
        r[arm + "_Q"] = err[0] / obs[0]
        r[arm + "_energy"] = energy[0] / obs[0]
        if arm != "offset":
            np.testing.assert_allclose(r[arm + "_Q"], ref[m, arm], rtol=1e-5, atol=1e-6)
    changes[m] = v["offset"][0] - v["redBlock"][0]
    for key, change in [
        ("Q", changes[m]),
        ("energy", v["offset"][1] - v["redBlock"][1]),
    ]:
        r[key + "_change"], r[key + "_low"], r[key + "_high"] = estimate(change)
    r["percent_Q_change"] = 100 * changes[m][0] / v["redBlock"][0][0]
    summary.append(r)
for a, b in zip(primary[::2], primary[1::2]):
    x, l, h = estimate(changes[b] - changes[a])
    pairs.append(dict(pair=a + "->" + b, residual_minus_direct=x, low=l, high=h))
write(out / "summary.csv", summary)
write(out / "pairs.csv", pairs)

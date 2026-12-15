from pathlib import Path
import sys

out = Path(__file__).resolve().parent
sys.path.insert(0, str(out.parent / "objective_appearance_dynamics_2026-12-14"))
from gate import *

sys.path.insert(0, str(ROOT))
from scripts.probe_transition_subspaces import fit_ridge, predict_ridge

models = ["D5", "D7", "S7", "C5", "C7", "D4", "D6", "C4", "C6"]
F = B / "transition_geometry_followup/20261201_v2/full_h1"
W = Path.home() / "adajepa-visual-robustness/oracle_cache_20261214"
old = W.parent / "reports/mechanism_analysis_20261202_v1/cache"
pins = read(A / "provenance.json")["sha256"]
used = {}


def pin(p, h):
    assert sha(p) == h, p
    used[str(p)] = h


def get(m, c, i=0):
    p, k = cache(m, i, c)
    pin(p, pins[str(p)])
    with np.load(p) as f:
        return {
            s: f[k + s].astype(float)
            for s in [
                "z",
                "next_z",
                "observed_delta",
                "predicted_delta",
                "physical_state",
                "physical_delta",
                "episode",
                "transition",
                "actions",
            ]
        }


def sq(x):
    return (x * x).sum(-1)


def wrap(t):
    return np.arctan2(np.sin(t), np.cos(t))


def pose(t):
    return np.column_stack([t[:, :2], np.sin(t[:, 2]), np.cos(t[:, 2])])


def decode(z, fit):
    p = predict_ridge(z, fit)
    return np.column_stack([p[:, :2], np.arctan2(p[:, 2], p[:, 3])])


def errors(p, t):
    return sq(p[:, :2] - t[:, :2]), abs(np.degrees(wrap(p[:, 2] - t[:, 2])))


def stats(x):
    return x.reshape(15, -1).mean(1)


weights = (
    np.vstack(
        [
            np.ones(15),
            np.random.default_rng(20261214).multinomial(15, [1 / 15] * 15, 10000),
        ]
    )
    / 15
)


def mean(v):
    return weights @ stats(v)


def split(a, b):
    x = mean(sq(a))
    y = mean(sq(b))
    gap = mean(sq(b - a))
    r = np.sqrt(y / x)
    cos = mean((a * b).sum(-1)) / np.sqrt(x * y)
    magnitudes = np.sqrt(sq(a) * sq(b))
    assert magnitudes.min() > 1e-12
    individual = mean(2 * (1 - (a * b).sum(-1) / magnitudes))
    amp = (1 - r) ** 2
    direction = 2 * r * (1 - cos)
    np.testing.assert_allclose(amp + direction, gap / x, atol=1e-10)
    return dict(
        E_delta=gap / x,
        gap_energy=gap,
        ratio=r,
        amp=amp,
        direction=direction,
        unit_gap=2 * (1 - cos),
        aligned_cos=cos,
        individual_gap=individual,
    )


def run():
    meta = read(out / "action_provenance.json")["files"]
    historic = read(R / "subspace_geometry_followup_2026-12-02/subspace_manifest.json")
    starts = []
    episodes = []
    for j in range(15):
        p = F / "bank" / f"start_{j:03}.npz"
        pin(p, meta[str(p)])
        starts.append(np.load(p)["end"][:, 2:5].astype(float))
        episodes.append(read(p.with_suffix(".json"))["episode"])
    assert len(set(episodes)) == 15
    rows0 = []
    intervals = []
    boot = {}
    clusters = []
    for m in models:
        train = get(m, "train")
        val = [get(m, c) for c in ("default", "redBlock")]
        assert set(train["episode"]).isdisjoint(episodes)
        assert np.array_equal(val[0]["episode"], np.repeat(episodes, 18))
        for k in (
            "episode",
            "transition",
            "physical_state",
            "physical_delta",
            "actions",
        ):
            np.testing.assert_array_equal(val[0][k], val[1][k])
        r2 = sq(train["z"] - train["z"].mean(0)).mean()
        sf = fit_ridge(train["z"], pose(train["physical_state"]))
        df = fit_ridge(train["observed_delta"], train["physical_delta"])
        action = []
        for c, v in zip(("default", "redBlock"), val):
            y = []
            p = []
            for j in range(15):
                if m in ["D4", "D5", "D6"]:
                    f = W / f"{m}_{j}_{c}.npz"
                    pin(f, meta[str(f)])
                    with np.load(f) as a:
                        yy, pp = a["observed"], a["predicted"]
                elif m == "C4":
                    f = F / "raw" / f"C4_start_{j:03}_{c}.npz"
                    pin(f, meta[str(f)])
                    with np.load(f) as a:
                        yy, pp = a["observed"], a["predicted"]
                else:
                    f = old / f"{m}_h1_start_{j:03}_{c}.npz"
                    pin(f, historic["hashes"][str(f)])
                    with np.load(f) as a:
                        yy, pp = [a[k][:, :384] * np.sqrt(384) for k in ("y", "p")]
                y.append(yy)
                p.append(pp)
            y, p = np.array(y, float), np.array(p, float)
            assert y.shape == p.shape == (15, 32, 384)
            u = y - y.mean(1, keepdims=True)
            h = p - p.mean(1, keepdims=True)
            action.append(u)
            obs = v["observed_delta"]
            hat = v["predicted_delta"]
            metrics = dict(
                transition=mean(sq(obs)),
                prediction=mean(sq(hat - obs)),
                response=mean(sq(u)),
                response_error=mean(sq(h - u)),
            )
            for k in list(metrics):
                metrics[k + "_norm"] = metrics[k] / r2
            metrics.update(
                Q=metrics["prediction"] / metrics["transition"],
                response_NSE=metrics["response_error"] / metrics["response"],
                response_ratio=np.sqrt(mean(sq(h)) / metrics["response"]),
                start_NSE=weights @ (stats(sq(h - u)) / stats(sq(u))),
            )
            for name, code, truth in [
                ("state", v["z"], v["physical_state"]),
                ("endpoint", v["next_z"], v["physical_state"] + v["physical_delta"]),
                ("forecast", v["z"] + hat, v["physical_state"] + v["physical_delta"]),
            ]:
                xy, ang = errors(decode(code, sf), truth)
                metrics[name + "_px"] = np.sqrt(mean(xy))
                metrics[name + "_deg"] = mean(ang)
            for name, code in [("obs_delta", obs), ("pred_delta", hat)]:
                xy, ang = errors(predict_ridge(code, df), v["physical_delta"])
                metrics[name + "_px"] = np.sqrt(mean(xy))
                metrics[name + "_deg"] = mean(ang)
            # Center the decoded candidate endpoints within each start.
            truth = np.array(starts)
            center = lambda t: t - t.mean(1, keepdims=True)
            for name, code in [("obs_action", y), ("pred_action", p)]:
                z = decode(code.reshape(-1, 384), sf).reshape(15, 32, 3)
                metrics[name + "_block_NSE"] = mean(
                    sq(center(z[:, :, :2]) - center(truth[:, :, :2]))
                ) / mean(sq(center(truth[:, :, :2])))
                angle = lambda t: wrap(t[:, :, 2] - t[:, 0:1, 2])
                metrics[name + "_rotation_deg"] = mean(
                    abs(np.degrees(wrap(angle(z) - angle(truth))))[:, 1:]
                )
            if c == "redBlock":
                for prefix, vectors in [
                    ("temporal", [a["observed_delta"] for a in val]),
                    ("action", action),
                ]:
                    for k, data in split(*vectors).items():
                        metrics[prefix + "_" + k] = data / (
                            r2 if k == "gap_energy" else 1
                        )
            if m in ("D7", "C7", "S7"):
                ref = next(
                    t
                    for t in rows(R / "action_relative_response_2026-12-04/summary.csv")
                    if (t["model"], t["color"], t["method"], t["metric"])
                    == (m, c, "candidate_centered", "response_nse")
                )
                np.testing.assert_allclose(
                    metrics["start_NSE"][0], float(ref["mean"]), rtol=1e-6
                )
            if m != "S7":
                ref = next(
                    t
                    for t in rows(L / "state_temporal.csv")
                    if t["model"] == m and t["color"] == c
                )
                np.testing.assert_allclose(
                    metrics["state_px"][0], float(ref["block_readout_rmse"]), rtol=1e-4
                )
            boot[m, c] = metrics
            rows0.append(
                dict(
                    model=m,
                    color=c,
                    train_variance=r2,
                    **{k: b[0] for k, b in metrics.items()},
                )
            )
            for k, b in metrics.items():
                l, h = np.quantile(b[1:], [0.025, 0.975])
                intervals.append(
                    dict(model=m, color=c, metric=k, value=b[0], lo=l, hi=h)
                )
            print(
                m,
                c,
                *[
                    round(metrics[k][0], 4)
                    for k in (
                        "transition_norm",
                        "prediction_norm",
                        "response_norm",
                        "response_NSE",
                        "state_px",
                        "state_deg",
                    )
                ],
                flush=True,
            )
    decomposed = []
    for a, b in [("D4", "D5"), ("D6", "D7"), ("C4", "C5"), ("C6", "C7")]:
        for prefix in ("temporal_", "action_"):

            def term(k):
                return [boot[t, "redBlock"][prefix + k] for t in (a, b)]

            r, s = term("ratio")
            u, v = term("unit_gap")
            x, y = term("E_delta")
            amplitude = (1 - s) ** 2 - (1 - r) ** 2 + (s - r) * (u + v) / 2
            alignment = (v - u) * (r + s) / 2
            np.testing.assert_allclose(amplitude + alignment, y - x, atol=1e-10)
            for k, value in [
                ("net", y - x),
                ("amplitude", amplitude),
                ("alignment", alignment),
            ]:
                lo, hi = np.quantile(value[1:], [0.025, 0.975])
                decomposed.append(
                    dict(
                        pair=a + "->" + b,
                        cohort=prefix[:-1],
                        component=k,
                        value=value[0],
                        lo=lo,
                        hi=hi,
                    )
                )
        for c in ("default", "redBlock"):
            for k, s in boot[a, c].items():
                diff = boot[b, c][k] - s
                l, h = np.quantile(diff[1:], [0.025, 0.975])
                clusters.append(
                    dict(
                        model=a + "->" + b, color=c, metric=k, value=diff[0], lo=l, hi=h
                    )
                )
    keys = dict.fromkeys(k for r in rows0 for k in r)
    write(out / "diagnostics.csv", [keys | r for r in rows0])
    write(out / "intervals.csv", intervals)
    write(out / "effects.csv", clusters)
    write(out / "decomposition.csv", decomposed)
    save(out / "diagnostic_sources.json", used)


if __name__ == "__main__":
    run()

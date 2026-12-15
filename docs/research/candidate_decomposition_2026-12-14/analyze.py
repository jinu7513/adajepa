from pathlib import Path
import sys, numpy as np

P = Path(__file__).resolve().parent
sys.path.insert(0, str(P.parent / "objective_appearance_dynamics_2026-12-14"))
from gate import B, rows, read, write, sha, save

F = B / "matched_fresh_predictor_20261206"
pins = {}


def pin(path):
    if str(path) not in pins:
        pins[str(path)] = sha(path)
    return pins[str(path)]


def center(x):
    return x - x.mean(axis=0)


def wrap(x):
    return np.arctan2(np.sin(x), np.cos(x))


def en(x):
    return np.sum(x * x, axis=-1).mean()


def dec(p, y):
    a, b = center(p), center(y)
    t, u, v = en(p - y), en((p - y).mean(0)), en(a - b)
    np.testing.assert_allclose(t, u + v, rtol=1e-10, atol=1e-13)
    return dict(
        total=t,
        common=u,
        response=v,
        actual=en(b),
        pred=en(a),
        dot=(a * b).sum(1).mean(),
    )


def cost(p, g):
    d = (p - g) ** 2
    return d[:, :384].mean(1) + d[:, 384:].mean(1)


def rank(c, truth, pc):
    sel = c == c.min()
    i, j = np.triu_indices(len(c), 1)
    valid = truth[i] != truth[j]
    signs = np.sign(c[i] - c[j]) * np.sign(truth[i] - truth[j])
    return dict(
        regret=(truth[sel].mean() - truth.min()) / np.ptp(truth),
        disagree=(1 - signs[valid].mean()) / 2,
        **{k: v[sel].mean() - v.min() for k, v in pc.items()},
    )


def pref(k, r):
    return {k + "_" + a: b for a, b in r.items()}


def physical(s, g):
    agent = ((s[:, :2] - g[:2]) ** 2).sum(1) / 400
    pos = ((s[:, 2:4] - g[2:4]) ** 2).sum(1) / 400
    ang = (wrap(s[:, 4] - g[4]) / (np.pi / 9)) ** 2
    return dict(pose=agent + pos + ang, block=pos + ang, pos=pos, ang=ang, agent=agent)


def decoded(d, s, g):
    angle = np.arctan2(d[:, 4], d[:, 5])
    i, j = np.triu_indices(len(s), 1)
    err = wrap(angle - s[:, 4])
    return dict(
        position2=en(center(d[:, 2:4] - s[:, 2:4])),
        angle2=np.mean(np.rad2deg(wrap(err[i] - err[j])) ** 2),
    )


def score(p, y, g, s, gs, d, obs):
    true = cost(y, g)
    pc = physical(s, gs)
    assert np.ptp(true) > 0
    z = dec(p[:, :384], y[:, :384])
    z.update(pref("prop", dec(p[:, 384:], y[:, 384:])))
    z.update(decoded(d, s, gs), **pref("observed", decoded(obs, s, gs)))
    z.update(
        block_energy=en(center(s[:, 2:4])),
        angle_spread=np.mean(np.rad2deg(wrap(s[:, None, 4] - s[None, :, 4])) ** 2),
    )
    # Hybrid predictions holding the centroid or centered responses fixed.
    u = center(p) + y.mean(0)
    v = center(y) + p.mean(0)
    for k, h in [
        ("base", p),
        ("fix_mean", u),
        ("fix_response", v),
        ("fix_visual_response", np.c_[v[:, :384], p[:, 384:]]),
        ("fix_proprio_response", np.c_[p[:, :384], v[:, 384:]]),
        ("oracle", y),
    ]:
        c = cost(h, g)
        z.update(pref(k, rank(c, true, pc)))
        z[k + "_selected"] = int(c.argmin())
        z[k + "_ties"] = int((c == c.min()).sum())
    assert z["oracle_regret"] == 0
    return z


def run():
    records = []
    curve = []
    ref = {}
    for m in ["S7", "C7"]:
        probe = F / "cache" / f"{m}_physical_probe.npz"
        pin(probe)
        pr = dict(np.load(probe))
        for i in range(3):
            for mode in ["direct", "residual"]:
                home = F / "fits" / f"{m}_{mode}_seed{i}_n8192"
                info = read(home / "complete.json")
                assert (
                    info["state"] == "complete"
                    and pin(home / "predictor_step10000.pt")
                    == info["checkpoint_sha256"]
                )
                key = info["initial_predictor_hash"], info["schedule_digest"]
                if mode == "direct":
                    match = key
                assert match == key
                folder = home / "candidate_predictions"
                for step in [0, 100, 300, 1000, 3000, 10000]:
                    path = folder / f"metrics_step{step}.json"
                    pin(path)
                    for t in read(path):
                        _, h, _, j, c = Path(t["cache"]).stem.split("_")
                        ident = dict(
                            model=m,
                            mode=mode,
                            seed=i,
                            h=int(h[1]),
                            color=c,
                            start=int(j),
                        )
                        if h == "h1":
                            curve.append(
                                dict(
                                    **ident,
                                    step=step,
                                    err=t["response_error_energy"],
                                    actual=t["observed_response_energy"],
                                    pred=t["predicted_response_energy"],
                                )
                            )
                        if step != 10000:
                            continue
                        path = F / "candidate_cache" / t["cache"]
                        pin(path)
                        a = dict(np.load(path))
                        src = (
                            B
                            / f"transition_geometry_followup/20261201_v2/full_{h}/bank/start_{j}.npz"
                        )
                        assert pin(src) == str(a["bank_sha256"])
                        assert np.ptp(a["z"][:, :, :394], axis=0).max() == 0
                        key = h, j
                        vals = [a[k] for k in ["end", "goal_state"]]
                        if key not in ref:
                            ref[key] = vals
                        for x, b in zip(vals, ref[key]):
                            np.testing.assert_array_equal(x, b)
                        path = folder / f"step10000_{t['cache']}"
                        pin(path)
                        b = dict(np.load(path))
                        p, y, g, s, gs = [
                            x.astype(float)
                            for x in (b["predicted"], a["y"], a["goal"], *vals)
                        ]
                        np.testing.assert_allclose(
                            cost(p, g), b["native_cost"], rtol=2e-6
                        )
                        np.testing.assert_allclose(
                            physical(s, gs)["pose"],
                            b["physical_cost"],
                            rtol=1e-5,
                            atol=1e-5,
                        )
                        for x, k in [(p, "predicted"), (y, "observed")]:
                            np.testing.assert_allclose(
                                (x[:, :384] - pr["mean"]) / pr["scale"] @ pr["coef"]
                                + pr["bias"],
                                b["decoded_" + k],
                                atol=1e-6,
                            )
                        sl = slice(int(h == "h3"), None)
                        if h == "h3":
                            np.testing.assert_allclose(s[0, :5], gs[:5], atol=0.0001)
                        r = score(
                            p[sl],
                            y[sl],
                            g,
                            s[sl],
                            gs,
                            b["decoded_predicted"][sl],
                            b["decoded_observed"][sl],
                        )
                        other = "residual" if mode == "direct" else "direct"
                        path = (
                            F
                            / "fits"
                            / f"{m}_{other}_seed{i}_n8192"
                            / "candidate_predictions"
                            / path.name
                        )
                        with np.load(path) as twin:
                            swap = p[sl].mean(0) + center(
                                twin["predicted"][sl].astype(float)
                            )
                        truth = cost(y[sl], g)
                        r.update(
                            pref(
                                "swap_response",
                                rank(cost(swap, g), truth, physical(s[sl], gs)),
                            )
                        )
                        r["cost_gap_nse"] = np.mean(
                            center(cost(p[sl], g) - truth) ** 2
                        ) / np.mean(center(truth) ** 2)
                        if h == "h1":
                            np.testing.assert_allclose(
                                r["response"] * 32,
                                t["response_error_energy"],
                                rtol=2e-6,
                            )
                        for k in list(r):
                            if k.endswith("_selected"):
                                r[k] += sl.start
                        assert r["base_selected"] == t["selected"]
                        np.testing.assert_allclose(
                            r["base_pose"], t["physical_regret"], atol=0.0001
                        )
                        records.append(dict(**ident, **r))
                print(m, i, mode, flush=True)
    assert len(records) == 720 and len(curve) == 2160
    write(P / "starts.csv", records)
    write(P / "steps.csv", curve)
    save(P / "sources.json", pins)


if __name__ == "__main__":
    run()

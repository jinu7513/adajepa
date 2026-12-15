from common import *

known = {}
pins = {}


def pin(p, ref=None):
    if str(p) not in pins:
        pins[str(p)] = sha(p)
    v = pins[str(p)]
    for r in [ref, known.get(str(p))]:
        if r:
            assert v == r, p
    return v


for p in [
    A / "sources.json",
    A / "temporal_sources.json",
    A / "joint_inputs.json",
    C / "sources.json",
]:
    pin(p)
    known.update(load(p))
src = W / "fresh_training_curves_20261214.csv"
pin(src)
base = {
    (t["model"], t["mode"], int(t["init"]), int(t["step"]), t["color"]): t
    for t in rows(src)
}
assert len(base) == 216
protocol = load(F / "protocol.json")
pin(F / "runner.py", load(D / "protocol.json")["runner"])
pin(F / "protocol.json", load(D / "protocol.json")["source_protocol"])
assert protocol["reference"] == load(D / "protocol.json")["reference"]
pin(Path(protocol["reference"]["path"]), protocol["reference"]["sha256"])
ids = {}
aux = {}
schedule = set()
initial = {}
out = []
eps = {}
enc = {}
for h, j in itertools.product([1, 3], range(15)):
    p = bank(h, j)
    meta = load(p.with_suffix(".json"))
    pin(p, meta["bank_sha256"])
    assert load(p.parent / "contract.json")["version"] == "live-shape-color-v2"
    assert eps.setdefault(j, meta["episode"]) == meta["episode"]
    with np.load(p) as b:
        assert len(np.unique(b["actions"], axis=0)) == 32
        assert np.ptp(b["full_start"], axis=0).max() == 0
        ids[h, j] = (b["end"], b["goal_state"])
assert len(set(eps.values())) == 15
for m in models:
    f = root(m)
    cp = load(f / "protocol.json")["encoders"][m]
    enc[m] = cp["path"]
    pin(Path(cp["path"]), cp["sha256"])
    pin(f / "cache/nested_rows.json", sha(F / "cache/nested_rows.json"))
    for split, cs in [("train", ["default", "blue", "green"]), ("val", colors)]:
        for c in cs:
            path = f / "cache" / f"{m}_{split}_{c}.npz"
            pin(path, load(f / "cache/manifest.json")["files"][str(path)])
            with np.load(path) as a:
                z = a["z"]
                assert z.shape == ((8192 if split == "train" else 1024), 4, 404)
                for k, x in [
                    ("aux", z[:, :, 384:]),
                    ("actions", a["actions"]),
                    ("states", a["states"]),
                    ("pairs", a["pairs"]),
                ]:
                    np.testing.assert_array_equal(aux.setdefault((split, k), x), x)
    for h, j, c in itertools.product([1, 3], range(15), colors):
        p = f / "candidate_cache" / name(m, h, j, c)
        pin(p)
        with np.load(p) as x:
            assert str(x["bank_sha256"]) == pin(bank(h, j))
            assert np.ptp(x["z"][:, :, :394], axis=0).max() == 0
            for a, b in zip((x["end"], x["goal_state"]), ids[h, j]):
                np.testing.assert_array_equal(a, b)
            for k, v in [
                ("aux", x["z"][:, :, 384:]),
                ("actions", x["action_embeddings"]),
                ("target", x["y"][:, 384:]),
                ("goal", x["goal"][384:]),
            ]:
                np.testing.assert_array_equal(aux.setdefault((h, j, k), v), v)
    for mode, i in itertools.product(modes, range(3)):
        d = home(m, mode, i)
        mark = load(d / "complete.json")
        assert mark["state"] == "complete" and mark["steps"] == 10000
        schedule.add(mark["schedule_digest"])
        assert (
            initial.setdefault(i, mark["initial_predictor_hash"])
            == mark["initial_predictor_hash"]
        )
        pin(d / "metrics.json")
        metrics = load(d / "metrics.json")
        for step in steps:
            pin(
                d / f"predictor_step{step}.pt",
                mark["checkpoint_sha256"] if step == 10000 else None,
            )
            folder = d / "candidate_predictions"
            file = folder / f"metrics_step{step}.json"
            pin(file)
            old = load(file)
            for c in colors:
                ref = base[m, mode, i, step, c]
                q = next(
                    t["visual_over_copy"]
                    for t in metrics
                    if t["step"] == step and t["color"] == c
                )
                for h in (1, 3):
                    en = np.zeros(3)
                    for j in range(15):
                        n = name(m, h, j, c)
                        file = folder / f"step{step}_{n}"
                        pin(file)
                        with (
                            np.load(f / "candidate_cache" / n) as a,
                            np.load(file) as b,
                        ):
                            y = a["y"].astype(float)
                            p = b["predicted"].astype(float)
                            assert p.shape == y.shape == (32, 394)
                            cost = (p - a["goal"]) ** 2
                            np.testing.assert_allclose(
                                cost[:, :384].mean(1) + cost[:, 384:].mean(1),
                                b["native_cost"],
                                rtol=3e-6,
                            )
                            u, v = center(p[:, :384]), center(y[:, :384])
                            en += [sq(v).sum(), sq(u).sum(), sq(u - v).sum()]
                            rec = next(t for t in old if t["cache"] == n)
                            assert rec["selected"] == np.argmin(
                                b["native_cost"][int(h == 3) :]
                            ) + int(h == 3)
                    if h == 1:
                        r, t, e = en
                        z = dict(Q=q, response_NSE=e / r, gain=np.sqrt(t / r))
                        for k, v in z.items():
                            assert abs(v - float(ref[k])) < 2e-6, (m, k, v, ref)
                        out.append(
                            dict(model=m, mode=mode, init=i, step=step, color=c, **z)
                        )
assert len(schedule) == 1 and len(set(initial.values())) == 3
for m, s, expected in [
    ("D7", 100, [1.074, 0.967, 0.126]),
    ("D7", 10000, [2.43, 1.680, 1.167]),
    ("S7", 10000, [0.2125, 0.479, 0.6789]),
    ("C7", 10000, [0.0979, 0.474, 0.755]),
]:
    v = [
        t
        for t in out
        if (t["model"], t["step"], t["mode"], t["color"])
        == (m, s, "residual", "redBlock")
    ]
    a = [np.mean([t[k] for t in v]) for k in ["Q", "response_NSE", "gain"]]
    print(m, s, a)
    np.testing.assert_allclose(a, expected, rtol=0, atol=0.00051)
write(P / "reproduced.csv", out)
save(
    P / "manifest.json",
    dict(
        head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        encoders=enc,
        initial=initial,
        schedule=list(schedule),
        episodes=eps,
        missing=[],
        files=pins,
    ),
)

from gate import *
from metrics import *
import gzip, subprocess, platform, scipy, time

start = time.time()
pins = {}


def pin(p, expected=None):
    if str(p) not in pins:
        pins[str(p)] = sha(p)
    if expected:
        assert pins[str(p)] == expected, p
    return pins[str(p)]


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def traces(split):
    ref = []
    ids = []
    for p in sorted((B / "C7/contact_diagnostics/replays").glob(split + "_*.npz")):
        pin(p, read(T / "protocol.json")["replay_hash"][p.name])
        f = np.load(p)
        s = f["states"]
        a = f["actions"]
        ep = int(f["episode"])
        for t in range(2, 20):
            j = 5 * t
            u = s[j].astype("f")
            v = s[j + 5].astype("f")
            h = v[4] - u[4]
            act = (
                (a[j : j + 5].astype("f") - np.array([-0.0087, 0.0068], "f"))
                / np.array([0.2019, 0.2002], "f")
            ).ravel()
            ref.append(
                dict(
                    episode=ep,
                    transition=t,
                    physical_state=u[2:5],
                    physical_delta=np.r_[
                        v[2:4] - u[2:4], np.arctan2(np.sin(h), np.cos(h))
                    ],
                    actions=act,
                )
            )
            ids.append(
                dict(
                    episode=ep,
                    transition=t,
                    frame=int(f["start"]) + j,
                    start_hash=digest(s[j]),
                    end_hash=digest(s[j + 5]),
                    action_hash=digest(a[j : j + 5]),
                    history_hash=digest(s[j - 10 : j + 1 : 5]) + digest(a[j - 10 : j]),
                )
            )
    return {k: np.array([r[k] for r in ref]) for k in ref[0]}, ids


train, _ = traces("train")
val, ids = traces("val")
assert len(set(val["episode"])) == 15 and len(set(train["episode"])) == 48
orig = read(L / "manifest.json")["files"]
orig.update(read(D / "manifest.json")["models"]["S7"]["feature_sources"])
run = read(W / "run.json")
orig.update(run["files"])


def load(m, i, c):
    p, pre = cache(m, i, c)
    pin(p, orig[str(p)])
    ref = train if c == "train" else val
    with np.load(p) as f:
        data = {
            k: f[pre + k]
            for k in [*ref, "z", "next_z", "observed_delta", "predicted_delta"]
        }
    verify(data, ref)
    return [
        data[k].astype(float)
        for k in ("z", "observed_delta", "predicted_delta", "next_z")
    ]


def union(data):
    keys = dict.fromkeys(k for row in data for k in row)
    return [keys | row for row in data]


def ci(x):
    return np.quantile(x[1:], [0.025, 0.975]) if len(x) > 1 else ("", "")


table = []
clusters = []
intervals = []
eff = []
boot = {}
decom = []
maxdiff = 0


def compute(m, i, w):
    global maxdiff
    base = folder(m, i)
    cp = base / "checkpoints/model_5.pth"
    pin(base / "hydra.yaml")
    mark = (
        base / "complete.json"
        if i
        else (G / "manifest.json" if m == "S7" else T / m / "complete.json")
    )
    pin(mark)
    expected = (
        read(mark)["checkpoints"]["5"]["sha256"]
        if i
        else (
            read(mark)["checkpoints"][m]["sha256"]
            if m == "S7"
            else read(mark)["checkpoint_sha256"]
        )
    )
    pin(cp, expected)
    tr = load(m, i, "train")[0]
    r = train_radius("train", "default", tr, train["episode"], val["episode"])
    allc = {c: load(m, i, c) for c in colors}
    x, d0, p0, y = allc["default"]
    small = r * r < EPS
    assert small == (m in ("C1", "D1"))
    for n in (3, 4):
        a, s, t = decomp(np.array([arr[0] for arr in list(allc.values())[:n]]))
        decom.append(
            dict(
                model=m,
                seed=i,
                colors=n,
                V_app=a,
                V_state=s,
                V_total=t,
                train_radius=r,
                app_norm=None if small else a / r**2,
                state_norm=None if small else s / r**2,
                total_norm=None if small else t / r**2,
            )
        )
    for c, (z, d, p, nxt) in allc.items():
        pth, _ = cache(m, i, c)
        for row in ids:
            w.writerow([m, i, c, pins[str(pth)], 1, "OFF", *row.values()])
        diff = abs((d - d0) - ((nxt - y) - (z - x))).max()
        assert diff < 2e-6
        maxdiff = max(diff, maxdiff)
        idn = dict(model=m, seed=i, color=c)
        row = dict(
            **idn,
            regime=m[0],
            mask=int(m[1]),
            cohort="exact_pose_T_H1",
            trajectories=15,
            windows=270,
            train_radius=r,
            state_variance=radius2(z),
            transition_energy=sq(d).mean(),
            error_energy=sq(p - d).mean(),
            mse=sq(p - d).mean() / 384,
            Q_num=sq(p - d).sum(),
            Q_den=sq(d).sum(),
            E_delta_num=sq(d - d0).sum(),
            E_delta_den=sq(d0).sum(),
            E_pred_num=sq(p - p0).sum(),
            E_pred_den=sq(p0).sum(),
            collapsed=small,
        )
        assert (row["transition_energy"] < EPS) == small
        if not i and m != "S7" and c in ("default", "redBlock"):
            old = next(
                t
                for t in rows(L / "state_temporal.csv")
                if t["model"] == m and t["color"] == c
            )
            for k in ("transition_energy", "state_variance"):
                np.testing.assert_allclose(row[k], float(old[k]), rtol=1e-8)
            if not small:
                np.testing.assert_allclose(
                    row["Q_num"] / row["Q_den"], float(old["Q"]), rtol=1e-8
                )
        if not small:
            row["transition_over_train_var"] = row["transition_energy"] / r**2
            b, raw = measure((x, d0, p0), (z, d, p), r, c != "default")
            if c == "default":
                for k, val0 in dict(
                    spearman=1.0, slope=1.0, knn5=1.0, cov_fro=0.0
                ).items():
                    b[k] = np.full(301 if k != "cov_fro" else 1, val0)
            if c == "default":
                default = b["Q"]
            b["Q_gap"] = b["Q"] - default
            if min(default) > EPS:
                row["Q_ratio"] = b["Q"][0] / default[0]
            for k, v in b.items():
                row[k] = v[0]
                if len(v) > 1:
                    lo, hi = ci(v)
                    intervals.append(
                        dict(
                            **idn,
                            metric=k,
                            estimate=v[0],
                            low=lo,
                            high=hi,
                            draws=len(v) - 1,
                        )
                    )
            for k, v in raw.items():
                if "cos" in k:
                    row[k + "_valid"] = np.isfinite(v).sum()
            if not i:
                boot[m, c] = b
        else:
            raw = dict(
                obs=sq(d),
                err=sq(p - d),
                delta_error=sq(d - d0),
                obs_default=sq(d0),
                state_sq=sq(z - x),
            )
        for j, e in enumerate(val["episode"][::18]):
            sl = slice(j * 18, j * 18 + 18)
            clusters.append(
                dict(
                    **idn,
                    episode=e,
                    windows=18,
                    train_radius=r,
                    **{k: np.nanmean(v[sl]) for k, v in raw.items()},
                )
            )
        table.append(row)
    print(
        m,
        i,
        [
            (c, round(table[-4 + j].get("Q", float("nan")), 4))
            for j, c in enumerate(colors)
        ],
        flush=True,
    )


def effects():
    for aux in (4, 6, 2):
        for c in colors:
            for metric in (
                "d_state",
                "centroid",
                "E_delta",
                "E_pred",
                "obs_cos",
                "pred_cos",
                "cross_pred_cos",
                "Q",
                "Q_gap",
                "err_normalized",
                "spearman",
                "knn5",
            ):

                def pair(g):
                    return [boot[g + str(k), c][metric] for k in (aux, aux + 1)]

                a, b = pair("D")
                u, v = pair("C")
                did = (v - u) - (b - a)
                for g, x, y in [("D", a, b), ("C", u, v)]:
                    lo, hi = ci(y - x)
                    l, h = ci(did)
                    eff.append(
                        dict(
                            pair=f"{g}{aux}->{g}{aux + 1}",
                            color=c,
                            metric=metric,
                            better="higher"
                            if metric.endswith("cos") or metric in ("spearman", "knn5")
                            else "lower",
                            before=x[0],
                            after=y[0],
                            difference=y[0] - x[0],
                            low=lo,
                            high=hi,
                            DiD_C_minus_D=did[0],
                            did_low=l,
                            did_high=h,
                            trajectories=15,
                            N=270,
                            draws=len(x) - 1,
                        )
                    )


def modifiers():
    data = []
    for c in colors:
        for k in ("d_state", "E_delta", "Q", "err_normalized"):
            for g in ("D", "C"):

                def residual(a):
                    return boot[g + str(a + 1), c][k] - boot[g + str(a), c][k]

                for a, name in [
                    (4, "Inverse given SIGReg"),
                    (2, "SIGReg given Inverse"),
                ]:
                    change = residual(6) - residual(a)
                    lo, hi = ci(change)
                    data.append(
                        dict(
                            color=c,
                            metric=k,
                            regime=g,
                            modifier=name,
                            change_in_residual_effect=change[0],
                            low=lo,
                            high=hi,
                        )
                    )
    write(A / "modifiers.csv", data)


def fresh(legacy=False):
    root = B / "matched_fresh_predictor_20261206"
    data = []
    ref = None
    if legacy:
        root = B / "frozen_predictor_2x2_20261202"
    manifest = root / ("cache_manifest.json" if legacy else "cache/manifest.json")
    pin(manifest)
    for m in ("C7", "C6" if legacy else "S7"):
        for c in ("default", "redBlock"):
            f = root / "cache" / f"{m}_val_{c}.npz"
            pin(f, None if legacy else read(manifest)["files"][str(f)])
            a = np.load(f)
            if ref is None:
                ref = {k: a[k] for k in ("pairs", "actions", "states")}
            verify_fresh = {k: np.array_equal(a[k], v) for k, v in ref.items()}
            assert all(verify_fresh.values())
            for i in range(3):
                for pred in ("direct", "residual"):
                    home = (
                        root
                        / "fits"
                        / (f"{m}_{pred}_seed{i}" + ("" if legacy else "_n8192"))
                    )
                    pin(home / "complete.json")
                    assert read(home / "complete.json")["state"] == "complete"
                    p = home / "metrics.json"
                    pin(p)
                    v = next(
                        v for v in read(p) if v["step"] == 10000 and v["color"] == c
                    )
                    data.append(
                        dict(
                            encoder=m,
                            color=c,
                            init=i,
                            predictor=pred,
                            Q=v["visual_over_copy"],
                            block_rmse=v["block_xy_rmse_px"],
                            windows=v["windows"],
                        )
                    )
    write(A / ("legacy_fresh.csv" if legacy else "fresh.csv"), data)


if __name__ == "__main__":
    fresh()
    fresh(True)
    with gzip.open(A / "window_ids.csv.gz", "wt") as f:
        w = csv.writer(f)
        w.writerow(["model", "seed", "color", "cache_hash", "H", "adaptation", *ids[0]])
        for m, i in models:
            compute(m, i, w)
    effects()
    modifiers()
    for name, data in [
        ("metrics_per_model_color", table),
        ("per_trajectory_metrics", clusters),
        ("paired_residual_effects", eff),
        ("intervals", intervals),
        ("variance", decom),
    ]:
        write(A / (name + ".csv"), union(data))
    for p in [
        B / "matched_fresh_predictor_20261206/runner.py",
        ROOT / "scripts/frozen_predictor_study.py",
        A / "run.sh",
        G / "geometry_pairs.csv",
        D / "prediction_agreement.csv",
        D / "appearance_delta_agreement.csv",
        L / "state_temporal.csv",
        L / "deployment.csv",
        L / "action_supplement.csv",
        T / "protocol.json",
        L / "manifest.json",
        D / "manifest.json",
        ROOT / "plan.py",
        ROOT / "models/visual_world_model.py",
        ROOT / "datasets/pusht_dset.py",
        ROOT / "datasets/img_transforms.py",
        ROOT / "scripts/robustness_suite/analyse.py",
        ROOT / "scripts/probe_transition_subspaces.py",
        ROOT / "scripts/transition_geometry/remeasure.py",
        *A.glob("*.py"),
    ]:
        pin(p)

    def git(p):
        return subprocess.check_output(
            ["git", "-C", str(p), "rev-parse", "HEAD"], text=True
        ).strip()

    save(
        A / "provenance.json",
        dict(
            head=git(A),
            native_head=git(ROOT),
            sha256=pins,
            run=run,
            colors=colors,
            bootstrap_seed=20261214,
            train_ids=train["episode"][::18].tolist(),
            val_ids=val["episode"][::18].tolist(),
            python=platform.python_version(),
            numpy=np.__version__,
            scipy=scipy.__version__,
            host=platform.node(),
            audit_seconds=time.time() - start,
            commands=(A / "run.sh").read_text(),
        ),
    )
    save(
        A / "validation.json",
        dict(
            reference="PASS controls.json, all noncollapsed D/C 270-window reference Q",
            physical="PASS replay hashes, endpoints, IDs, actions, 100 validation cells and 25 TRAIN caches",
            finite="PASS 384D",
            delta_identity="PASS",
            max_absolute_delta_error=maxdiff,
            collapsed="SKIP ratios for D1 and C1, raw checks PASS",
            fresh="PASS matching states/actions/IDs",
            parity="PASS first episode, all 34 original validation caches",
            red_fit="PASS train/default disjoint",
            deployment="SKIP new deployment outside scope",
        ),
    )

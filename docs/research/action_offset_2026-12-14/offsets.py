import sys
from pathlib import Path

P = Path(__file__).resolve().parent
sys.path.insert(0, str(P.parent / "candidate_decomposition_2026-12-14"))
from analyze import (
    np,
    B,
    F,
    sha,
    save,
    read,
    rows,
    write,
    center,
    en,
    dec,
    cost,
    physical,
    rank,
)

W = Path.home() / "adajepa-visual-robustness/action_offset_cache14"
D = W / "fresh"
pins = {}


def check(p, ref=None):
    if str(p) not in pins:
        pins[str(p)] = sha(p)
    if ref is not None:
        assert pins[str(p)] == ref


def data(m, i, mode, h, j, c):
    path = W / f"{m}_{i if mode == 'joint' else 0}.npz"
    check(path, read(W / "files.json")[str(path)])
    with np.load(path) as f:
        gs = f[f"state{j}"]
        if mode == "joint":
            x, y, p = f[f"{h}_{j}_{c}"]
            goals = f[f"goal{j}_{c}"]
        else:
            goals = f[f"fresh{j}_{c}"]
            root = F if m != "D7" else D
            color = ["default", "redBlock"][c]
            name = f"{m}_h{h}_start_{j:03}_{color}.npz"
            a = root / "candidate_cache" / name
            b = (
                root
                / "fits"
                / f"{m}_{mode}_seed{i}_n8192/candidate_predictions"
                / f"step10000_{name}"
            )
            check(a)
            check(b)
            with np.load(a) as ca, np.load(b) as cb:
                x, y, p = ca["z"][:, 2, :394], ca["y"], cb["predicted"]
                np.testing.assert_allclose(goals[0], ca["goal"], atol=0.002)
                goals[0] = ca["goal"]
                assert str(ca["bank_sha256"]) == sha_bank[h, j]
    return [v.astype(float) for v in (x, y, p, goals, gs)]


sha_bank = {}
ends = {}


def banks():
    for h in (1, 3):
        for j in range(15):
            p = (
                B
                / f"transition_geometry_followup/20261201_v2/full_h{h}/bank/start_{j:03}.npz"
            )
            check(p, read(p.with_suffix(".json"))["bank_sha256"])
            sha_bank[h, j] = pins[str(p)]
            with np.load(p) as a:
                ends[h, j] = a["end"].astype(float)


def measure(x, y, p, v):
    a = (y[1] - x[1]) - (y[0] - x[0])
    b = (p[1] - x[1]) - (p[0] - x[0])
    q = dec(b, a)
    q.update(
        common_actual=en(a.mean(0)),
        common_pred=en(b.mean(0)),
        overall_actual=en(a),
        red_energy=en(center(y[1])),
        red_error=en(center(p[1] - y[1])),
        transfer_error=en(center(p[0] - y[1])),
        radius2=v,
    )
    np.testing.assert_allclose(center(a), center(y[1] - y[0]), atol=1e-12)
    np.testing.assert_allclose(q["overall_actual"], q["common_actual"] + q["actual"])
    return q


def boot():
    return (
        np.vstack(
            [
                np.ones(15),
                np.random.default_rng(20261214).multinomial(
                    15, np.ones(15) / 15, 10000
                ),
            ]
        )
        / 15
    )


def report(v):
    a, p, e = v["actual"], v["pred"], v["response"]
    return dict(
        A=a / v["radius2"],
        P=p / v["radius2"],
        E=e / v["radius2"],
        rawA=a,
        rawP=p,
        rawE=e,
        NSE=e / a,
        skill=1 - e / a,
        gain=np.sqrt(p / a),
        cos=v["dot"] / np.sqrt(a * p),
        perm=1 + p / a,
        zero=np.ones_like(a),
        common_A=v["common_actual"] / v["radius2"],
        common_E=v["common"] / v["radius2"],
        common_NSE=v["common"] / v["common_actual"],
        total_NSE=v["total"] / v["overall_actual"],
        total_E=v["total"] / v["radius2"],
        share=a / v["overall_actual"],
        relative=a / v["red_energy"],
        redNSE=v["red_error"] / v["red_energy"],
        transferNSE=v["transfer_error"] / v["red_energy"],
        red_minus_transfer=(v["red_error"] - v["transfer_error"]) / v["red_energy"],
    )


def summary(ident, metrics):
    for k, z in metrics.items():
        t = z.mean(0)
        lo, hi = np.quantile(t[1:], [0.025, 0.975])
        yield dict(
            **ident,
            metric=k,
            value=t[0],
            lo=lo,
            hi=hi,
            seed0=z[0, 0],
            seed1=z[1, 0],
            seed2=z[2, 0],
        )


if __name__ == "__main__":
    banks()
    w = boot()
    out = []
    rec = []
    for m in ["S7", "C7", "D7"]:
        for mode in ["joint", "direct", "residual"]:
            if (
                mode != "joint"
                and m == "D7"
                and not (D / "fits/D7_residual_seed2_n8192/complete.json").exists()
            ):
                continue
            for h in (1, 3):
                ident = dict(model=m, mode=mode, h=h)
                values = []
                for i in range(3):
                    if not (W / f"{m}_{i if mode == 'joint' else 0}.npz").exists():
                        break
                    path = (
                        W.parent
                        / f"similarity_cache_20261214/{m}_{i if mode == 'joint' else 0}.npz"
                    )
                    check(
                        path,
                        read(P.parent / "similarity_audit_2026-12-14/prepared.json")[
                            "files"
                        ][str(path)],
                    )
                    with np.load(path) as f:
                        v = en(center(f["tr"].astype(float)))
                    for j in range(15):
                        x, y, p, g, s = map(
                            np.stack,
                            zip(*(data(m, i, mode, h, j, c) for c in range(2))),
                        )
                        np.testing.assert_array_equal(x[0, :, 384:], x[1, :, 384:])
                        np.testing.assert_array_equal(y[0, :, 384:], y[1, :, 384:])
                        assert np.ptp(x, axis=1).max() == 0
                        q = measure(x[:, :, :384], y[:, :, :384], p[:, :, :384], v)
                        values.append(q)
                        rec.append(dict(**ident, seed=i, start=j, **q))
                if len(values) != 45:
                    continue
                metrics = report(
                    {
                        k: np.array([q[k] for q in values]).reshape(3, 15) @ w.T
                        for k in values[0]
                    }
                )
                out.extend(summary(ident, metrics))
                print(
                    m,
                    mode,
                    h,
                    *(
                        round(metrics[k][:, 0].mean(), 5)
                        for k in "A P E NSE cos gain perm common_NSE total_NSE redNSE transferNSE".split()
                    ),
                    flush=True,
                )
    write(P / "offsets.csv", out)
    write(P / "starts.csv", rec)
    save(P / "sources.json", pins)

from diagnostics import *

inference = read(out / "inference.json")
arms = []
oracle = []
equiv = []
effects = []
clusters = []
for m, i in [(m, 0) for m in models] + [
    (m, i) for i in (1, 2) for m in ("D7", "S7", "C7")
]:
    f = W / f"{m}_seed{i}.npz"
    pin(f, inference["files"][str(f)])
    with np.load(f) as a:
        data = {k: a[k].astype(float) for k in a.files}
    d, r, yd, yr, pd, pr, pa, pb, b = [
        data[k] for k in ("default", "red", "yd", "yr", "pd", "pr", "pa", "pb", "b")
    ]
    t = get(m, "train", i)
    fit = fit_ridge(t["z"], pose(t["physical_state"]))
    r2 = sq(t["z"] - t["z"].mean(0)).mean()
    v = get(m, "redBlock", i)
    truth = v["physical_state"] + v["physical_delta"]
    den = mean(sq(yr - r))
    den0 = mean(sq(yd - d))
    base = mean(sq(pr - yr)) / den
    future = yr - yd
    label = dict(model=m, seed=i)

    def output(k, z):
        lo, hi = np.quantile(z[1:], [0.025, 0.975])
        effects.append(dict(**label, metric=k, value=z[0], low=lo, high=hi))
        return z[0]

    qvals = {}
    for name, p, shift in [
        ("baseline", pr, 0),
        ("constant", pa, b),
        ("framewise", pb, b),
    ]:
        error = sq(p + shift - yr)
        q = mean(error) / den
        qvals[name] = q
        xy, ang = errors(decode(p + shift, fit), truth)
        natural = sq(p - (yr - shift))
        np.testing.assert_allclose(error, natural, atol=1e-10)
        arms.append(
            dict(
                **label,
                arm=name,
                raw_vs_red_Q=mean(sq(p - yr))[0] / den[0],
                raw_vs_default_Q=mean(sq(p - yd))[0] / den0[0],
                red_inverse_Q=output(name + "_Q", q),
                change=output(name + "_minus_baseline", q - base),
                error_norm=mean(error)[0] / r2,
                obs_energy=den[0],
                pred_energy_ratio=(mean(sq(p + shift - r)) / den)[0],
                block_px=output(name + "_px", np.sqrt(mean(xy))),
                angle_deg=output(name + "_deg", mean(ang)),
            )
        )
        if name != "baseline":
            oq = mean(sq(p + future - yr)) / den
            np.testing.assert_allclose(oq, mean(sq(p - yd)) / den, atol=1e-10)
            oracle.append(
                dict(
                    **label,
                    arm=name,
                    future_oracle_Q=output(name + "_future", oq),
                    change_vs_current=output(name + "_future_minus_current", oq - q),
                )
            )
        for j, e in enumerate(v["episode"][::18]):
            sl = slice(18 * j, 18 * (j + 1))
            clusters.append(
                dict(
                    **label,
                    episode=int(e),
                    arm=name,
                    obs=sq(yr - r)[sl].sum(),
                    err=error[sl].sum(),
                    position_sq=xy[sl].sum(),
                    angle_abs=ang[sl].sum(),
                )
            )
    output("history_change_over_red", mean(sq(pa - pb)) / den)
    output("future_gap_over_red", mean(sq(future - b)) / den)
    output("framewise_minus_constant", qvals["framewise"] - qvals["constant"])
    if i == 0 and m != "S7":
        ref = next(
            x
            for x in rows(out.parent / "joint_offset_2026-12-14/summary.csv")
            if x["model"] == m
        )
        np.testing.assert_allclose(
            qvals["constant"][0], float(ref["offset_Q"]), rtol=2e-5
        )
    for domain, energy in [("default", den0), ("red", den)]:
        for kind in ("actual", "equal", "random"):
            eq = mean(data[domain + "_" + kind])
            size = mean(sq(b)) if kind == "actual" else np.full(len(eq), 0.01 * r2)
            nm = domain + "_" + kind
            equiv.append(
                dict(
                    **label,
                    domain=domain,
                    translation=kind,
                    E_equiv=output(nm + "_raw", eq),
                    over_train=output(nm + "_norm", eq / r2),
                    over_transition=output(nm + "_transition", eq / energy),
                    over_shift=output(nm + "_shift", eq / size),
                    shift_rms_over_radius=np.sqrt(size[0] / r2),
                )
            )
    # Decompose the constant intervention change into non-equivariance and error alignment
    delta = pa + b - pr
    cost = mean(sq(delta)) / den
    cross = 2 * mean(((pr - yr) * delta).sum(1)) / den
    np.testing.assert_allclose(cost + cross, qvals["constant"] - base, atol=1e-10)
    output("constant_cost", cost)
    output("constant_cross", cross)
    np.testing.assert_allclose(
        cost, mean(data["red_actual"]) / den, rtol=1e-5, atol=1e-6
    )
for k, z in [
    ("experiment_A", arms),
    ("future_oracle", oracle),
    ("experiment_B", equiv),
    ("experiment_intervals", effects),
    ("episode_errors", clusters),
]:
    write(out / (k + ".csv"), z)

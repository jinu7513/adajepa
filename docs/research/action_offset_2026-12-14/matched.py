from offsets import *
from gate import folder

training = []
for f in sorted((D / "fits").glob("*/complete.json")):
    t = read(f)
    assert (
        t["steps"] == 10000 and read(f.parent / "pilot_gate.json")["state"] == "passed"
    )
    for m in ("S7", "C7"):
        other = read(F / "fits" / f.parent.name.replace("D7", m) / "complete.json")
        for k in ("initial_predictor_hash", "schedule_digest"):
            assert other[k] == t[k]
    training.append(dict(fit=f.parent.name, **t))
assert len(training) == 6
write(P / "training.csv", training)
off = rows(P / "offsets.csv")
ranking = rows(P / "ranking.csv")
temporal = rows(P / "temporal.csv")
assert len(temporal) == 42
out = []
for m in ["D7", "S7", "C7"]:
    for mode in ["joint", "direct", "residual"]:
        for c in [0, 1]:
            for h in ["1", "3"]:
                col = "seed0" if mode == "joint" else "value"
                o = {
                    r["metric"]: float(r[col])
                    for r in off
                    if (r["model"], r["mode"], r["h"]) == (m, mode, h)
                }
                q = np.mean(
                    [
                        float(r["Q"])
                        for r in temporal
                        if (r["model"], r["mode"], r["color"])
                        == (m, mode, ["default", "redBlock"][c])
                    ]
                )

                def ranktable(n):
                    return {
                        r["metric"]: float(r[col])
                        for r in ranking
                        if (r["model"], r["mode"], r["h"], r["color"], r["goal"])
                        == (m, mode, h, str(c), n)
                    }

                g = ranktable("15")
                r = dict(
                    model=m,
                    mode=mode,
                    color=c,
                    h=h,
                    temporal_H1_Q=q,
                    offset_NSE=o["NSE"],
                    response_NSE=g["vis_response"] / g["vis_actual"],
                    **{
                        k: g[k]
                        for k in "vis_total vis_common vis_response regret fix_mean_regret fix_response_regret block pose gap_rms gap_top5_rms top5_inv bias_rms response_rms interaction_rms".split()
                    },
                    extra_regret=ranktable("extra")["regret"],
                )
                if c == 1 and h == "1":
                    print(m, mode, *[round(r[k], 4) for k in list(r)[4:]])
                    np.testing.assert_allclose(o["redNSE"], r["response_NSE"])
                out.append(r)
write(P / "matched.csv", out)

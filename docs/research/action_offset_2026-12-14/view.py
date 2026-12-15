from offsets import *

d = {
    (r["model"], r["mode"], r["h"], r["color"], r["goal"], r["metric"]): r
    for r in rows(P / "ranking.csv")
}
for h in "13":
    for m in ["D7", "S7", "C7"]:
        for mode in ["joint", "direct", "residual", "R-D"]:
            k = (m, mode, h, "1")
            if k + ("15", "regret") not in d:
                continue

            def get(key, n="15", what="value"):
                return float(d[k + (n, key)][what])

            print(
                h,
                m,
                mode,
                *[
                    round(get(key), 4)
                    for key in "regret block fix_mean_regret fix_response_regret transfer_regret fix_offset_regret top5_inv best2_flip gap_rms gap_top5_rms".split()
                ],
                *[round(get("regret", n), 4) for n in ["10", "20", "extra"]],
                *[round(get("regret", "extra", what), 4) for what in ["lo", "hi"]],
            )

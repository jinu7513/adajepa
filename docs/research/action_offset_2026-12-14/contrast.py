from offsets import *

w = boot()
records = rows(P / "decisions.csv")
stats = []
for m in ("D7", "S7", "C7"):
    for h in ("1", "3"):
        for goal in ["15", "extra"]:
            raw = [
                t
                for t in records
                if t["model"] == m
                and t["h"] == h
                and t["color"] == "1"
                and (t["goal"] == "15") == (goal == "15")
            ]

            def matrix(mode, key):
                g = sorted(
                    [t for t in raw if t["mode"] == mode],
                    key=lambda t: (int(t["seed"]), int(t["start"]), int(t["goal"])),
                )
                return np.array([float(t[key]) for t in g]).reshape(3, 15, -1).mean(2)

            for mode in {t["mode"] for t in raw}:
                s = dict(model=m, h=h, goal=goal, mode=mode)
                reg = matrix(mode, "regret")
                comp = {
                    k: ((matrix(mode, k) - reg) @ w.T)
                    for k in [
                        "fix_mean_regret",
                        "fix_response_regret",
                        "fix_offset_regret",
                        "transfer_regret",
                    ]
                }
                for name in [
                    "gap",
                    "linear",
                    "quadratic",
                    "bias",
                    "response",
                    "interaction",
                ]:
                    comp[name + "_chosen_gap"] = matrix(mode, name + "_selected") @ w.T
                if mode == "residual":
                    for k in (
                        "regret",
                        "block",
                        "hit",
                        "top5_inv",
                        "gap_rms",
                        "gap_top5_rms",
                        "linear_rms",
                        "quadratic_rms",
                        "margin",
                        "gap_selected",
                        "bias_selected",
                        "response_selected",
                        "interaction_selected",
                    ):
                        diff = matrix(mode, k) - matrix("direct", k)
                        comp["R-D_" + k] = diff @ w.T
                stats.extend(summary(s, comp))
write(P / "contrasts.csv", stats)

from pathlib import Path
import csv
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = Path(__file__).resolve().parent
data = list(csv.DictReader((P / "summary.csv").open()))


def val(study, m, pred, k, t, scope="oracle"):
    if t == "identity":
        scope = "baseline"
    return float(
        next(
            r[k]
            for r in data
            if r["model"] == m
            and r["study"] == study
            and r["predictor"] == pred
            and r["scope"] == scope
            and r["transform"] == t
        )
    )


plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "font.size": 10,
        "axes.axisbelow": True,
    }
)
navy = "#274977"
red = "#bd4e29"
teal = "#008173"
fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), layout="constrained")
names = ["D7", "S7", "C7", "C5"]
for ax, (k, title) in zip(
    axes,
    [
        ("gap", "Matched state gap / TRAIN radius"),
        ("Q", "Red Q"),
        ("response_NSE", "Action-response NSE"),
    ],
):
    for j, m in enumerate(names):

        def get(t):
            return val("joint", m, "residual", k, t)

        a = get("identity")
        b = get("similarity")
        y = 3 - j
        ax.plot([a, b], [y, y], color="#b4c0cb", lw=2)
        ax.scatter([a, b], [y, y], s=52, color=[navy, teal if b < a else red], zorder=3)
        ax.text(
            0.02,
            y + 0.18,
            f"{a:.3f} → {b:.3f}",
            transform=ax.get_yaxis_transform(),
            size=10,
        )
    ax.set_ylim(-0.45, 3.68)
    ax.set_yticks(range(4), names[::-1])
    ax.set_title(title, fontsize=11)
    ax.grid(axis="x", alpha=0.22)
    if k != "gap":
        ax.set_xscale("log")
        ticks = [0.1, 0.2, 0.5, 1, 2, 4] if k == "Q" else [0.3, 0.5, 1, 2]
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.minorticks_off()
        ax.axvline(1, ls="--", lw=0.8, c="grey")
    ax.set_xlabel(
        "15 starts × 32 actions" if k == "response_NSE" else "270 matched transitions"
    )
fig.suptitle(
    "Held-out Red correction   /   Joint seed 0     •     Baseline → similarity     •     Lower is better",
    fontweight="bold",
)
fig.savefig(P / "joint.png", dpi=175)
fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.6), layout="constrained")
for row, m in enumerate(["S7", "C7"]):
    for ax, (k, title) in zip(
        axes[row],
        [
            ("Q", "Red Q"),
            ("change_over_obs", "Squared prediction change / motion"),
            ("response_NSE", "Action-response NSE"),
        ],
    ):
        for mode, col in [("direct", navy), ("residual", red)]:
            xx = [0.8, 0.9, 1.0, 1.1, 1.2]
            yy = [
                val(
                    "frozen",
                    m,
                    mode,
                    k,
                    "identity" if a == 1 else "scale_" + str(a),
                    "synthetic",
                )
                for a in xx
            ]
            ax.plot(xx, yy, "o-", ms=5, color=col, label=mode.capitalize())
        ax.grid(alpha=0.2)
        ax.set_xticks(xx)
        if row == 0:
            ax.set_title(title, fontsize=10.5)
        if row == 1:
            ax.set_xlabel("Scale about TRAIN center")
        if ax == axes[row, 0]:
            ax.set_ylabel(m + "   /   frozen encoder", fontweight="bold")
axes[0, 0].legend(frameon=False, loc="center right")
fig.suptitle(
    "Controlled scaling of Red histories   /   Three paired predictor initializations",
    fontweight="bold",
)
fig.savefig(P / "scaling.png", dpi=175)

from offsets import *
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

models = ["D7", "S7", "C7"]
colors = ["#a14c37", "#166796", "#16836c"]
vals = {
    (t["model"], int(t["h"]), t["metric"]): t
    for t in rows(P / "offsets.csv")
    if t["mode"] == "joint"
}
fig, axs = plt.subplots(1, 3, figsize=(12.7, 4.5))
fig.subplots_adjust(left=0.055, right=0.985, bottom=0.16, top=0.74, wspace=0.26)
fig.text(
    0.05,
    0.90,
    "Does the predictor track how appearance changes the effect of an action?",
    fontsize=16,
    weight="bold",
)
fig.text(
    0.05,
    0.83,
    "PushT   /   Default vs held-out Red      •      15 fixed histories × 32 actions      •      3 joint training seeds",
    color="#49586a",
    fontsize=11,
)
for ax, title in zip(
    axs,
    ["Offset energy / TRAIN radius²", "Centered offset NSE", "Red action-response NSE"],
):
    ax.set_title(title, loc="left", fontsize=12, pad=12, weight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.set_xticks(range(3), models)
    ax.set_xlim(-0.5, 2.5)
for j, (m, c) in enumerate(zip(models, colors)):

    def value(k, h=1, a="value"):
        return float(vals[m, h, k][a])

    for z, (k, label) in enumerate(
        [("A", "Actual"), ("P", "Predicted"), ("E", "Error")]
    ):
        x = j + 0.23 * (z - 1)
        axs[0].bar(
            x,
            value(k),
            width=0.21,
            color=["#294665", "#549e98", "#d99648"][z],
            label=label if j == 0 else None,
        )
    for ax, pairs in zip(
        axs[1:],
        [
            [("NSE", 1, "H1"), ("NSE", 3, "H3")],
            [("redNSE", 1, "Native"), ("transferNSE", 1, "Default response")],
        ],
    ):
        for z, (k, h, label) in enumerate(pairs):
            x = j + 0.26 * (z - 0.5)
            y = value(k, h)
            ax.errorbar(
                x,
                y,
                yerr=[[y - value(k, h, "lo")], [value(k, h, "hi") - y]],
                fmt="o",
                capsize=4,
                ms=7,
                color=["#166796", "#c76e2b"][z],
                label=label if j == 0 else None,
            )
axs[1].axhline(1, color="#505a64", ls="--", lw=1)
for ax, limit in zip(axs, [0.33, 1.95, 2.9]):
    ax.set_ylim(0, limit)
    ax.legend(
        loc="upper left",
        ncol=3 if ax == axs[0] else 2,
        fontsize=9,
        frameon=False,
        columnspacing=1,
        handlelength=1,
    )
fig.text(
    0.055,
    0.037,
    "H1 unless indicated. Error bars resample starts, keeping all actions and model seeds paired. Dashed line = zero centered response.",
    fontsize=9,
    color="#49586a",
)
fig.savefig(P / "offset.png", dpi=180)
fig.savefig(P / "offset.pdf")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, csv


def load(k):
    return list(csv.DictReader(open(k + ".csv")))


a = load("experiment_A")
b = load("experiment_B")
c = load("decomposition")
names = ["D5", "D7", "S7", "C5", "C7"]
fig, axs = plt.subplots(1, 3, figsize=(14, 4.7), layout="constrained")
cols = ["#223d63", "#ce632f", "#068678"]
for ax in axs:
    ax.spines[["right", "top", "left"]].set_visible(False)
    ax.grid(axis="x", alpha=0.22)
    ax.set_axisbelow(True)
    ax.set_ylim(-0.6, 5.25)
for i, (arm, label) in enumerate(
    zip(["baseline", "constant", "framewise"], ["Red", "Constant", "Framewise"])
):
    ax = axs[0]
    values = [
        float(
            next(
                r["red_inverse_Q"]
                for r in a
                if r["seed"] == "0" and r["model"] == m and r["arm"] == arm
            )
        )
        for m in names
    ]
    ax.scatter(
        values, np.arange(5)[::-1] + (0.16 - i * 0.16), color=cols[i], s=38, label=label
    )
    ax = axs[1]
    kind = ["actual", "equal", "random"][i]
    values = [
        float(
            next(
                r["over_shift"]
                for r in b
                if r["seed"] == "0"
                and r["model"] == m
                and r["domain"] == "red"
                and r["translation"] == kind
            )
        )
        for m in names
    ]
    ax.scatter(
        values,
        np.arange(5)[::-1] + (0.16 - i * 0.16),
        color=cols[i],
        s=38,
        label=["Actual", "Fixed size", "Random"][i],
    )
for ax, title, xlab in zip(
    axs[:2],
    ["A    Red endpoint Q", "B    Translation sensitivity"],
    ["Current-offset inverse  •  log scale", "Equivariance error / shift energy"],
):
    ax.set_yticks(np.arange(5)[::-1], names)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_xlabel(xlab)
    ax.legend(
        ncol=3,
        loc="upper left",
        frameon=False,
        fontsize=8,
        handletextpad=0.2,
        columnspacing=0.8,
    )
axs[0].set_xscale("log")
axs[0].axvline(1, color="grey", ls="--", lw=1)
ax = axs[2]
pairs = ["D4->D5", "D6->D7", "C4->C5", "C6->C7"]
for i, k in enumerate(["alignment", "amplitude"]):
    x = [
        float(
            next(
                r["value"]
                for r in c
                if r["pair"] == p and r["component"] == k and r["cohort"] == "action"
            )
        )
        for p in pairs
    ]
    ax.barh(
        np.arange(4)[::-1] * 1.25 + 0.18 - 0.36 * i,
        x,
        0.33,
        label=["Alignment", "Relative size"][i],
        color=cols[2 - i],
    )
ax.axvline(0, color="grey", lw=1)
ax.set_yticks(np.arange(4)[::-1] * 1.25, [p.replace("->", "→") for p in pairs])
ax.set_xlabel("Change in discrepancy  •  lower is better")
ax.legend(frameon=False, ncol=2, loc="upper left", fontsize=9)
ax.set_title("Fixed history, 32 actions", loc="left", fontweight="bold")
fig.suptitle(
    "PushT   /   Joint seed 0, epoch 5      •      A and B use 270 windows. Action responses use 15 starts.",
    fontsize=13,
)
fig.savefig("overview.png", dpi=170)

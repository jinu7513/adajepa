from pathlib import Path
import csv
import matplotlib.pyplot as plt

P = Path(__file__).resolve().parent


def read(f):
    return list(csv.DictReader((P / f).open()))


data = {
    (r["label"], r["metric"]): [float(r[k]) for k in ("value", "lo", "hi")]
    for r in read("intervals.csv") + read("transfer.csv")
}
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
for ax, title, keys, labels in zip(
    axes,
    [
        "Offset drift energy / radius²",
        "Offset error / actual energy",
        "Red prediction Q",
    ],
    [["A", "P"], ["NSE"], ["Q", "Q_transfer"]],
    [["Actual", "Predicted"], ["Native"], ["Native", "Default delta"]],
):
    for j, k in enumerate(keys):
        for i, m in enumerate(["D7", "S7", "C7"]):
            v, l, h = data[m if k == "Q_transfer" else m + "_identity", k]
            x = i + (j - 0.5) * 0.26 if len(keys) == 2 else i
            color = ["#175885", "#d57428"][j]
            ax.errorbar(
                x,
                v,
                yerr=[[v - l], [h - v]],
                fmt="o",
                color=color,
                capsize=4,
                label=labels[j] if i == 0 else None,
            )
            if k == "NSE":
                vals = [
                    float(t[k])
                    for t in read("seeds.csv")
                    if t["model"] == m and t["transform"] == "identity"
                ]
                ax.scatter(
                    [x - 0.14] * 3,
                    vals,
                    s=15,
                    color="#82919e",
                    label="Training seeds" if not i else None,
                )
    ax.set_xticks(range(3), ["D7", "S7", "C7"])
    ax.set_title(title, loc="left", weight="bold", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
    ax.grid(axis="y", alpha=0.15)
    if keys == ["NSE"]:
        ax.axhline(1, ls="--", color="gray", lw=1)
    ax.legend(frameon=False, ncol=2, fontsize=9, loc="upper right")
fig.savefig(P / "tracking.png", dpi=180)

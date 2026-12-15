from analyze import *
import matplotlib.pyplot as plt

d = {
    (t["model"], t["mode"], t["metric"]): t
    for t in rows(P / "summary.csv")
    if t["color"] == "redBlock" and t["h"] == "1"
}
x = np.array([0, 1, 2.6, 3.6])


def get(key, col="mean"):
    return np.array(
        [float(d[m, a, key][col]) for m in ["S7", "C7"] for a in ["direct", "residual"]]
    )


fig, axs = plt.subplots(1, 3, figsize=(12.7, 4.2), layout="constrained")
a, b, c = axs
blue = "#275379"
orange = "#dd883c"
green = "#158375"
a.bar(x, get("common"), color=blue, label="Centroid")
a.bar(x, get("response"), bottom=get("common"), color=orange, label="Response")
for ax, items in [
    (b, [("nse", "Visual response", orange)]),
    (
        c,
        [
            ("base_regret", "Original", blue),
            ("fix_mean_regret", "Fix centroid", orange),
            ("fix_response_regret", "Fix response", green),
        ],
    ),
]:
    for j, (key, label, col) in enumerate(items):
        v = get(key)
        ax.errorbar(
            x + 0.22 * (j - (len(items) - 1) / 2),
            v,
            [v - get(key, "lo"), get(key, "hi") - v],
            fmt="o",
            ms=6,
            capsize=3,
            color=col,
            label=label,
        )
b.set_ylim(0.26, 0.64)
for ax, title in zip(
    axs,
    ["Visual endpoint squared error", "Centered response NSE", "Native top-1 regret"],
):
    ax.set_xticks(x, ["S7\nDirect", "S7\nResidual", "C7\nDirect", "C7\nResidual"])
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(title, loc="left", fontsize=12, weight="bold")
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.2)
    ax.set_xlim(-0.65, 4.25)
    ax.legend(loc="upper left", frameon=False, fontsize=9, ncol=2 if ax != c else 1)
a.set_ylim(0, 107)
c.set_ylim(-0.01, 0.43)
fig.suptitle(
    "Held-out Red  /  H1      •      15 starts × 32 actions      •      3 paired predictor initializations",
    fontsize=13,
)
fig.savefig(P / "comparison.png", dpi=180)

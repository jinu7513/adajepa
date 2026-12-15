from common import *
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

D0 = {}
for fn in ["temporal_summary", "summary"]:
    for t in rows(P / (fn + ".csv")):
        if t["h"] == "1" and (fn == "summary" or t["metric"] == "Q"):
            D0[t["model"], t["mode"], t["color"], t["metric"], int(t["step"])] = t
x = np.arange(6)
for mode in modes:
    fig, axs = plt.subplots(3, 6, figsize=(18, 9), sharex=True)
    for i, m in enumerate(models):
        for j, (key, title) in enumerate(
            zip(
                ["Q", "NSE", "g", "cos", "cv_NSE", "raw_regret"],
                [
                    "Temporal Q",
                    "Response NSE",
                    "RMS ratio",
                    "Cosine",
                    "Held-out gain NSE",
                    "Native regret",
                ],
            )
        ):
            ax = axs[i, j]
            if key in ["Q", "NSE", "g", "cv_NSE"]:
                ax.axhline(1, ls=":", color="#777", lw=1)
            for c, col in zip(colors, ["#24659c", "#bd382a"]):

                def draw(key, style):
                    g = [D0[m, mode, c, key, s] for s in steps]

                    def vals(k):
                        return np.array([float(t[k]) for t in g])

                    if style == "-":
                        ax.fill_between(
                            x, vals("lo"), vals("hi"), color=col, alpha=0.12
                        )
                        for seed in range(3):
                            ax.scatter(
                                x + (seed - 1) * 0.065,
                                vals("seed" + str(seed)),
                                s=8,
                                color=col,
                                alpha=0.45,
                            )
                    ax.plot(x, vals("mean"), style, lw=1.85, color=col)

                draw(key, "-")
                if key == "raw_regret":
                    draw("cv_regret", "--")
            if key == "Q":
                ax.set_yscale("log")
            if key == "cos":
                ax.set_ylim(-0.15, 1)
            if key != "Q" and key != "cos":
                ax.set_ylim(bottom=0)
            if i == 0:
                ax.set_title(title, fontweight="bold")
            if j == 0:
                ax.set_ylabel(m, fontsize=14, fontweight="bold")
            ax.set_xticks(x, ["0", "100", "300", "1k", "3k", "10k"], rotation=35)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.17)
    fig.subplots_adjust(
        top=0.83, left=0.055, right=0.985, wspace=0.32, hspace=0.25, bottom=0.12
    )
    fig.text(
        0.055,
        0.935,
        "Frozen encoders  /  " + mode.title() + " predictor",
        fontsize=19,
        weight="bold",
    )
    fig.text(
        0.055,
        0.89,
        "PushT H1    •    Three initialization seeds    •    Shading shows paired 95% cluster intervals    •    Q uses a log scale",
        fontsize=11,
    )
    fig.legend(
        handles=[
            Line2D([0], [0], color=c, ls=s, label=l)
            for c, s, l in [
                ("#24659c", "-", "Default"),
                ("#bd382a", "-", "Red"),
                ("#666", "--", "Regret after gain correction"),
            ]
        ],
        loc="upper right",
        bbox_to_anchor=(0.99, 0.98),
        ncol=3,
        frameon=False,
    )
    fig.text(
        0.055,
        0.019,
        "Training steps at saved checkpoints. Each chart has its own vertical scale. Gain fits exclude the evaluated start and use labels from the indicated color.",
        fontsize=10,
    )
    for ext in ["png", "pdf"]:
        fig.savefig(P / f"{mode}.{ext}", dpi=150)
    plt.close(fig)

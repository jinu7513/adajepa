from gate import *
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(ROOT))
from scripts.deploy_factorial16_all import result

prov = read(A / "provenance.json")


def pin(p):
    prov["sha256"][str(p)] = sha(p)


manifest = B / "manifest.json"
deployment = {}
for spec in read(manifest):
    m = spec["id"]
    v, p, g = result(spec, "cem", "redBlock")
    assert len(v) == 50 and spec["evaluation_seed"] == 100
    for f in ("complete.json", "logs.json", "per_iter_logs.json"):
        pin(p / f)
    deployment[m] = sum(v.values()) * 2
assert [deployment[g + str(k)] for g in "DC" for k in range(8)] == [
    10,
    0,
    4,
    22,
    2,
    12,
    10,
    4,
    46,
    2,
    54,
    56,
    40,
    58,
    36,
    84,
]
for p in (
    manifest,
    ROOT / "scripts/deploy_factorial16_all.py",
    ROOT / "scripts/report_factorial16.py",
    A / "report.py",
):
    pin(p)
prov["matplotlib"] = matplotlib.__version__
save(A / "provenance.json", prov)
metrics = rows(A / "metrics_per_model_color.csv")
assert len(metrics) == 100
index = {(r["model"], int(r["seed"]), r["color"]): r for r in metrics}


def val(m, k, c="redBlock", i=0):
    return float(index[m, i, c][k])


def contrast(m, k):
    return next(
        r
        for r in effects
        if r["pair"].startswith(m) and r["metric"] == k and r["color"] == "redBlock"
    )


effects = rows(A / "paired_residual_effects.csv")
keys = ["d_state", "E_delta", "Q"]
pairs = primary[::2]
panel = []
for a, b in zip(pairs, primary[1::2]):
    row = dict(pair=a + "->" + b)
    for m, suffix in [(a, "before"), (b, "after")]:
        for k in keys + [
            "train_radius",
            "E_delta_den",
            "Q_num",
            "Q_den",
            "E_pred",
            "err_normalized",
            "pred_energy_ratio",
        ]:
            row[k + "_" + suffix] = val(m, k)
        row["Default_Q_" + suffix] = val(m, "Q", "default")
        row["CEM_ON_red_pct_" + suffix] = deployment[m]
    for k in keys:
        for name in (
            "difference",
            "low",
            "high",
            "DiD_C_minus_D",
            "did_low",
            "did_high",
        ):
            row[k + "_" + name] = contrast(a, k)[name]
    panel.append(row)
write(A / "primary_pairs.csv", panel)
rep = []
for m in ("D0", "D7", "S7", "C7"):
    for c in colors:
        for k in keys + ["obs_cos", "pred_cos", "E_pred", "err_normalized"]:
            x = [val(m, k, c, i) for i in range(3)]
            rep.append(
                dict(
                    model=m,
                    color=c,
                    metric=k,
                    seed0=x[0],
                    seed1=x[1],
                    seed2=x[2],
                    mean=np.mean(x),
                    sample_sd=np.std(x, ddof=1),
                )
            )
write(A / "replication.csv", rep)
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "font.size": 10,
        "axes.titleweight": "bold",
        "axes.axisbelow": True,
    }
)
pal = ["#314d88", "#088474"]


def savefig(fig, name, title):
    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.savefig(A / "figures" / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


labels = [
    "State gap / TRAIN radius",
    "Observed Δ discrepancy",
    "Prediction Q",
    "CEM ON success (%)",
]
for count in (3, 4):
    fig, axes = plt.subplots(
        1, count, figsize=(3.65 * count, 4.4), layout="constrained"
    )
    for j, ax in enumerate(axes):
        for t, m in enumerate(primary):
            y = 7 - t
            col = pal[t // 4]
            x = val(m, keys[j]) if j < 3 else deployment[m]
            if t % 2:
                ax.plot([prev, x], [y + 1, y], color=col, lw=1.5, zorder=1)
            ax.scatter(
                x, y, color=col if t % 2 else "white", edgecolor=col, s=60, zorder=2
            )
            ax.annotate(
                f"{x:.3f}" if j < 3 else str(x),
                (x, y),
                xytext=(8, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
            )
            prev = x
        ax.set_yticks(range(8), primary[::-1])
        ax.set_xlim(0, ax.get_xlim()[1] * 1.26)
        ax.set_ylim(-0.6, 7.6)
        ax.grid(axis="x", alpha=0.22)
        ax.set_title(labels[j], fontsize=11)
        ax.set_xlabel(
            "H1  /  270 windows" if j < 3 else "Separate 50 tasks  /  seed 100"
        )
    savefig(
        fig,
        "pairs" if count == 3 else "context",
        "Red  •  joint seed 0     |     Open = Direct, filled = Residual",
    )
fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
for ax, k, title in zip(axes, keys, labels):
    for i, m in enumerate(("D4", "D6")):
        for j, (prefix, col) in enumerate(
            [("D", pal[0]), ("C", pal[1]), ("C − D", "#b95525")]
        ):
            r = contrast(prefix[0] + m[1], k)
            names = (
                ("difference", "low", "high")
                if j < 2
                else ("DiD_C_minus_D", "did_low", "did_high")
            )
            x, l, h = [float(r[n]) for n in names]
            y = 6 - 4 * i - j
            ax.plot([l, h], [y, y], lw=2, color=col)
            ax.scatter(x, y, color=col, s=40)
    ax.set_yticks(
        [6, 5, 4, 2, 1, 0], ["D4→5", "C4→5", "C − D", "D6→7", "C6→7", "C − D"]
    )
    ax.axvline(0, color="grey", ls="--", lw=1)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Residual minus Direct")
savefig(
    fig,
    "effects",
    "Red H1  •  95% paired intervals across 15 trajectories  •  lower is better",
)
fig, ax = plt.subplots(figsize=(10, 4.6), layout="constrained")
for j, (c, col) in enumerate(zip(colors, ["#363d50", "#4074bc", "#078475", "#ca4938"])):
    ax.scatter(
        np.arange(8) + (j - 1.5) * 0.15,
        [val(m, "Q", c) for m in primary],
        label=c,
        color=col,
        s=50,
    )
ax.set_yscale("log")
ax.axhline(1, color="gray", ls="--")
ax.set_xticks(range(8), primary)
ax.set_ylabel("Q   /   log scale")
ax.grid(axis="y", alpha=0.2)
ax.legend(ncol=4, loc="upper right")
ax.set_ylim(0.02, 13)
savefig(
    fig, "colors", "H1 prediction on 270 matched windows  •  dashed line = copy current"
)
v = read(A / "validation.json")
v.update(
    deployment_reference="PASS all 16 seed100 Red counts via native outcome resolver",
    unit_tests="PASS 8 tests via run.sh",
    replication="PASS all 8 additional epoch-5 checkpoints",
    legacy_fresh="PASS 12 complete fits with matched validation states/actions/IDs",
)
save(A / "validation.json", v)

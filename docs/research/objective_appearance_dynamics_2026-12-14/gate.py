from pathlib import Path
import json, hashlib, csv, sys
import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr

A = Path(__file__).resolve().parent
R = A.parent
ROOT = Path.home() / "adajepa-two-track"
B = ROOT / "two_track_outputs/seed0_a5500/factorial16"
T = B / "robustness_suite_20261201/analysis"
W = Path.home() / "adajepa-visual-robustness/objective_cache_20261214"
G = R / "full384_color_geometry_2026-12-06"
D = R / "paired_delta_2026-12-04"
L = R / "residual_collapse_recovery_2026-12-07"
S = Path.home() / "adajepa-visual-robustness/reports/s7_top_axes_ood_20261202"
primary = "D4 D5 D6 D7 C4 C5 C6 C7".split()
models = [(m, 0) for m in primary + "D0 D1 D2 D3 C0 C1 C2 C3 S7".split()] + [
    (m, i) for i in (1, 2) for m in ("D0", "D7", "S7", "C7")
]
colors = dict(default="#778899", blue="#003D99", green="#006B3C", redBlock="Red")


def read(p):
    return json.loads(p.read_text())


def save(p, d):
    p.write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")


def rows(p):
    return list(csv.DictReader(p.open()))


def write(p, data):
    with p.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for x in iter(lambda: f.read(2**20), b""):
            h.update(x)
    return h.hexdigest()


def folder(m, i):
    return (
        B / "joint_training_seeds_20261205" / f"seed{i}" / m
        if i
        else (B / "same_window_controls" / m if m == "S7" else B / m)
    )


def cache(m, i, c):
    if not i and c in ("default", "redBlock", "train"):
        if m != "S7":
            return T / m / "features.npz", c + "_"
        if c != "train":
            return S / f"{c}_features_private.npz", ""
    return W / f"{m}_{i}_{c}.npz", ""


def norm(z):
    return np.sqrt(np.mean((z * z).sum(1)))


def check():
    meta = read(G / "manifest.json")
    out = {}
    for m in ("D7", "C7", "S7"):
        s = meta["sources"][m]
        p = Path(s["path"])
        assert sha(p) == s["sha256"]
        a = np.load(p)
        x, y, t = [
            a[k].astype(float)
            for k in ("val_default_z", "val_redBlock_z", "train_default_z")
        ]
        assert np.array_equal(a["val_default_pairs"], a["val_redBlock_pairs"])
        r = next(
            v
            for v in rows(G / "geometry_pairs.csv")
            if (v["model"], v["dimension"], v["color_a"], v["color_b"])
            == (m, "384", "default", "redBlock")
        )
        d = []
        for c in ("default", "redBlock"):
            path, prefix = cache(m, 0, c)
            f = np.load(path)
            d.append(f[prefix + "observed_delta"].astype(float))
        pred = f[prefix + "predicted_delta"].astype(float)

        def ref(file, k, v):
            return float(
                next(
                    u
                    for u in rows(D / file)
                    if u["model"] == m and u["condition"] == "redBlock" and u[k] == v
                )["relative_mse" if k == "subset" else "cosine_mean"]
            )

        got = [
            spearmanr(pdist(x), pdist(y)).statistic,
            norm(y - x) / norm(t - t.mean(0)),
            norm(y - y.mean(0)) / norm(x - x.mean(0)),
            np.mean(
                (d[0] * d[1]).sum(1)
                / np.linalg.norm(d[0], axis=1)
                / np.linalg.norm(d[1], axis=1)
            ),
            (norm(pred - d[1]) / norm(d[1])) ** 2,
        ]
        expected = [
            float(r[k]) for k in ("distance_spearman", "paired_rms", "radius_ratio")
        ] + [
            ref("appearance_delta_agreement.csv", "kind", "observed_delta"),
            ref("prediction_agreement.csv", "subset", "all"),
        ]
        print(m, got)
        np.testing.assert_allclose(got, expected, atol=1e-8, rtol=0)
        out[m] = dict(computed=got, published=expected, source=s)
    save(A / "controls.json", out)


if __name__ == "__main__":
    check()

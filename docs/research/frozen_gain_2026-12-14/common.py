from pathlib import Path
import csv, json, hashlib, itertools, subprocess
import numpy as np

P = Path(__file__).resolve().parent
R = P.parent
W = Path.home() / "adajepa-visual-robustness"
L = Path.home() / "adajepa-two-track"
B = L / "two_track_outputs/seed0_a5500/factorial16"
F = B / "matched_fresh_predictor_20261206"
D = W / "action_offset_cache14/fresh"
A = R / "action_offset_2026-12-14"
C = R / "candidate_decomposition_2026-12-14"
steps = [0, 100, 300, 1000, 3000, 10000]
models = ["D7", "S7", "C7"]
modes = ["direct", "residual"]
colors = ["default", "redBlock"]


def root(m):
    return D if m == "D7" else F


def home(m, a, i):
    return root(m) / "fits" / f"{m}_{a}_seed{i}_n8192"


def bank(h, j):
    return (
        B / f"transition_geometry_followup/20261201_v2/full_h{h}/bank/start_{j:03}.npz"
    )


def name(m, h, j, c):
    return f"{m}_h{h}_start_{j:03}_{c}.npz"


def load(p):
    return json.loads(p.read_text())


def save(p, v):
    p.write_text(json.dumps(v, indent=2, allow_nan=False) + "\n")


def rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def write(p, g):
    with p.open("w") as f:
        w = csv.DictWriter(f, fieldnames=g[0], lineterminator="\n")
        w.writeheader()
        w.writerows(g)


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def sq(x):
    return np.sum(x * x, axis=-1)


def center(x):
    return x - x.mean(axis=-2, keepdims=True)


def stats(x, y):
    return dict(R=sq(y), P=sq(x), dot=(x * y).sum(-1), E=sq(x - y))


def offset(p, r):
    d = r[1] - r[0]
    q = p[1] - p[0]
    e = p[0] - r[0]
    z = q - d
    np.testing.assert_allclose(z, p[1] - r[1] - e, atol=1e-11)
    v = dict(
        **stats(q, d), default_E=sq(e), red_E=sq(p[1] - r[1]), cross=2 * (e * z).sum(-1)
    )
    np.testing.assert_allclose(
        v["red_E"], v["default_E"] + v["E"] + v["cross"], atol=1e-10
    )
    return v

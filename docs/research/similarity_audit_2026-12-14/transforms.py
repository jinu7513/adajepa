"""Row-vector maps. Fit exclusively on supplied calibration rows."""

import numpy as np
from scipy.linalg import svd

I = np.eye(384)


def radius(z):
    return np.sqrt(((z - z.mean(0)) ** 2).sum(1).mean())


def orth(H):
    u, s, v = svd(H, full_matrices=False, lapack_driver="gesvd")
    q = u @ v
    if np.linalg.slogdet(q)[0] < 0:
        u[:, -1] *= -1
        q = u @ v
    assert np.max(abs(q.T @ q - I)) < 1e-9
    return q


def fit(src, dst):
    x, y = src.astype(float), dst.astype(float)
    a, b = x.mean(0), y.mean(0)
    x -= a
    y -= b
    r = np.linalg.norm(y) / np.linalg.norm(x)
    assert 0.01 < r < 100
    H = x.T @ y
    # Tie-break toward identity. Also evaluate a free null-space completion.
    q = orth(H + 1e-7 * np.linalg.norm(H) * I)
    free = orth(H)
    return {
        "translation": (a, b, 1, None),
        "scale": (a, a, r, None),
        "rotation": (a, a, 1, q),
        "translation_scale": (a, b, r, None),
        "translation_rotation": (a, b, 1, q),
        "similarity": (a, b, r, q),
        "similarity_free": (a, b, r, free),
    }


def synthetic(tr):
    tr = tr.astype(float)
    mu = tr.mean(0)
    r = radius(tr)
    yield "identity", (mu, mu, 1, None)
    for alpha in (0.8, 0.9, 1.1, 1.2):
        yield f"scale_{alpha}", (mu, mu, alpha, None)
    for i in range(4):
        rng = np.random.default_rng(20261214 + i)
        v = rng.normal(size=384)
        v /= np.linalg.norm(v)
        # J is orthogonal and skew-symmetric. Each latent direction turns by the same angle.
        a, b = rng.permutation(384).reshape(2, -1)
        j = np.zeros_like(I)
        j[a, b] = 1
        j[b, a] = -1
        for amount in (0.1, 0.2):
            cos = 1 - amount**2 / 2
            sin = np.sqrt(1 - cos**2)
            for sign in (-1, 1):
                tag = f"{amount}_{i}_{sign}"
                yield "translation_" + tag, (mu, mu + sign * amount * r * v, 1, None)
                yield "rotation_" + tag, (mu, mu, 1, cos * I + sign * sin * j)


def foldmap(episodes):
    ids = np.unique(episodes)
    np.random.default_rng(20261214).shuffle(ids)
    return {int(e): j % 5 for j, e in enumerate(ids)}

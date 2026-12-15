import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata

EPS = 1e-8
rng = np.random.default_rng(20261214)
weights = np.r_[np.ones((1, 15)), rng.multinomial(15, [1 / 15] * 15, 2000)] / 15


def sq(z):
    return np.sum(z * z, axis=-1)


def radius2(z):
    return sq(z - z.mean(0)).mean()


def train_radius(split, color, z, episodes, val):
    assert (split, color) == ("train", "default") and set(episodes).isdisjoint(val)
    return radius2(z) ** 0.5


def cos(a, b):
    n = np.sqrt(sq(a) * sq(b))
    return np.divide(
        (a * b).sum(1),
        n,
        out=np.full(len(a), np.nan),
        where=(sq(a) > 1e-20) & (sq(b) > 1e-20),
    )


def q(err, energy):
    return np.divide(
        err,
        energy,
        out=np.full_like(np.asarray(err, float), np.nan),
        where=np.asarray(energy) > EPS,
    )


def verify(data, ref):
    for k, v in ref.items():
        np.testing.assert_array_equal(data[k], v, err_msg=k)
    for k in ["z", "next_z", "observed_delta", "predicted_delta"]:
        assert (
            data[k].shape == (len(ref["episode"]), 384) and np.isfinite(data[k]).all()
        )
    np.testing.assert_allclose(
        data["next_z"] - data["z"], data["observed_delta"], atol=1e-7
    )


def decomp(z):
    means = z.mean(0)
    a = sq(z - means).mean()
    s = radius2(means)
    t = radius2(z.reshape(-1, 384))
    np.testing.assert_allclose(a + s, t, atol=1e-12)
    return a, s, t


def cluster(v):
    return v.reshape(15, 18, *v.shape[1:]).mean(1)


def geom(x, y):
    # Resample entire trajectories, retaining multiplicities in distance ranks.
    a, b = pdist(x), pdist(y)
    ranks = [rankdata(v, method="dense").astype(int) for v in (a, b)]
    ix, jx = np.triu_indices(len(x), 1)

    def nn(v):
        mat = squareform(v)
        np.fill_diagonal(mat, np.inf)
        return np.argsort(mat, axis=1)[:, :5]

    u, v = nn(a), nn(b)
    common = (u[:, :, None] == v[:, None, :]).any(2).mean(1)

    def calc(w):
        n = np.repeat(np.rint(w * 15).astype(int), 18)
        mult = n[ix] * n[jx]
        # Extra pairs are identical copies of a state with tied zero distance.
        extra = (n * (n - 1)).sum() // 2
        wt = np.r_[extra, mult]

        def centered(r):
            rr = np.r_[0, r]
            counts = np.bincount(rr, weights=wt)
            return (counts.cumsum() - 0.5 * counts)[rr] - wt.sum() / 2

        l, r = map(centered, ranks)
        return (wt * l * r).sum() / np.sqrt((wt * l * l).sum() * (wt * r * r).sum()), (
            mult * a * b
        ).sum() / (mult * a * a).sum()

    rho, slope = np.array([calc(w) for w in weights[:301]]).T

    def shape(z):
        z = z - z.mean(0)
        return z.T @ z / sq(z).sum()

    return dict(
        spearman=rho,
        slope=slope,
        knn5=weights @ cluster(common),
        cov_fro=np.array([np.linalg.norm(shape(x) - shape(y))]),
    )


def measure(base, data, r, geometry=True):
    x, d0, p0 = base
    z, d, p = data

    def means(v):
        return weights @ cluster(v)

    def center(v):
        return sq(weights @ cluster(v))

    def var(v):
        return means(sq(v)) - center(v)

    raw = dict(
        state_sq=sq(z - x),
        delta_error=sq(d - d0),
        pred_gap=sq(p - p0),
        obs=sq(d),
        obs_default=sq(d0),
        pred=sq(p),
        pred_default=sq(p0),
        err=sq(p - d),
        obs_cos=cos(d0, d),
        pred_cos=cos(d, p),
        cross_pred_cos=cos(p0, p),
    )
    out = {}
    for name, v in raw.items():
        if "cos" in name:
            valid = means(np.isfinite(v).astype(float))
            out[name] = np.divide(
                means(np.nan_to_num(v)),
                valid,
                out=np.full(len(weights), np.nan),
                where=valid > 0,
            )
        else:
            out[name] = means(v)
    out.update(
        d_state=np.sqrt(out["state_sq"]) / r,
        centroid=np.sqrt(center(z - x)) / r,
        radius_ratio=np.sqrt(var(z) / var(x)),
        E_delta=q(out["delta_error"], out["obs_default"]),
        R_delta=np.sqrt(q(out["obs"], out["obs_default"])),
        E_pred=q(out["pred_gap"], out["pred_default"]),
        Q=q(out["err"], out["obs"]),
        pred_energy_ratio=q(out["pred"], out["obs"]),
        err_normalized=out["err"] / r**2,
    )
    if geometry:
        out.update(geom(x, z))
    return out, raw

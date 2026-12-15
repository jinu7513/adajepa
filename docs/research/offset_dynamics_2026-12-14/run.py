from pathlib import Path
import sys, numpy as np, torch

P = Path(__file__).resolve().parent
S = P.parent / "similarity_audit_2026-12-14"
sys.path[:0] = [str(S), str(P.parent / "objective_appearance_dynamics_2026-12-14")]
from gate import ROOT, folder, sha, write, rows, read, save
from transforms import fit, foldmap, radius

sys.path.insert(0, str(ROOT))
from scripts import frozen_predictor_study as native
from omegaconf import OmegaConf

torch.set_grad_enabled(False)
torch.set_num_threads(2)
files = read(S / "prepared.json")["files"]
refs = {
    (t["model"], int(t["training_seed"]), t["transform"]): float(t["Q"])
    for t in rows(S / "per_seed.csv")
    if t["study"] == "joint" and t["scope"] in ("baseline", "oracle")
}
pins = {}
out = []


def sq(x):
    return (x * x).sum(-1)


def run(m, i, correction=False):
    cp = folder(m, i) / "checkpoints/model_5.pth"
    cfg = folder(m, i) / "hydra.yaml"
    data = (
        Path.home() / f"adajepa-visual-robustness/similarity_cache_20261214/{m}_{i}.npz"
    )
    for p in [cp, cfg, data]:
        pins[str(p)] = sha(p)
        assert pins[str(p)] == files[str(p)]
    c = OmegaConf.load(cfg)
    model = native.load_model(
        cp, c, int(c.num_action_repeat), torch.device("cpu")
    ).eval()

    def predict(x):
        return (
            model.visual_only(
                model.predict(torch.from_numpy(x.astype("f"))[:, :, None, :])
            )[:, -1, 0]
            .numpy()
            .astype(float)
        )

    with np.load(data) as d:
        ep = d["ep"]
        x, r = d["default"].astype(float), d["redBlock"].astype(float)
        y, z = d["default_y"].astype(float), d["redBlock_y"].astype(float)
        assert d["tr"].shape == (864, 384)
        v = radius(d["tr"].astype(float)) ** 2
    assert x.shape == r.shape == (270, 3, 404) and np.array_equal(
        x[:, :, 384:], r[:, :, 384:]
    )
    assert np.array_equal(ep, np.repeat(np.unique(ep), 18))
    for h, t in [(x, y), (r, z)]:
        np.testing.assert_array_equal(
            h.reshape(15, 18, 3, 404)[:, 1:, 2, :384], t.reshape(15, 18, 384)[:, :-1]
        )
    D, R = x[:, 2, :384], r[:, 2, :384]
    a = (z - R) - (y - D)
    past = (R - D) - (r[:, 1, :384] - x[:, 1, :384])
    pd = predict(x)

    def score(name, pr):
        b = (pr - R) - (pd - D)
        error = b - a
        np.testing.assert_allclose(error, (pr - z) - (pd - y), atol=1e-12)
        q = sq(pr - z).sum() / sq(z - R).sum()
        assert abs(q - refs[m, i, name]) < 1e-4, (q, refs[m, i, name])
        for e in np.unique(ep):
            j = ep == e
            aa, bb = a[j], b[j]
            sh = np.mean([sq(aa - np.roll(bb, k, 0)).mean() for k in range(1, 18)])
            out.append(
                dict(
                    model=m,
                    seed=i,
                    transform=name,
                    episode=e,
                    radius2=v,
                    actual=sq(aa).mean(),
                    pred=sq(bb).mean(),
                    error=sq(error[j]).mean(),
                    lag=sq(aa - past[j]).mean(),
                    shuffle=sh,
                    red=sq(z[j] - R[j]).mean(),
                    default=sq(y[j] - D[j]).mean(),
                    errR=sq(pr[j] - z[j]).mean(),
                    errD=sq(pd[j] - y[j]).mean(),
                    cross=2 * (error[j] * (pd[j] - y[j])).sum(1).mean(),
                    win=(sq(error[j]) < sq(aa)).mean(),
                )
            )
        print(
            m,
            i,
            name,
            *(
                round(t, 6)
                for t in [
                    sq(a).mean() / v,
                    sq(b).mean() / v,
                    sq(error).mean() / v,
                    sq(error).sum() / sq(a).sum(),
                    q,
                ]
            ),
            flush=True,
        )

    if not correction:
        score("identity", predict(r))
    else:
        f = foldmap(ep)
        maps = {}
        for j in range(5):
            mask = np.array([f[t] == j for t in ep])
            for name, (u, w, s, o) in fit(R[~mask], D[~mask]).items():
                if name not in ["translation", "scale", "rotation", "similarity"]:
                    continue
                h = r[mask].copy()
                l = h[:, :, :384] - u
                h[:, :, :384] = w + s * (l if o is None else l @ o)
                pred = (predict(h) - w) / s
                maps.setdefault(name, np.empty_like(z))[mask] = u + (
                    pred if o is None else pred @ o.T
                )
        for name, p in maps.items():
            score(name, p)


for i in range(3):
    for m in ("D7", "S7", "C7"):
        run(m, i)
for m in "D4 D5 D6 C4 C5 C6".split():
    run(m, 0)
for i in range(3):
    for m in ("D7", "S7", "C7"):
        run(m, i, True)
write(P / "episodes.csv", out)
save(P / "inputs.json", pins)

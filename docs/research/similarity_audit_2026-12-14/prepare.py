from pathlib import Path
import sys, hashlib

P = Path(__file__).resolve().parent
sys.path.insert(0, str(P.parent / "oracle_equivariance_2026-12-14"))
import gpu as g
from gpu import np, torch, a, folder, cache, check, sha, read, save, used, time
from gate import colors

W = Path.home() / "adajepa-visual-robustness/similarity_cache_20261214"
W.mkdir(exist_ok=True)
jobs = [(m, 0) for m in "D7 S7 C7 C5 D4 D5 D6 C4 C6".split()] + [
    (m, i) for i in (1, 2) for m in ("D7", "S7", "C7")
]


def replay(split):
    result = []
    for p in sorted(a.REPLAYS.glob(split + "_*.npz")):
        check(p)
        result.append(dict(np.load(p)))
    return result


val = replay("val")
train = replay("train")
bank = {}


def images(trace, c):
    key = (c, int(trace["episode"]))
    if key not in bank:
        env = a.ContactEnv(with_velocity=True)
        env.update_env({"shape": "T", "color": colors[c]})
        env.pair_contacts = 0
        env.pair_impulse = 0.0
        states = trace["states"][::5]
        env.prepare(1, states[0])
        bank[key] = np.stack([a.render_exact_pose(env, s) for s in states])
        env.close()
    return bank[key]


a.images = images
assert {int(t["episode"]) for t in train}.isdisjoint(int(t["episode"]) for t in val)


def obs(im, s):
    return {k: v.cuda() for k, v in g.tensor_obs(im, s, transform).items()}


for m, i in jobs:
    file = W / f"{m}_{i}.npz"
    if (
        file.exists()
        and (P / "prepared.json").exists()
        and read(P / "prepared.json")["files"].get(str(file)) == sha(file)
    ):
        used.update(read(P / "prepared.json")["files"])
        continue
    cp = folder(m, i) / "checkpoints/model_5.pth"
    cfgpath = cp.parent.parent / "hydra.yaml"
    check(cp)
    check(cfgpath)
    cfg = a.OmegaConf.load(cfgpath)
    model = (
        a.load_model(cp, cfg, int(cfg.num_action_repeat), torch.device("cpu"))
        .eval()
        .cuda()
    )
    transform = a.hydra.utils.instantiate(cfg.env.dataset.transform)
    result = {}
    err = 0
    for c in ("default", "redBlock"):
        p, k = cache(m, i, c)
        check(p)
        z = torch.cat([a.encode(model, transform, t, c, "cuda")["z"] for t in val])
        x = torch.stack([z[:, j - 2 : j + 1] for j in range(2, 20)], 1).flatten(0, 1)
        y = z[:, 3:, 0, :384].flatten(0, 1)
        pred = model.visual_only(model.predict(x))[:, -1, 0]
        with np.load(p) as f:
            for key, value in [
                ("z", x[:, 2, 0, :384]),
                ("next_z", y),
                ("predicted_delta", pred - x[:, 2, 0, :384]),
            ]:
                err = max(err, float(abs(value.cpu().numpy() - f[k + key]).max()))
            assert err < 0.002
            result["ep"] = f[k + "episode"]
            assert np.array_equal(
                result["ep"], np.repeat([int(t["episode"]) for t in val], 18)
            )
        result[c] = x[:, :, 0].cpu().numpy()
        result[c + "_y"] = y.cpu().numpy()
    assert np.array_equal(result["default"][:, :, 384:], result["redBlock"][:, :, 384:])
    p, k = cache(m, i, "train")
    check(p)
    with np.load(p) as f:
        result["tr"] = f[k + "z"]
        assert np.array_equal(
            f[k + "episode"], np.repeat([int(t["episode"]) for t in train], 18)
        )
    for c in ["blue", "green"]:
        result[c] = torch.cat(
            [a.encode(model, transform, t, c, "cuda")["features"][2:20] for t in train]
        ).numpy()
    hx = []
    ends = []
    eps = []
    for j, b in enumerate(g.traces):
        raw = np.concatenate(
            [
                np.broadcast_to(b["history_actions"], (32, 2, 10)),
                b["actions"].reshape(32, 1, 10),
            ],
            axis=1,
        )
        act = (
            (
                (
                    torch.tensor(raw, dtype=torch.float32).reshape(32, -1, 2)
                    - g.ACTION_MEAN
                )
                / g.ACTION_STD
            )
            .reshape(32, 3, 10)
            .cuda()
        )
        h = obs(b["history"][:, :, 1], b["history_states"])
        u = obs(b["future"][:, 1, None], b["end"][:, None])
        hx.append(model.encode(h, act)[:, :, 0].cpu().numpy())
        ends.append(
            model.encode(u, torch.zeros(32, 1, 10, device="cuda"))[:, 0, 0, :384]
            .cpu()
            .numpy()
        )
        eps.append(read(g.F / "bank" / f"start_{j:03}.json")["episode"])
    result.update(h=np.vstack(hx), end=np.vstack(ends), starts=eps)
    np.savez(file, **result)
    used[str(file)] = sha(file)
    print(m, i, err, flush=True)
    save(
        P / "prepared.json",
        dict(
            files=used,
            seconds=time.monotonic() - g.start,
            last=[m, i],
            peak=torch.cuda.max_memory_allocated(),
        ),
    )

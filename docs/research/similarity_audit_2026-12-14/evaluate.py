import os, sys, time, fcntl, subprocess
from pathlib import Path
from transforms import fit, synthetic, foldmap, radius, np

P = Path(__file__).resolve().parent
sys.path.insert(0, str(P.parent / "objective_appearance_dynamics_2026-12-14"))
from gate import B, ROOT, folder, read, save, write, rows, sha, A

sys.path.insert(0, str(ROOT))
import torch
from scripts import frozen_predictor_study as native
from omegaconf import OmegaConf

F = B / "matched_fresh_predictor_20261206"
W = Path.home() / "adajepa-visual-robustness/similarity_cache_20261214"
start = time.monotonic()
locks = []
for key in ("shared-eval", "worker"):
    f = (B / f".{key}-gpu0.lock").open("r")
    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    locks.append(f)
assert (
    os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    and not subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader"]
    ).strip()
)
torch.set_num_threads(2)
torch.set_grad_enabled(False)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
pins = {}
checks = []
folds = []
records = []


def pin(p, h=None):
    if str(p) not in pins:
        pins[str(p)] = sha(p)
    if h:
        assert pins[str(p)] == h, p


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32, device="cuda")


def frozen_data(m):
    hashes = read(F / "cache/manifest.json")["files"]
    d = {}
    for split, colors in [
        ("train", ["default", "blue", "green"]),
        ("val", ["default", "redBlock"]),
    ]:
        for color in colors:
            p = F / "cache" / f"{m}_{split}_{color}.npz"
            pin(p, hashes[str(p)])
            with np.load(p) as f:
                z = f["z"]
                if color == "default":
                    ref = {k: f[k] for k in ("states", "actions", "pairs")}
                    aux = z[:, :, 384:].copy()
                else:
                    for k, v in ref.items():
                        np.testing.assert_array_equal(f[k], v)
                    np.testing.assert_array_equal(z[:, :, 384:], aux)
                if split == "train":
                    d["tr" if color == "default" else color] = z[:, 2, :384]
                else:
                    d.update(
                        {
                            color: z[:, :3],
                            color + "_y": z[:, 3, :384],
                            "ep": f["pairs"][:, 0],
                        }
                    )
    h = []
    y = []
    eps = []
    for j in range(15):
        name = f"start_{j:03}"
        p = F / "candidate_cache" / f"{m}_h1_{name}_redBlock.npz"
        src = B / f"transition_geometry_followup/20261201_v2/full_h1/bank/{name}.npz"
        pin(p)
        with np.load(p) as f:
            pin(src, str(f["bank_sha256"]))
            h.append(f["z"])
            y.append(f["y"][:, :384])
            eps.append(read(src.with_suffix(".json"))["episode"])
    return dict(**d, h=np.vstack(h), end=np.vstack(y), starts=np.array(eps))


def nets(m, i, frozen):
    cfg = OmegaConf.load(folder(m, i) / "hydra.yaml")
    if not frozen:
        cp = folder(m, i) / "checkpoints/model_5.pth"
        pin(cp, read(P / "prepared.json")["files"][str(cp)])
        wm = (
            native.load_model(cp, cfg, int(cfg.num_action_repeat), torch.device("cpu"))
            .eval()
            .cuda()
        )
        yield (
            wm.forward_mode,
            -1,
            lambda x: wm.visual_only(wm.predict(x[:, :, None, :]))[:, -1, 0, :],
            None,
        )
    else:
        for seed in range(3):
            for mode in ["direct", "residual"]:
                d = F / "fits" / f"{m}_{mode}_seed{seed}_n8192"
                mark = read(d / "complete.json")
                pin(d / "complete.json")
                key = mark["initial_predictor_hash"], mark["schedule_digest"]
                if mode == "direct":
                    expected = key
                assert key == expected and mark["state"] == "complete"
                cp = d / "predictor_step10000.pt"
                pin(cp, mark["checkpoint_sha256"])
                payload = torch.load(cp, map_location="cpu", weights_only=True)
                net = native.fresh(cfg, seed, "cuda")
                assert native.state_hash(net) == key[0]
                net.load_state_dict(payload["predictor"])
                net.eval()
                yield (
                    mode,
                    seed,
                    lambda x: native.predictor_output(net, x, mode)[:, -1, :384],
                    d,
                )


def sq(z):
    return z.double().square().sum(-1)


def centered(z):
    z = z.reshape(-1, 32, 384)
    return (z - z.mean(1, keepdim=True)).flatten(0, 1)


def run(m, i, frozen):
    if frozen:
        d = frozen_data(m)
    else:
        file = W / f"{m}_{i}.npz"
        pin(file, read(P / "prepared.json")["files"][str(file)])
        d = dict(np.load(file))
    ep = d["ep"]
    n = len(ep)
    mapping = foldmap(ep)
    eps = np.unique(ep)
    assert n == (1024 if frozen else 270) and len(set(d["starts"])) == 15
    assert np.array_equal(d["default"][:, :, 384:], d["redBlock"][:, :, 384:])
    eall = np.r_[ep, np.repeat(d["starts"], 32)]
    masks = np.array([mapping[e] for e in eall])
    train = d["tr"].astype(float)
    r2 = radius(train) ** 2
    oracle = []
    for j in range(5):
        sel = masks[:n] != j
        assert set(ep[sel]).isdisjoint(eall[masks == j])
        trans = fit(d["redBlock"][sel, 2, :384], d["default"][sel, 2, :384])
        folds.append(
            dict(
                model=m,
                seed=i,
                study="frozen" if frozen else "joint",
                fold=j,
                held_out=sorted(set(map(int, eall[masks == j]))),
                calibration=int(sel.sum()),
                scale=trans["scale"][2],
            )
        )
        oracle.append(trans)
    transfer = fit(np.vstack([d["blue"], d["green"]]), np.tile(train, (2, 1)))
    synthetic_maps = dict(synthetic(train))
    cond = (
        [("baseline", "identity", None)]
        + [("oracle", k, [v[k] for v in oracle]) for k in oracle[0]]
        + [
            ("train_only", k, [v])
            for k, v in transfer.items()
            if k != "similarity_free"
        ]
    )
    cond += [
        ("synthetic", k, [v]) for k, v in synthetic_maps.items() if k != "identity"
    ]
    x = tensor(np.concatenate([d["redBlock"], d["h"]]))
    assert x.shape == (n + 480, 3, 404)
    y = tensor(d["redBlock_y"])
    end = tensor(d["end"])
    clean = tensor(d["default"][:, 2, :384])
    obs = sq(y - x[:n, 2, :384])
    actual = centered(end)
    ac = sq(actual)
    for mode, seed, predict, home in nets(m, i, frozen):

        def forward(x):
            return torch.cat([predict(t) for t in x.split(256)])

        base = forward(x)
        q = float(sq(base[:n] - y).sum() / obs.sum())
        if home:
            pin(home / "metrics.json")
            p = home / "candidate_predictions/metrics_step10000.json"
            pin(p)
            ref = next(
                t["visual_over_copy"]
                for t in read(home / "metrics.json")
                if t["color"] == "redBlock" and t["step"] == 10000
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                replay = torch.cat([predict(u).float() for u in x[:n].split(128)])
            assert abs(float(sq(replay - y).sum() / obs.sum()) - ref) < 1e-5
            refact = sum(
                t["response_error_energy"]
                for t in read(p)
                if "_h1_" in t["cache"] and "redBlock" in t["cache"]
            ) / sum(
                t["observed_response_energy"]
                for t in read(p)
                if "_h1_" in t["cache"] and "redBlock" in t["cache"]
            )
        else:
            ref = float(
                next(
                    t["Q"]
                    for t in rows(A / "metrics_per_model_color.csv")
                    if t["model"] == m
                    and int(t["seed"]) == i
                    and t["color"] == "redBlock"
                )
            )
            assert abs(q - ref) < 0.0001
            refact = (
                None
                if i
                else float(
                    next(
                        t["response_NSE"]
                        for t in rows(
                            P.parent / "oracle_equivariance_2026-12-14/diagnostics.csv"
                        )
                        if t["model"] == m and t["color"] == "redBlock"
                    )
                )
            )
        nse = float(sq(centered(base[n:]) - actual).sum() / ac.sum())
        if refact is not None:
            if not frozen and m in ("D7", "C7", "C5", "S7", "C6"):
                # Historical caches used cuDNN defaults. Verify their baseline separately.
                saved = []
                for j in range(15):
                    f = (
                        W.parent
                        / "reports/mechanism_analysis_20261202_v1/cache"
                        / f"{m}_h1_start_{j:03}_redBlock.npz"
                    )
                    pin(
                        f,
                        read(
                            P.parent
                            / "oracle_equivariance_2026-12-14/diagnostic_sources.json"
                        )[str(f)],
                    )
                    with np.load(f) as hist:
                        saved.append(
                            [hist[k][:, :384] * np.sqrt(384) for k in ("p", "y")]
                        )
                hp, hy = np.array(saved).transpose(1, 0, 2, 3)
                hp -= hp.mean(1, keepdims=True)
                hy -= hy.mean(1, keepdims=True)
                np.testing.assert_allclose(
                    ((hp - hy) ** 2).sum() / (hy**2).sum(), refact, atol=1e-9
                )
                assert abs(nse - refact) < 0.003, (m, nse, refact)
            else:
                assert abs(nse - refact) < 0.0002, (m, nse, refact)
        ident = dict(
            study="frozen" if frozen else "joint",
            model=m,
            training_seed=i,
            predictor=mode,
            init=seed,
        )
        checks.append(dict(**ident, ref=ref, q=q, nse=nse, refact=refact))
        for scope, name, maps in cond:
            inp = x.clone()
            target = base.clone()
            if maps:
                parts = []
                for j, (a, b, r, rot) in enumerate(maps):
                    idx = (
                        slice(None)
                        if len(maps) == 1
                        else torch.as_tensor(masks == j, device="cuda")
                    )
                    a, b = tensor(a), tensor(b)
                    rot = None if rot is None else tensor(rot)

                    def transform(z):
                        tmp = z - a
                        return (tmp if rot is None else tmp @ rot) * r + b

                    inp[idx, :, :384] = transform(x[idx, :, :384])
                    target[idx] = transform(base[idx])
                    parts.append((idx, a, b, r, rot))
                assert torch.equal(inp[:, :, 384:], x[:, :, 384:])
                raw = forward(inp)
                p = raw.clone()
                for idx, a, b, r, rot in parts:

                    def inverse(z):
                        tmp = (z - b) / r
                        return (tmp if rot is None else tmp @ rot.T) + a

                    p[idx] = inverse(raw[idx])
                    torch.testing.assert_close(
                        inverse(target[idx]), base[idx], atol=3e-5, rtol=1e-5
                    )
            else:
                raw = p = base
            resp = centered(p[n:])
            values = dict(
                err=sq(p[:n] - y),
                obs=obs,
                shift=sq(inp[:n, 2, :384] - x[:n, 2, :384]),
                gap=sq(inp[:n, 2, :384] - clean),
                equiv=sq(raw[:n] - target[:n]),
                change=sq(p[:n] - base[:n]),
                pred=sq(p[:n] - x[:n, 2, :384]),
                dot=((p[:n] - base[:n]).double() * (base[:n] - y).double()).sum(1),
            )
            actions = dict(
                action=sq(resp - actual),
                actual=ac,
                response=sq(resp),
                response_change=sq(resp - centered(base[n:])),
            )
            arr = torch.stack(list(values.values()), 1).cpu().numpy()
            act = (
                torch.stack(list(actions.values()), 1)
                .cpu()
                .numpy()
                .reshape(15, 32, -1)
                .sum(1)
            )
            assert np.isfinite(arr).all() and np.isfinite(act).all()
            for e in eps:
                sel = ep == e
                records.append(
                    dict(
                        **ident,
                        scope=scope,
                        transform=name,
                        episode=e,
                        n=sel.sum(),
                        variance=r2,
                        **dict(zip(values, arr[sel].sum(0))),
                        **dict(zip(actions, act[d["starts"] == e].sum(0))),
                    )
                )
        print(ident, q, nse, flush=True)
        write(W / "partial.csv", records)
        save(W / "progress.json", dict(checks=checks, folds=folds, hashes=pins))


for m in "D7 S7 C7 C5 D4 D5 D6 C4 C6".split():
    run(m, 0, False)
for m in ("C7", "S7"):
    run(m, 0, True)
for i in [1, 2]:
    for m in ["D7", "S7", "C7"]:
        run(m, i, False)
write(W / "episodes.csv", records)
save(
    P / "validation.json",
    dict(
        hashes=pins,
        results_hash=sha(W / "episodes.csv"),
        checks=checks,
        folds=folds,
        seconds=time.monotonic() - start,
        peak=torch.cuda.max_memory_allocated(),
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    ),
)

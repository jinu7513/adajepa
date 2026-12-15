from pathlib import Path
import sys

P = Path(__file__).resolve().parent
sys.path.insert(0, str(P.parent / "oracle_equivariance_2026-12-14"))
import gpu as g
from gpu import torch, np, a, sha, read, save, folder, B, used
from scripts.transition_geometry.counterfactual import branch, validate_bank_arrays

W = Path.home() / "adajepa-visual-robustness/action_offset_cache14"
W.mkdir(exist_ok=True)
F = B / "matched_fresh_predictor_20261206"
proto = read(F / "protocol.json")
ref = Path(proto["reference"]["path"])
assert sha(ref) == proto["reference"]["sha256"]
shared = (
    torch.load(ref, map_location="cpu", weights_only=False)["proprio_encoder"]
    .eval()
    .cuda()
)
bank = {1: g.traces, 3: []}
goals = []
for j, b in enumerate(g.traces):
    p = g.F.parent / "full_h3/bank" / f"start_{j:03}.npz"
    assert (
        sha(p)
        == read(p.with_suffix(".json"))["bank_sha256"]
        == proto["pinned_files"][str(p)]
    )
    used[str(p)] = sha(p)
    u = dict(np.load(p))
    for h, x in [(1, b), (3, u)]:
        validate_bank_arrays(x, 32, h)
        assert len(np.unique(x["actions"], axis=0)) == 32
        for k in [
            "history",
            "history_states",
            "full_start",
            "history_actions",
            "goal_state",
            "goal_image",
        ]:
            np.testing.assert_array_equal(x[k], b[k])
    bank[3].append(u)
    meta = read(g.F / "bank" / p.with_suffix(".json").name)
    src = Path(meta["source"])
    assert sha(src) == meta["source_sha256"]
    used[str(src)] = sha(src)
    tr = dict(np.load(src))
    t = meta["origin_control"]
    z = [branch(tr, t, tr["actions"][t : t + n], 20261201 + j) for n in [15, 10, 20]]
    for v in z:
        np.testing.assert_array_equal(v["full_start"], b["full_start"][0])
    np.testing.assert_array_equal(z[0]["future"], b["goal_image"])
    np.testing.assert_array_equal(z[0]["end"], b["goal_state"])
    for v in z[1:]:
        for q in [u, b]:
            assert np.min(np.linalg.norm(q["end"][:, :5] - v["end"][:5], axis=1)) > 1e-5
    goals.append(z)
print("banks passed", flush=True)
hashes = read(P.parent / "similarity_audit_2026-12-14/prepared.json")["files"]
for i in range(3):
    for m in ["S7", "C7", "D7"]:
        dst = W / f"{m}_{i}.npz"
        if dst.exists() and read(W / "files.json").get(str(dst)) == sha(dst):
            used.update(read(W / "files.json"))
            continue
        cp = folder(m, i) / "checkpoints/model_5.pth"
        cfg = cp.parent.parent / "hydra.yaml"
        for path in (cp, cfg):
            assert sha(path) == hashes[str(path)]
            used[str(path)] = sha(path)
        cfg = a.OmegaConf.load(cfg)
        wm = (
            a.load_model(cp, cfg, int(cfg.num_action_repeat), torch.device("cpu"))
            .eval()
            .cuda()
        )
        transform = a.hydra.utils.instantiate(cfg.env.dataset.transform)

        def obs(x, s):
            return {k: v.cuda() for k, v in g.tensor_obs(x, s, transform).items()}

        result = {}
        for j, b in enumerate(g.traces):
            aux = {}
            for c in range(2):
                o = obs(b["history"][:1, :, c], b["history_states"][:1])
                hist = wm.encode(o, torch.zeros((1, 3, 10), device="cuda"))[
                    :, :, 0, :394
                ].expand(32, -1, -1)
                states = np.stack([v["end"] for v in goals[j]])
                o = obs(
                    np.stack([v["future"][c] for v in goals[j]])[:, None],
                    states[:, None],
                )
                goal = wm.encode(o, torch.zeros((3, 1, 10), device="cuda"))[
                    :, 0, 0, :394
                ]
                if i == 0:
                    old = wm.proprio_encoder
                    wm.proprio_encoder = shared
                    result[f"fresh{j}_{c}"] = (
                        wm.encode(o, torch.zeros((3, 1, 10), device="cuda"))[
                            :, 0, 0, :394
                        ]
                        .cpu()
                        .numpy()
                    )
                    wm.proprio_encoder = old
                result[f"goal{j}_{c}"] = goal.cpu().numpy()
                result[f"state{j}"] = states
                for h in [1, 3]:
                    u = bank[h][j]
                    raw = np.concatenate(
                        [
                            np.broadcast_to(u["history_actions"], (32, 2, 10)),
                            u["actions"].reshape(32, h, 10),
                        ],
                        axis=1,
                    )
                    act = (
                        (
                            (
                                torch.tensor(raw, dtype=torch.float32).reshape(
                                    32, -1, 2
                                )
                                - g.ACTION_MEAN
                            )
                            / g.ACTION_STD
                        )
                        .reshape(32, 2 + h, 10)
                        .cuda()
                    )
                    emb = wm.encode_act(act)
                    x = hist
                    for k in range(h):
                        xx = torch.cat([x, emb[:, k : k + 3]], -1)
                        pred = wm.predict(xx[:, :, None, :])[:, -1, 0, :394]
                        x = torch.cat([x[:, 1:], pred[:, None]], 1)
                    o = obs(u["future"][:, c, None], u["end"][:, None])
                    y = wm.encode(o, torch.zeros(32, 1, 10, device="cuda"))[
                        :, 0, 0, :394
                    ]
                    result[f"{h}_{j}_{c}"] = (
                        torch.stack([hist[:, 2], y, pred]).cpu().numpy()
                    )
                    if c == 0:
                        aux[h] = (hist[:, :, 384:], emb, y[:, 384:])
                    else:
                        for l, r in zip(aux[h], (hist[:, :, 384:], emb, y[:, 384:])):
                            assert torch.equal(l, r)
        np.savez(dst, **result)
        used[str(dst)] = sha(dst)
        save(W / "files.json", used)
        print(m, i, flush=True)

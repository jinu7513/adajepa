from offsets import *
from gate import folder, ROOT

sys.path.insert(0, str(ROOT))
import torch
from scripts import frozen_predictor_study as l
from datasets.pusht_dset import PROPRIO_MEAN, PROPRIO_STD
from omegaconf import OmegaConf

torch.set_grad_enabled(False)
torch.set_num_threads(2)
out = []
for m in ["S7", "C7", "D7"]:
    root = D if m == "D7" else F
    if m == "D7" and not (D / "validated.json").exists():
        continue
    cp = folder(m, 0) / "checkpoints/model_5.pth"
    check(
        cp,
        read(P.parent / "similarity_audit_2026-12-14/prepared.json")["files"][str(cp)],
    )
    cfg = OmegaConf.load(cp.parent.parent / "hydra.yaml")
    wm = l.load_model(cp, cfg, int(cfg.num_action_repeat), torch.device("cpu")).eval()
    for c in ("default", "redBlock"):
        file = root / "cache" / f"{m}_val_{c}.npz"
        check(file, read(root / "cache/manifest.json")["files"][str(file)])
        with np.load(file) as f:
            x = torch.from_numpy(f["z"])
            s = torch.from_numpy(f["states"])
            u = torch.from_numpy(f["actions"])
            with np.load(F / "cache/S7_val_default.npz") as ref:
                for k in ["pairs", "actions", "states"]:
                    np.testing.assert_array_equal(f[k], ref[k])
                np.testing.assert_array_equal(f["z"][:, :, 384:], ref["z"][:, :, 384:])
        aux = (s[:, :, [0, 1, 5, 6]] - PROPRIO_MEAN) / PROPRIO_STD
        joint = torch.cat([x[:, :, :384], wm.encode_proprio(aux), wm.encode_act(u)], -1)

        def record(mode, i, p):
            e = float(
                (p - x[:, 3, :384]).double().square().sum()
                / (x[:, 2, :384] - x[:, 3, :384]).double().square().sum()
            )
            print(m, c, mode, i, e, flush=True)
            out.append(dict(model=m, color=c, mode=mode, seed=i, Q=e))

        record(
            "joint",
            0,
            torch.cat(
                [
                    wm.predict(q[:, :3, None, :])[:, -1, 0, :384]
                    for q in joint.split(128)
                ]
            ),
        )
        for mode in ["direct", "residual"]:
            for i in range(3):
                d = root / "fits" / f"{m}_{mode}_seed{i}_n8192"
                ck = d / "predictor_step10000.pt"
                check(ck, read(d / "complete.json")["checkpoint_sha256"])
                net = l.fresh(cfg, i, "cpu")
                net.load_state_dict(
                    torch.load(ck, map_location="cpu", weights_only=True)["predictor"]
                )
                net.eval()
                record(
                    mode,
                    i,
                    torch.cat(
                        [
                            l.predictor_output(net, q[:, :3], mode)[:, -1, :384]
                            for q in x.split(128)
                        ]
                    ),
                )
                if m != "D7" and c == "redBlock":
                    ref = next(
                        t
                        for t in rows(
                            P.parent / "similarity_audit_2026-12-14/per_seed.csv"
                        )
                        if t["study"] == "frozen"
                        and t["model"] == m
                        and t["predictor"] == mode
                        and t["init"] == str(i)
                        and t["transform"] == "identity"
                        and t["scope"] == "baseline"
                    )
                    assert abs(float(ref["Q"]) - out[-1]["Q"]) < 1e-4
write(P / "temporal.csv", out)
save(P / "temporal_sources.json", pins)

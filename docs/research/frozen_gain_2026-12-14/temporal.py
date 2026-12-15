from common import *
import sys, fcntl, os

sys.path.insert(0, str(L))
from scripts import frozen_predictor_study as l
from omegaconf import OmegaConf
import torch

assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
locks = []
for k in ["shared-eval", "worker"]:
    f = (B / f".{k}-gpu0.lock").open("r")
    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    locks.append(f)
assert not subprocess.check_output(
    ["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader"]
).strip()
torch.set_num_threads(2)
torch.set_grad_enabled(False)
audit = load(P / "manifest.json")
records = []
checks = []
for m in models:
    cfg = OmegaConf.load(Path(audit["encoders"][m]).parent.parent / "hydra.yaml")
    data = [dict(np.load(root(m) / "cache" / f"{m}_val_{c}.npz")) for c in colors]
    ep = data[0]["pairs"][:, 0]
    assert len(np.unique(ep)) == 21
    x = [torch.tensor(d["z"][:, :3], device="cuda") for d in data]
    z = np.stack([d["z"][:, 2, :384] for d in data]).astype(float)
    r = np.stack([d["z"][:, 3, :384] for d in data]).astype(float) - z
    for a, i in itertools.product(modes, range(3)):
        net = l.fresh(cfg, i, "cuda")
        assert l.state_hash(net) == audit["initial"][str(i)]
        d = home(m, a, i)
        for s in steps:
            path = d / f"predictor_step{s}.pt"
            payload = torch.load(path, map_location="cpu", weights_only=True)
            assert (
                payload["step"] == s
                and payload["protocol"]["encoder"] == m
                and payload["protocol"]["mode"] == a
            )
            net.load_state_dict(payload["predictor"])
            net.eval()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = (
                    np.stack(
                        [
                            torch.cat(
                                [
                                    l.predictor_output(net, v, a)[:, -1, :384].float()
                                    for v in b.split(128)
                                ]
                            )
                            .cpu()
                            .numpy()
                            for b in x
                        ]
                    ).astype(float)
                    - z
                )
            info = dict(model=m, mode=a, init=i, step=s)
            stats0 = offset(p, r)
            for j, c in enumerate(colors):
                q = sq(p[j] - r[j]).sum() / sq(r[j]).sum()
                old = next(
                    t["visual_over_copy"]
                    for t in load(d / "metrics.json")
                    if t["step"] == s and t["color"] == c
                )
                checks.append(
                    dict(
                        **info, color=c, computed=q, original=old, absdiff=abs(q - old)
                    )
                )
                for t in np.unique(ep):
                    sel = ep == t
                    vals = stats(p[j], r[j])
                    vals.update({"offset_" + k: v for k, v in stats0.items()})
                    records.append(
                        dict(
                            **info,
                            color=c,
                            episode=int(t),
                            n=int(sel.sum()),
                            **{k: v[sel].mean() for k, v in vals.items()},
                        )
                    )
        print(m, a, i, flush=True)
write(P / "temporal_check.csv", checks)
write(P / "temporal_episodes.csv", records)
print("max absolute Q diff", max(t["absdiff"] for t in checks))

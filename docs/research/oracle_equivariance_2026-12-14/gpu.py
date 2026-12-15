from pathlib import Path
import sys, os, time, fcntl, subprocess

out = Path(__file__).resolve().parent
sys.path.insert(0, str(out.parent / "objective_appearance_dynamics_2026-12-14"))
from gate import A, B, T, ROOT, primary, sha, read, save, write, np

sys.path.insert(0, str(ROOT))
import torch
from scripts.robustness_suite import analyse as a

start = time.monotonic()
assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
locks = []
for name in ("shared-eval", "worker"):
    f = (B / f".{name}-gpu0.lock").open("r")
    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    locks.append(f)
assert not subprocess.check_output(
    ["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader"]
).strip()
torch.set_num_threads(2)
torch.set_grad_enabled(False)
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
pins = read(A / "provenance.json")["sha256"]
used = {}


def check(p):
    h = sha(p)
    assert pins[str(p)] == h
    used[str(p)] = h


from gate import cache, folder, R
from scripts.transition_geometry.counterfactual import (
    tensor_obs,
    ACTION_MEAN,
    ACTION_STD,
)

W = Path.home() / "adajepa-visual-robustness/oracle_cache_20261214"
F = B / "transition_geometry_followup/20261201_v2/full_h1"
traces = []
for i in range(15):
    p = F / "bank" / f"start_{i:03}.npz"
    meta = read(p.with_suffix(".json"))
    assert (
        sha(p)
        == meta["bank_sha256"]
        == read(R / "action_relative_response_2026-12-04/manifest.json")[
            "source_hashes"
        ][str(p)]
    )
    used[str(p)] = meta["bank_sha256"]
    b = dict(np.load(p))
    for k in ("history", "history_states", "start", "full_start"):
        assert np.all(b[k] == b[k][0])
    assert len(np.unique(b["actions"].reshape(32, -1), axis=0)) == 32
    traces.append(b)


def load(m):
    cp = folder(m, 0) / "checkpoints/model_5.pth"
    config = cp.parent.parent / "hydra.yaml"
    check(cp)
    check(config)
    cfg = a.OmegaConf.load(config)
    model = (
        a.load_model(cp, cfg, int(cfg.num_action_repeat), torch.device("cpu"))
        .eval()
        .to("cuda")
    )
    return model, a.hydra.utils.instantiate(cfg.env.dataset.transform)


def validate_cache(p, h):
    if p.exists():
        assert sha(p) == h
        return True
    return False


if __name__ == "__main__":
    for m in ("D5", "D4", "D6", "C4"):
        previous = out / "action_provenance.json"
        if previous.exists() and all(
            validate_cache(
                W / f"{m}_{j}_{c}.npz",
                read(previous)["files"].get(str(W / f"{m}_{j}_{c}.npz")),
            )
            for j in range(15)
            for c in ("default", "redBlock")
        ):
            used.update(read(previous)["files"])
            continue
        model, transform = load(m)
        for j, b in enumerate(traces):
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
                        - ACTION_MEAN
                    )
                    / ACTION_STD
                )
                .reshape(32, 3, 10)
                .cuda()
            )
            for ci, c in enumerate(("default", "redBlock")):

                def obs(x, s):
                    return {k: v.cuda() for k, v in tensor_obs(x, s, transform).items()}

                h = obs(b["history"][:, :, ci], b["history_states"])
                u = obs(b["future"][:, ci, None], b["end"][:, None])
                z = model.encode(h, act)
                _, roll = model.rollout(h, act)
                pred = model.visual_only(roll)[:, -1].mean(1)
                torch.testing.assert_close(
                    pred,
                    model.visual_only(model.predict(z))[:, -1].mean(1),
                    atol=2e-5,
                    rtol=1e-5,
                )
                y = model.visual_only(
                    model.encode(u, torch.zeros(32, 1, 10, device="cuda"))
                )[:, 0].mean(1)
                p = W / f"{m}_{j}_{c}.npz"
                np.savez(p, observed=y.cpu().numpy(), predicted=pred.cpu().numpy())
                if m == "C4":
                    old = F / "raw" / f"C4_start_{j:03}_{c}.npz"
                    with np.load(old) as existing:
                        for k, v in [("predicted", pred), ("observed", y)]:
                            np.testing.assert_allclose(
                                existing[k], v.cpu().numpy(), atol=0.0002, rtol=0
                            )
                    used[str(old)] = sha(old)
                used[str(p)] = sha(p)
        print(m, flush=True)
    save(
        out / "action_provenance.json",
        dict(files=used, seconds=time.monotonic() - start),
    )

from gate import *
import time, fcntl, subprocess, os

sys.path.insert(0, str(ROOT))
import torch
from scripts.robustness_suite import analyse as a
from scripts import probe_transition_subspaces as orig

start = time.time()
W.mkdir(exist_ok=True)
locks = []
for name in ("shared-eval", "worker"):
    f = (B / f".{name}-gpu0.lock").open("r")
    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    locks.append(f)
assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
assert not subprocess.check_output(
    ["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader"]
).strip()
torch.manual_seed(20261214)
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.set_num_threads(2)
torch.set_grad_enabled(False)
bank = {}


def images(trace, c):
    key = (c, hashlib.sha256(trace["states"].tobytes()).digest())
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
orig.encode_trace = a.encode
splits = {s: sorted(a.REPLAYS.glob(s + "_*.npz")) for s in ("train", "val")}
assert [len(v) for v in splits.values()] == [48, 15]
for p in a.REPLAYS.glob("*.npz"):
    assert sha(p) == read(T / "protocol.json")["replay_hash"][p.name]
info = dict(
    hardware=torch.cuda.get_device_name(),
    torch=torch.__version__,
    parity={},
    frames=0,
    files={},
)
for m, i in models:
    base = folder(m, i)
    cp = base / "checkpoints/model_5.pth"
    expected = (
        read(base / "complete.json")["checkpoints"]["5"]["sha256"]
        if i
        else (
            read(G / "manifest.json")["checkpoints"][m]["sha256"]
            if m == "S7"
            else read(T / m / "complete.json")["checkpoint_sha256"]
        )
    )
    assert sha(cp) == expected
    cfg = a.OmegaConf.load(base / "hydra.yaml")
    tr = cfg.training
    k = int(m[1])
    assert (
        tr.seed == i
        and tr.factorial_inverse_weight == (0.1 if k & 2 else 0)
        and tr.factorial_sigreg_weight == (0.01 if k & 4 else 0)
    )
    assert (
        tr.color_pair_mode
        == dict(D="default_only", S="same_window_random", C="cross_window_random")[m[0]]
    )
    model = (
        a.load_model(cp, cfg, int(cfg.num_action_repeat), torch.device("cpu"))
        .eval()
        .to("cuda")
    )
    assert model.forward_mode == ("residual" if k & 1 else "direct")
    transform = a.hydra.utils.instantiate(cfg.env.dataset.transform)
    for c in ["default", "redBlock", "blue", "green", "train"]:
        p, prefix = cache(m, i, c)
        old = p.parent != W
        if old and c == "train":
            continue
        paths = splits["train" if c == "train" else "val"]
        if old:
            paths = paths[:1]
        result = orig.extract(
            model, transform, paths, "default" if c == "train" else c, "cuda"
        )
        info["frames"] += len(paths) * 21
        if old:
            f = np.load(p)
            errors = {
                key: float(abs(result[key] - f[prefix + key][:18]).max())
                for key in ("z", "next_z", "predicted_delta")
            }
            print("parity", m, c, errors)
            assert max(errors.values()) < 0.002
            info["parity"][m + c] = errors
        else:
            np.savez(p, **result)
            info["files"][str(p)] = sha(p)
    del model
    info.update(
        seconds=time.time() - start,
        peak_allocated=torch.cuda.max_memory_allocated(),
        last=[m, i],
    )
    save(W / "run.json", info)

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


traces = []
for p in sorted(a.REPLAYS.glob("val_*.npz")):
    check(p)
    traces.append(dict(np.load(p)))
assert len(traces) == 15
images = a.images
bank = {
    (int(t["episode"]), c): images(t, c)
    for t in traces
    for c in ("default", "redBlock")
}
a.images = lambda trace, c: bank[int(trace["episode"]), c]
rows = []
parity = []
for m in primary:
    cp = B / m / "checkpoints/model_5.pth"
    config = B / m / "hydra.yaml"
    cache = T / m / "features.npz"
    for p in (cp, config, cache):
        check(p)
    cfg = a.OmegaConf.load(config)
    model = (
        a.load_model(cp, cfg, int(cfg.num_action_repeat), torch.device("cpu"))
        .eval()
        .to("cuda")
    )
    assert model.concat_dim == 1 and model.forward_mode == (
        "residual" if int(m[1]) % 2 else "direct"
    )
    transform = a.hydra.utils.instantiate(cfg.env.dataset.transform)
    with np.load(cache) as f:
        ref = {
            k: f[k]
            for k in f.files
            if k.startswith(("default_", "redBlock_"))
            and k.split("_", 1)[1]
            in ("episode", "transition", "z", "next_z", "predicted_delta", "actions")
        }

    def predict(x):
        return model.visual_only(model.predict(x))[:, -1].mean(1)

    def sq(v):
        return float(v.double().square().sum())

    maxerr = 0
    for j, t in enumerate(traces):
        ep = int(t["episode"])
        sl = slice(18 * j, 18 * (j + 1))
        inputs = {}
        for c in ("default", "redBlock"):
            item = a.encode(model, transform, t, c, "cuda")
            z = item["z"]
            assert z.shape == (1, 21, 1, 404)
            x = torch.cat([z[:, i - 2 : i + 1] for i in range(2, 20)])
            cur = x[:, 2, 0, :384]
            target = z[0, 3:, 0, :384]
            p = predict(x)
            inputs[c] = (x, cur, target, p)
            for k, v in [
                ("episode", np.full(18, ep)),
                ("transition", np.arange(2, 20)),
                ("actions", item["actions"][0, 2:].numpy()),
            ]:
                np.testing.assert_array_equal(ref[c + "_" + k][sl], v)
            for k, v in [("z", cur), ("next_z", target), ("predicted_delta", p - cur)]:
                maxerr = max(
                    maxerr, float(abs(ref[c + "_" + k][sl] - v.cpu().numpy()).max())
                )
            assert maxerr < 0.002
        x, cur, y, p = inputs["redBlock"]
        x0, origin, yn, pn = inputs["default"]
        assert torch.equal(x[..., 384:], x0[..., 384:])
        b = cur - origin

        def shift(offset):
            shifted = x.clone()
            shifted[..., :384] -= offset[:, None, None, :]
            assert torch.equal(x[..., 384:], shifted[..., 384:])
            torch.testing.assert_close(
                x.diff(dim=1), shifted.diff(dim=1), rtol=0, atol=3e-6
            )
            torch.testing.assert_close(
                (y - offset) - shifted[:, 2, 0, :384], y - cur, rtol=0, atol=3e-6
            )
            return predict(shifted) + offset

        assert torch.equal(shift(torch.zeros_like(b)), p)
        for arm, v, u, pred in [
            ("default", origin, yn, pn),
            ("redBlock", cur, y, p),
            ("offset", cur, y, shift(b)),
        ]:
            rows.append(
                dict(
                    model=m,
                    arm=arm,
                    episode=ep,
                    n=18,
                    obs=sq(u - v),
                    energy=sq(pred - v),
                    err=sq(pred - u),
                )
            )
    parity.append(dict(model=m, max_abs_error=maxerr))
    print(parity[-1], flush=True)
    del model
write(out / "trajectory.csv", rows)
save(
    out / "validation.json",
    dict(
        sha256=used,
        parity=parity,
        checks="PASS keys, actions, feature and forecast parity, zero shift, unchanged auxiliary features and history/target deltas",
        seconds=time.monotonic() - start,
        peak_bytes=torch.cuda.max_memory_allocated(),
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        seed=0,
        epoch=5,
    ),
)

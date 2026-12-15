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
from gate import cache, folder
from diagnostics import models, W, get

parity = []
for m, i in [(m, 0) for m in models] + [
    (m, i) for i in [1, 2] for m in ("D7", "S7", "C7")
]:
    cp = folder(m, i) / "checkpoints/model_5.pth"
    cfgpath = cp.parent.parent / "hydra.yaml"
    check(cp)
    check(cfgpath)
    cfg = a.OmegaConf.load(cfgpath)
    model = (
        a.load_model(cp, cfg, int(cfg.num_action_repeat), torch.device("cpu"))
        .eval()
        .to("cuda")
    )
    assert model.concat_dim == 1 and model.forward_mode == (
        "residual" if int(m[1]) % 2 else "direct"
    )
    transform = a.hydra.utils.instantiate(cfg.env.dataset.transform)

    def pred(x):
        return model.visual_only(model.predict(x))[:, -1].mean(1)

    def apply(x, b):
        s = x.clone()
        s[..., :384] += b[:, :, None, :]
        assert torch.equal(x[..., 384:], s[..., 384:])
        return s

    tr = get(m, "train", i)["z"]
    radius = float(np.sqrt(((tr - tr.mean(0)) ** 2).sum(1).mean()))
    inputs = []
    err = 0.0
    for c in ("default", "redBlock"):
        ref = get(m, c, i)
        check(cache(m, i, c)[0])
        z = torch.cat([a.encode(model, transform, t, c, "cuda")["z"] for t in traces])
        assert z.shape == (15, 21, 1, 404)
        x = torch.stack([z[:, k - 2 : k + 1] for k in range(2, 20)], 1).flatten(0, 1)
        origin = x[:, 2, 0, :384]
        target = z[:, 3:, 0, :384].flatten(0, 1)
        p = pred(x)
        for k, v in [
            ("z", origin),
            ("next_z", target),
            ("predicted_delta", p - origin),
        ]:
            err = max(err, float(abs(v.cpu().numpy() - ref[k]).max()))
        assert err < 0.002
        inputs.append((x, origin, target, p))
    (h, d, yd, pd), (x, r, yr, pr) = inputs
    assert torch.equal(h[..., 384:], x[..., 384:])
    b = r - d
    hist = x[:, :, 0, :384] - h[:, :, 0, :384]
    const = apply(x, -b[:, None])
    frame = apply(x, -hist)
    torch.testing.assert_close(frame, h, rtol=0, atol=2e-6)
    torch.testing.assert_close(const.diff(dim=1), x.diff(dim=1), rtol=0, atol=4e-6)
    torch.testing.assert_close(frame[:, 2], const[:, 2], rtol=0, atol=2e-6)
    assert torch.equal(pred(apply(x, torch.zeros_like(hist))), pr)
    pa, pb = pred(const), pred(frame)
    torch.testing.assert_close(pb, pd, rtol=0, atol=0.0002)
    # No endpoint enters an input or transformation.
    result = dict(default=d, red=r, yd=yd, yr=yr, pd=pd, pr=pr, pa=pa, pb=pb, b=b)
    for name, u, v, t in [("red", x, pr, -b), ("default", h, pd, b)]:

        def discrepancy(shift):
            q = pred(apply(u, shift[:, None]))
            diff = q - (v + shift)
            torch.testing.assert_close(
                diff,
                (q - (u[:, 2, 0, :384] + shift)) - (v - u[:, 2, 0, :384]),
                atol=4e-6,
                rtol=0,
            )
            return diff.double().square().sum(-1)

        result[name + "_actual"] = discrepancy(t)
        length = t.norm(dim=-1, keepdim=True)
        assert length.min() > 1e-6
        result[name + "_equal"] = discrepancy(t / length * (radius * 0.1))
        if name == "red":
            torch.testing.assert_close(
                result[name + "_actual"],
                (pa + b - pr).double().square().sum(1),
                rtol=1e-4,
                atol=1e-7,
            )
        rng = torch.Generator().manual_seed(20261214)
        random = []
        for j in range(16):
            direction = torch.randn(384, generator=rng, device="cpu").cuda()
            random.append(
                discrepancy((0.1 * radius * direction / direction.norm()).expand_as(t))
            )
        result[name + "_random"] = torch.stack(random).mean(0)
    path = W / f"{m}_seed{i}.npz"
    np.savez(path, **{k: v.cpu().numpy() for k, v in result.items()})
    used[str(path)] = sha(path)
    parity.append(
        dict(
            model=m,
            seed=i,
            max_baseline_error=err,
            max_framewise_error=float(abs(pb - pd).max()),
        )
    )
    print(parity[-1], flush=True)
    del model
save(
    out / "inference.json",
    dict(
        files=used,
        parity=parity,
        seconds=time.monotonic() - start,
        peak_bytes=torch.cuda.max_memory_allocated(),
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        zero_offset="PASS",
        paired_auxiliaries="PASS",
        framewise="PASS",
        constant_history_delta="PASS",
        residual_identity="PASS",
    ),
)

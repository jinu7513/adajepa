import os, sys, subprocess, fcntl, time
from pathlib import Path

A = Path(__file__).resolve().parent
sys.path.insert(0, str(A.parent / "objective_appearance_dynamics_2026-12-14"))
from gate import B, ROOT, read, save, sha, write, np

sys.path.insert(0, str(ROOT))
import torch
from scripts import frozen_predictor_study as native
from omegaconf import OmegaConf

F = B / "matched_fresh_predictor_20261206"


def shifted(history, offset):
    x = history.clone()
    x[:, :, :384] -= offset[:, None, :]
    assert torch.equal(x[:, :, 384:], history[:, :, 384:])
    torch.testing.assert_close(
        x[:, :, :384].diff(dim=1), history[:, :, :384].diff(dim=1), rtol=0, atol=2e-6
    )
    return x


@torch.no_grad()
def predict(net, mode, x, bf16):
    pred = []
    for batch in x.split(128):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            p = native.predictor_output(net, batch, mode)[:, -1, :384]
        pred.append(p.float())
    return torch.cat(pred)


def main():
    start = time.monotonic()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    locks = []
    for k in ("shared-eval", "worker"):
        f = (B / f".{k}-gpu0.lock").open("r")
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        locks.append(f)
    assert not subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader"]
    ).strip()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    hashes = {}

    def pin(p, expected=None):
        h = sha(p)
        hashes[str(p)] = h
        if expected:
            assert h == expected

    for p in (
        F / "protocol.json",
        F / "cache/manifest.json",
        Path(native.__file__),
        A / "intervention.py",
        Path(sys.modules["gate"].__file__),
    ):
        pin(p)
    enc = read(F / "protocol.json")["encoders"]["C7"]
    cp = Path(enc["path"])
    pin(cp, enc["sha256"])
    cfgpath = cp.parent.parent / "hydra.yaml"
    pin(cfgpath)
    cfg = OmegaConf.load(cfgpath)
    bank = []
    for c in ("default", "redBlock"):
        p = F / "cache" / f"C7_val_{c}.npz"
        pin(p, read(F / "cache/manifest.json")["files"][str(p)])
        bank.append(dict(np.load(p)))
    clean, red = bank
    for k in ("pairs", "states", "actions"):
        np.testing.assert_array_equal(red[k], clean[k])
    assert len(red["pairs"]) == 1024 and len(np.unique(red["pairs"][:, 0])) == 21
    z0, z = [torch.tensor(b["z"], device="cuda") for b in bank]
    assert z.shape == (1024, 4, 404) and torch.equal(z0[:, :, 384:], z[:, :, 384:])
    x = z[:, :3]
    x0 = z0[:, :3]
    b = x[:, 2, :384] - x0[:, 2, :384]
    fixed = shifted(x, b)
    torch.testing.assert_close(fixed[:, 2, :384], x0[:, 2, :384], atol=1e-6, rtol=0)
    torch.testing.assert_close(
        (z[:, 3, :384] - b) - fixed[:, 2, :384],
        z[:, 3, :384] - x[:, 2, :384],
        atol=2e-6,
        rtol=0,
    )
    rows = []
    parity = []
    for mode in ["direct", "residual"]:
        for seed in range(3):
            d = F / "fits" / f"C7_{mode}_seed{seed}_n8192"
            p = d / "predictor_step10000.pt"
            pin(d / "complete.json")
            pin(p, read(d / "complete.json")["checkpoint_sha256"])
            pin(d / "metrics.json")
            payload = torch.load(p, map_location="cpu", weights_only=True)
            meta = payload["protocol"]
            assert (
                meta["encoder"],
                meta["mode"],
                meta["seed"],
                meta["n"],
                payload["step"],
            ) == ("C7", mode, seed, 8192, 10000)
            net = native.fresh(cfg, seed, "cuda").eval()
            net.load_state_dict(payload["predictor"], strict=True)
            for bf in (True, False):

                def pred(hist):
                    return predict(net, mode, hist, bf)

                base = pred(x)
                zero = torch.zeros_like(b)
                assert torch.equal(base, pred(shifted(x, zero)) + zero)
                for arm, out, t in [
                    ("default", pred(x0), z0),
                    ("redBlock", base, z),
                    ("offset", pred(fixed) + b, z),
                ]:

                    def sq(v):
                        return v.double().square().sum(1).cpu().numpy()

                    obs = sq(t[:, 3, :384] - t[:, 2, :384])
                    err = sq(out - t[:, 3, :384])
                    energy = sq(out - t[:, 2, :384])
                    q = err.sum() / obs.sum()
                    assert np.isfinite(q)
                    if bf and arm != "offset":
                        ref = next(
                            v["visual_over_copy"]
                            for v in read(d / "metrics.json")
                            if v["step"] == 10000 and v["color"] == arm
                        )
                        parity.append(
                            dict(
                                mode=mode,
                                seed=seed,
                                arm=arm,
                                ref=ref,
                                replay=q,
                                absolute_error=abs(q - ref),
                            )
                        )
                        print(parity[-1], flush=True)
                        assert abs(q - ref) < 1e-5
                    for ep in np.unique(red["pairs"][:, 0]):
                        mask = red["pairs"][:, 0] == ep
                        rows.append(
                            dict(
                                mode=mode,
                                seed=seed,
                                precision="bf16" if bf else "fp32",
                                arm=arm,
                                episode=ep,
                                n=mask.sum(),
                                obs=obs[mask].sum(),
                                err=err[mask].sum(),
                                energy=energy[mask].sum(),
                            )
                        )
    write(A / "trajectory.csv", rows)
    write(A / "parity.csv", parity)
    save(
        A / "validation.json",
        dict(
            checks="PASS paired IDs/states/actions/auxiliary channels, history and target deltas, zero offset identity, restored checkpoint, published Q",
            max_Q_error=max(v["absolute_error"] for v in parity),
            seconds=time.monotonic() - start,
            peak_bytes=torch.cuda.max_memory_allocated(),
            gpu=torch.cuda.get_device_name(),
            torch=torch.__version__,
            numpy=np.__version__,
            sha256=hashes,
            head=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
        ),
    )


if __name__ == "__main__":
    main()

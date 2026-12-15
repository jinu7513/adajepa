from offsets import F, B, W, D, sha, read, save, P
import os, fcntl, subprocess, sys, time, importlib.util, inspect

assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
locks = []
for key in ("shared-eval", "worker"):
    f = (B / f".{key}-gpu0.lock").open("r")
    fcntl.flock(f, fcntl.LOCK_EX)
    locks.append(f)
assert not subprocess.check_output(
    ["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader"]
).strip()
D.mkdir(exist_ok=True)
old = read(F / "protocol.json")
runner = F / "runner.py"
assert sha(runner) == old["pinned_files"][str(runner)]
spec = importlib.util.spec_from_file_location("matched", runner)
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)
r.DEST = D
cp = B / "D7/checkpoints/model_5.pth"
assert (
    sha(cp)
    == read(P.parent / "similarity_audit_2026-12-14/prepared.json")["files"][str(cp)]
)
assert sha(type(F)(old["reference"]["path"])) == old["reference"]["sha256"]
r.immutable(
    D / "protocol.json",
    dict(
        encoders={"D7": dict(path=str(cp), sha256=sha(cp))},
        reference=old["reference"],
        source_protocol=sha(F / "protocol.json"),
        runner=sha(runner),
        scope="Frozen D7 predictor only, 8192 same-color windows, 3 paired initializations, 10000 steps.",
    ),
)
# Retain native cache generation, changing only the encoder loop.
body = inspect.getsource(r.cache)
assert body.count("for e in ('C7','S7'):") == 1
body = body.replace("for e in ('C7','S7'):", "for e in ('D7',):")
exec(compile(body, "matched_cache", "exec"), r.__dict__)
if not (D / "cache/manifest.json").exists():
    print("Caching D7", flush=True)
    r.cache()
assert sha(D / "cache/nested_rows.json") == sha(F / "cache/nested_rows.json")
for p, h in read(D / "cache/manifest.json")["files"].items():
    assert r.digest(p) == h
for seed in range(3):
    for mode in ("direct", "residual"):
        cell = ("D7", mode, seed, 8192)
        name = r.name(cell)
        path = D / "fits" / name / "complete.json"
        if not path.exists():
            r.train(cell)
        info = read(path)
        for m in ("S7", "C7"):
            ref = read(F / "fits" / name.replace("D7", m) / "complete.json")
            for k in ("initial_predictor_hash", "schedule_digest", "steps", "state"):
                assert info[k] == ref[k]
        assert info["checkpoint_sha256"] == sha(path.parent / "predictor_step10000.pt")
        print("Validated", name, flush=True)
save(D / "validated.json", dict(fits=6))

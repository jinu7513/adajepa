import csv, fcntl, importlib.util, os, subprocess, sys, time, statistics, traceback
from pathlib import Path

Q = Path(__file__).resolve().parent
L = Path.home() / "adajepa-two-track"
B = L / "two_track_outputs/seed0_a5500/factorial16"
OUT = B / "joint_deployment_20261214"
TRAIN = B / "joint_training_seeds_20261205"


def runner(d):
    spec = importlib.util.spec_from_file_location(d, B / d / "runner.py")
    r = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(r)
    return r


base = runner("joint_deployment_seeds_20261204")
ood = runner("joint_ood_deployment_seeds_20261205")
read, save, sha = base.read, base.save, base.digest
models = ["D7", "S7", "C7", "D0"]
colors = ["default", "redBlock", "snp1", "snp5", "L"]
ev = list(range(100, 105))


def csvwrite(name, rows):
    p = Q / name
    tmp = p.with_suffix(".tmp")
    with tmp.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(p)


def prepare():
    refs = []
    targets = {}
    pin = {}
    old = {}
    runs = {}
    gates = {}
    for r in (base, ood):
        p = read(r.DEST / "protocol.json")
        assert sha(r.DEST / "runner.py") == p["runner_sha256"]
        assert p["settings"] == r.SETTINGS and p["epoch"] == 5
        for k, v in p["pinned_files"].items():
            assert pin.setdefault(k, v) == v
        pin[str(r.DEST / "runner.py")] = p["runner_sha256"]
        for t in p["cells"]:
            assert t["command"] == r.command(
                t["model_run"], t["color"], t["evaluation_seed"], t["output"]
            )
            old[t["model"]] = Path(t["model_run"])
        for t in read(r.DEST / "results.json")["cells"]:
            path = Path(t["path"])
            m, c, e = t["model"], t["color"], t["evaluation_seed"]
            x = r.terminal_outcomes(path)
            assert sum(x.values()) == t["successes"]
            target = r.physical_targets(path / "plan_targets.pkl")
            assert targets.setdefault(f"{c}_{e}", target) == target
            if e == 100:
                assert target == next(
                    z["physical_targets_sha256"]
                    for z in p["reused"]
                    if z["model"] == m and z["color"] == c
                )
            else:
                assert target == read(path / "complete.json")["physical_targets_sha256"]
            refs.append(
                dict(
                    model=m,
                    train=0,
                    color=c,
                    eval=e,
                    success=sum(x.values()),
                    tasks=50,
                    path=str(path),
                )
            )
    assert len(set((t["model"], t["color"], t["eval"]) for t in refs)) == 100
    for path, h in pin.items():
        assert sha(path) == h, path
    for m in models:
        for s in (0, 1, 2):
            d = TRAIN / f"seed{s}" / m if s else old[m]
            gates[f"{m}_{s}"] = read(d / "selection.json")["selected_epoch"]
            cp = d / "checkpoints/model_5.pth"
            if s:
                t = read(d / "complete.json")
                assert (t["state"], t["model"], t["training_seed"], t["epochs"]) == (
                    "complete",
                    m,
                    s,
                    5,
                )
                pin[str(cp)] = t["checkpoints"]["5"]["sha256"]
                pin[str(d / "hydra.yaml")] = sha(d / "hydra.yaml")
            assert sha(cp) == pin[str(cp)]
            runs[m, s] = d
    jobs = []
    for ms, cs in [
        (models[:3], colors[:2]),
        (["D0"], colors[:2]),
        (models, colors[2:]),
    ]:
        for e in ev:
            for c in cs:
                for s in (1, 2):
                    for m in ms:
                        key = f"{m}_train{s}_{c}_eval{e}"
                        jobs.append(
                            dict(
                                id=key,
                                model=m,
                                train=s,
                                color=c,
                                eval=e,
                                model_run=str(runs[m, s]),
                                physical=targets[f"{c}_{e}"],
                                selected_epoch=gates[f"{m}_{s}"],
                            )
                        )
    assert len(set(t["id"] for t in jobs)) == len(jobs) == 200
    base.immutable(
        Q / "protocol.json",
        dict(
            jobs=jobs, refs=refs, gates=gates, pins=pin, settings=base.SETTINGS, epoch=5
        ),
    )
    print("Validated all 100 reference cells and 8 additional checkpoints")


def active():
    p = read(Q / "protocol.json")
    p["jobs"] = [j for j in p["jobs"] if j["eval"] == 100]
    p["refs"] = [j for j in p["refs"] if j["eval"] == 100]
    assert len(p["jobs"]) == 40 and len(p["refs"]) == 20
    return p


def report(p):
    assert len(p["jobs"]) == 40 and all(t["eval"] == 100 for t in p["jobs"] + p["refs"])
    rows = list(p["refs"])
    done = set()
    elapsed = []
    for j in p["jobs"]:
        f = OUT / j["id"] / "complete.json"
        if not f.exists():
            continue
        t = read(f)
        assert (
            t["state"] == "complete"
            and t["job"] == j
            and t["protocol"] == sha(Q / "protocol.json")
        )
        rows.append(t["result"])
        done.add(j["id"])
        elapsed.append(t["seconds"])
    summary = []
    for m in models:
        for c in colors:
            a = dict(
                model=m,
                color=c,
                epoch=5,
                evaluation_seed=100,
                original_gate_epochs="/".join(
                    str(p["gates"][f"{m}_{s}"]) for s in range(3)
                ),
            )
            vals = []
            for s in range(3):
                b = [
                    t for t in rows if (t["model"], t["train"], t["color"]) == (m, s, c)
                ]
                assert len(set(t["eval"] for t in b)) == len(b)
                a[f"seed{s}_cells"] = len(b)
                a[f"seed{s}_pct"] = ""
                if len(b) == 1:
                    val = sum(t["success"] for t in b) * 2.0
                    vals.append(val)
                    a[f"seed{s}_pct"] = round(val, 2)
            a["mean_pct"] = round(statistics.mean(vals), 3) if len(vals) == 3 else ""
            a["seed_sd_pp"] = round(statistics.stdev(vals), 3) if len(vals) == 3 else ""
            summary.append(a)
    csvwrite("cells.csv", rows)
    csvwrite("summary.csv", summary)
    save(
        Q / "progress.json",
        dict(
            complete=len(done),
            total=40,
            evaluation_seed=100,
            validated_new_tasks=50 * len(done),
            average_seconds=statistics.mean(elapsed) if elapsed else None,
            updated=time.time(),
        ),
    )
    return done


def verify(p, j):
    for k, v in p["pins"].items():
        if (
            k.startswith(str(B) + "/")
            and not k.startswith(j["model_run"] + "/")
            and not k.endswith((".pkl", "runner.py"))
        ):
            continue
        assert sha(k) == v, k


def execute(p, j):
    assert j["eval"] == 100 and j in p["jobs"]
    d = OUT / j["id"]
    d.mkdir(exist_ok=True, parents=True)
    r = base if j["color"] in base.COLORS else ood
    verify(p, j)
    for n in range(1, 4):
        o = d / f"run{n}"
        if (o / "validated_failure.json").exists():
            continue
        args = r.command(j["model_run"], j["color"], j["eval"], o)
        try:
            if not o.exists():
                o.mkdir()
                start = time.time()
                save(
                    o / "execution.json",
                    dict(job=j, command=args, started=start, gpu=0),
                )
                save(
                    Q / "current.json",
                    dict(
                        state="running",
                        job=j,
                        output=str(o),
                        started=start,
                        pid=os.getpid(),
                    ),
                )
                with (o / "eval.log").open("w") as f:
                    rc = subprocess.run(
                        args,
                        cwd=L,
                        env=dict(
                            os.environ,
                            CUDA_VISIBLE_DEVICES="0",
                            WANDB_MODE="offline",
                            SDL_VIDEODRIVER="dummy",
                            OMP_NUM_THREADS="2",
                            OPENBLAS_NUM_THREADS="2",
                            MKL_NUM_THREADS="2",
                        ),
                        stdout=f,
                        stderr=subprocess.STDOUT,
                    ).returncode
                if rc:
                    raise RuntimeError(f"planner exited {rc}")
            info = read(o / "execution.json")
            assert info["command"] == args and info["job"] == j
            outcomes = r.terminal_outcomes(o)
            assert r.physical_targets(o / "plan_targets.pkl") == j["physical"]
            verify(p, j)
            result = dict(
                model=j["model"],
                train=j["train"],
                color=j["color"],
                eval=j["eval"],
                success=sum(outcomes.values()),
                tasks=50,
                path=str(o),
            )
            save(
                d / "complete.json",
                dict(
                    state="complete",
                    job=j,
                    protocol=sha(Q / "protocol.json"),
                    result=result,
                    outcomes=outcomes,
                    seconds=time.time() - info["started"],
                    checkpoint=p["pins"][
                        str(Path(j["model_run"]) / "checkpoints/model_5.pth")
                    ],
                ),
            )
            print(result, flush=True)
            return
        except Exception:
            traceback.print_exc()
            save(
                o / "validated_failure.json",
                dict(error=traceback.format_exc(), time=time.time()),
            )
            if n < 3:
                time.sleep(20)
    raise RuntimeError(j["id"])


def gpu():
    return subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            "0",
            "--query-compute-apps=pid",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).split()


def worker():
    locks = []
    for k in ("shared-eval", "worker"):
        f = (B / f".{k}-gpu0.lock").open("r")
        fcntl.flock(f, fcntl.LOCK_EX)
        locks.append(f)
    p = active()
    base.immutable(
        Q / "active_seed100.json",
        dict(
            evaluation_seed=100,
            models=models,
            colors=colors,
            training_seeds=[0, 1, 2],
            new_cells=[j["id"] for j in p["jobs"]],
            source_protocol=sha(Q / "protocol.json"),
        ),
    )
    done = report(p)
    # Adopt the already running seed-100 trial until it finishes.
    trial = read(Q / "trial.json")
    assert trial["job"] in p["jobs"]
    work = {}
    if trial["job"]["id"] not in done and Path(f"/proc/{trial['pid']}").exists():
        work[1] = (trial["job"], None)
        save(Q / "slot1.json", trial)
    queue = [
        j
        for j in p["jobs"]
        if j["id"] not in done and j not in [v[0] for v in work.values()]
    ]
    while queue or work:
        for idx, (j, child) in list(work.items()):
            if child is None:
                if Path(f"/proc/{trial['pid']}").exists():
                    continue
            elif child.poll() is None:
                continue
            done = report(p)
            if j["id"] not in done:
                raise RuntimeError(j["id"])
            del work[idx]
        if queue and len(work) < 2:
            owners = [read(Q / f"slot{k}.json")["pid"] for k in work]
            allowed = set()
            for pid in owners:
                path = Path(f"/proc/{pid}/task/{pid}/children")
                if path.exists():
                    allowed.update(path.read_text().split())
            if set(gpu()) <= allowed:
                idx = next(i for i in [0, 1] if i not in work)
                j = queue.pop(0)
                print(time.ctime(), idx, j["id"], flush=True)
                child = subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        str(Q / "deploy.py"),
                        "cell",
                        str(idx),
                        j["id"],
                    ],
                    cwd=Q,
                )
                save(
                    Q / f"slot{idx}.json",
                    dict(job=j, pid=child.pid, started=time.time()),
                )
                work[idx] = (j, child)
        save(
            Q / "current.json",
            dict(
                state="running" if queue or work else "complete",
                pid=os.getpid(),
                slots={str(i): read(Q / f"slot{i}.json") for i in work},
                queued=len(queue),
                evaluation_seed=100,
            ),
        )
        if queue or work:
            time.sleep(3)
    assert len(report(p)) == 40


if __name__ == "__main__":
    if sys.argv[1] == "run":
        worker()
    elif sys.argv[1] == "cell":
        slot, cid = sys.argv[2:]
        assert slot in ("0", "1") and os.environ["CUDA_VISIBLE_DEVICES"] == "0"
        assert Path(f"/proc/{os.getppid()}/cwd").resolve() == Q
        locks = subprocess.check_output(["lslocks", "-n", "-o", "PID,PATH"], text=True)
        for k in ("worker", "shared-eval"):
            assert any(
                a.split() == [str(os.getppid()), str(B / f".{k}-gpu0.lock")]
                for a in locks.splitlines()
            )
        p = active()
        job = next(j for j in p["jobs"] if j["id"] == cid)

        def save(path, value):
            if path == Q / "current.json":
                path = Q / f"slot{slot}.json"
            base.save(path, value)

        execute(p, job)

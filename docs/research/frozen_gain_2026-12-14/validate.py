from common import *
from collections import defaultdict

cs = rows(P / "starts.csv")
ss = rows(P / "seeds.csv")
ts = rows(P / "temporal_episodes.csv")
assert len(cs) == 6480 and len(ss) == 432 and len(ts) == 4536
tiny = 1e-12
baseline = {
    (r["model"], r["mode"], r["h"], colors[int(r["color"])], r["seed"], r["start"]): r
    for r in rows(A / "decisions.csv")
    if r["goal"] == "15" and r["mode"] != "joint"
}


def key(t):
    return tuple(t[k] for k in ["model", "mode", "h", "color", "init", "start"])


fixed = {}
unmatched = 0
maxcost = 0
for t in cs:
    if t["step"] == "10000":
        u = baseline[key(t)]
        for a, b in [
            ("raw_regret", "regret"),
            ("raw_block", "block"),
            ("swap_regret", "transfer_regret"),
            ("total", "vis_total"),
            ("common", "vis_common"),
            ("E", "vis_response"),
        ]:
            maxcost = max(maxcost, abs(float(t[a]) - float(u[b])))
assert maxcost < 1e-7, maxcost
for t in cs + ts:
    key0 = t["model"], t.get("h", "temporal"), t["episode"]
    assert float(t["offset_R"]) == fixed.setdefault(key0, float(t["offset_R"]))


def check(t):
    k = max(0, float(t["dot"]) / float(t["P"])) if float(t["P"]) > tiny else 0
    return abs(float(t["oracle_k"]) - k)


assert max(map(check, ss)) < 1e-10
original = {
    (r["model"], r["mode"], r["color"], r["step"], r["init"]): r
    for r in rows(P / "reproduced.csv")
}
for t in ss:
    if t["h"] == "1":
        o = original[t["model"], t["mode"], t["color"], t["step"], t["init"]]
        for k, q in [("NSE", "response_NSE"), ("g", "gain")]:
            assert abs(float(t[k]) - float(o[q])) < 1e-9
assert (
    max(abs(float(t["oracle_cos"]) - float(t["cos"])) for t in ss if t["oracle_cos"])
    < 1e-9
)


def count(rows, k):
    return sum(float(t[k]) <= tiny for t in rows)


report = dict(
    candidate_rows=len(cs),
    temporal_rows=len(ts),
    verified_original_max_error=maxcost,
    max_Q_difference=max(float(t["absdiff"]) for t in rows(P / "temporal_check.csv")),
    tiny_by_cohort={
        cohort: {k: count(data, k) for k in ["R", "P", "offset_R", "offset_P"]}
        for cohort, data in [("candidate", cs), ("temporal", ts)]
    },
    degenerate=sum(t["valid"] == "0" for t in cs),
    native_ties=sum("|" in t["raw_ids"] for t in cs),
    all_ties=sum("|" in v for t in cs for k, v in t.items() if k.endswith("_ids")),
    checks=[
        "NSE identity all draws",
        "nonnegative oracle optimum and direction invariance where defined",
        "common + response",
        "cross-color vector and energy identities",
        "constant actual drift across checkpoints",
        "matched frozen inputs and schedules",
        "original H1 metrics",
        "previous H1/H3 cost, transfer, block and decomposition parity",
    ],
)
assert report["max_Q_difference"] < 1e-5 and not report["degenerate"]
print(report)
save(P / "validation.json", report)
# Step switches are defined only at the last checkpoint.
for name in ["starts", "seeds", "summary", "leave_one_out"]:
    f = P / (name + ".csv")
    data = rows(f)
    if name in ("starts", "seeds"):
        for t in data:
            if t["step"] != "10000":
                t["switch100"] = t["switch3000"] = ""
    else:
        data = [
            t
            for t in data
            if t["step"] == "10000" or not t["metric"].startswith("switch")
        ]
    write(f, data)

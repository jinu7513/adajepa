from offsets import *

rec = []
for m in ["D7", "S7", "C7"]:
    for i in range(3):
        path = W.parent / f"similarity_cache_20261214/{m}_{i}.npz"
        check(
            path,
            read(P.parent / "similarity_audit_2026-12-14/prepared.json")["files"][
                str(path)
            ],
        )
        with np.load(path) as f:
            z = np.stack([f[c] for c in ["tr", "blue", "green"]]).astype(float)
        assert z.shape == (3, 864, 384)
        r = en(center(z[0]))
        v = en(z - z.mean(0)) / r
        err = []
        for a in range(3):
            choices = np.delete(z, a, axis=0)
            err.append(en(choices - choices.mean(0)) / r)
        np.testing.assert_allclose(np.mean(err), 0.75 * v)
        rec.append(
            dict(
                model=m,
                seed=i,
                train_color_variance=v,
                uniform_cross_target_variance=np.mean(err),
                same_target_variance=0,
            )
        )
    print(
        m, np.mean([t["uniform_cross_target_variance"] for t in rec if t["model"] == m])
    )
write(P / "pairing.csv", rec)

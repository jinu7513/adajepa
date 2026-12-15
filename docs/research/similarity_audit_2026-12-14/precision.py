"""Compare the historical candidate feature cache with both cuDNN modes."""

from pathlib import Path
import sys

P = Path(__file__).resolve().parent
sys.path.insert(0, str(P.parent / "oracle_equivariance_2026-12-14"))
import gpu as g
from gpu import a, torch, np, read, write, sha
from gate import folder

checks = []
for m in ("D7", "S7", "C7", "C5", "C6"):
    model, transform = g.load(m)
    for allow in (False, True):
        torch.backends.cudnn.allow_tf32 = allow
        errors = []
        squared = []
        for j, b in enumerate(g.traces):
            p = (
                g.W.parent
                / "reports/mechanism_analysis_20261202_v1/cache"
                / f"{m}_h1_start_{j:03}_redBlock.npz"
            )
            with np.load(p) as f:
                y = f["y"][:, :384] * np.sqrt(384)
            u = g.tensor_obs(b["future"][:, 1, None], b["end"][:, None], transform)
            v = (
                model.encode_obs({k: t.cuda() for k, t in u.items()})["visual"][:, 0, 0]
                .cpu()
                .numpy()
            )
            errors.append(abs(v - y).max())
            squared.append(((v - y) ** 2).mean())
        checks.append(
            dict(
                model=m,
                tf32=allow,
                max_error=max(errors),
                rms=np.sqrt(np.mean(squared)),
            )
        )
        print(checks[-1], flush=True)
    del model
write(P / "precision.csv", checks)

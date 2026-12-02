"""Complete same-loss residual pair coverage with two additional frozen checkpoints."""
from pathlib import Path
import p1
p1.ROOT=Path(__file__).resolve().parent/'p3_candidates'
p1.ROOT.mkdir(exist_ok=True)
p1.MODELS=['C4','D6']
if __name__=='__main__':p1.main()

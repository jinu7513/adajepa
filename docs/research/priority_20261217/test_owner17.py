"""Exercise controller publication and ownership validation without touching live manifests or devices."""
from paths17 import *
import tempfile
import zero17 as z
with tempfile.TemporaryDirectory() as d,contextlib.ExitStack() as stack:
 root=Path(d)
 z.N=z.Y=z.Z=z.V=z.B=root
 z.n.M=root/'manifest.json';z.r.M=root/'review.json'
 z.n.morning=lambda q:None
 z.r.N=root;z.r.V=root
 for mod in [z.n,z.r]:mod.Q['pid']=os.getpid()
 z.publish('admitted')
 fds=[lock17(stack,root/p) for p in ['.worker.lock','.reviewer.lock','.shared-eval-gpu0.lock','.worker-gpu0.lock']]
 assert z.reserved(fds)
 print('GPU0 cross-queue PID and four-lock contract verified')

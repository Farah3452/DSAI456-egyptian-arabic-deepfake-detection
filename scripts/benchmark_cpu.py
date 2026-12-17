"""Time AASIST inference/training on CPU to size the evaluation and training budget."""
import sys, time, torch
sys.path.insert(0, sys.argv[1])
from dfd.common import build_model, NB_SAMP
torch.set_num_threads(int(sys.argv[3]) if len(sys.argv) > 3 else 4)
m = build_model(sys.argv[2]).eval()
x = torch.randn(32, NB_SAMP)
with torch.no_grad():
    m(x[:2]); t = time.time(); m(x); print(f"inference: {(time.time()-t)/32*1000:.1f} ms/clip")
m.train(); t = time.time(); _, o = m(x[:16]); o.sum().backward(); print(f"train: {(time.time()-t)/16*1000:.1f} ms/clip")
from dfd.lcnn import LFCCLCNN
l = LFCCLCNN().eval()
print("lcnn params", sum(p.numel() for p in l.parameters()))
with torch.no_grad():
    l(x[:2]); t = time.time(); l(x); print(f"lcnn inference: {(time.time()-t)/32*1000:.1f} ms/clip")
l.train(); t = time.time(); _, o = l(x); o.sum().backward(); print(f"lcnn train: {(time.time()-t)/32*1000:.1f} ms/clip")

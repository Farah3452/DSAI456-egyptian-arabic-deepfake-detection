"""Pre-compute frozen XLS-R layer statistics for every clip in the manifest (4 s, same cropping as eval).
Usage: PYTHONPATH=src python scripts/extract_xlsr_features.py DATA_ROOT OUT.pt"""
import sys, time, numpy as np, torch
from dfd.common import ROOT, fix_length, load_wav, set_seed
from dfd.data import load_manifest
from dfd.w2v import build_frontend, layer_stats
import os
set_seed(1234); torch.set_num_threads(4)
m = load_manifest(sys.argv[1])
fe = build_frontend(os.path.join(ROOT, "weights"))
feats, t0 = {}, time.time()
paths = list(m.path)
for i in range(0, len(paths), 8):
    batch = paths[i:i + 8]
    x = torch.from_numpy(np.stack([fix_length(load_wav(os.path.join(sys.argv[1], p))) for p in batch]))
    for p, s in zip(batch, layer_stats(fe, x)):
        feats[p] = s.half()
    if i % 400 == 0:
        print(i, f"{(time.time()-t0)/(i+8):.2f} s/clip", flush=True)
torch.save(feats, sys.argv[2]); print("done", len(feats))

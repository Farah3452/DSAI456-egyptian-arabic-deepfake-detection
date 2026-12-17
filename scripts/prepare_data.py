"""Build data/manifest.csv and copy the locked test clips into data/test/.

Every fake clip is linked to the real Casablanca clip whose transcript (and, for cloning systems,
voice) it was made from, so it inherits that clip's episode and split. Generators are then routed
to splits as in the proposal:
    train : real + xtts2 + vits            (train episodes)
    val   : real + artst                   (val episodes; model selection / early stopping)
    test  : real + xtts2 + vits  -> Test A (unseen speakers, seen generators)
            real + fishspeech + mms -> Test B (unseen speakers, unseen generators)

Usage: python scripts/prepare_data.py DATA_ROOT --fake GEN=DIR=MAP.csv [--fake ...]
MAP.csv has columns file (relative to DIR) and src (real file name in DATA_ROOT/real).
"""
import argparse, os, shutil
import numpy as np, pandas as pd, soundfile as sf, torch, torchaudio

ROUTE = {"train": {"bonafide", "xtts2", "vits"}, "val": {"bonafide", "artst"},
         "test": {"bonafide", "xtts2", "vits", "fishspeech", "mms"}}

ap = argparse.ArgumentParser()
ap.add_argument("root"); ap.add_argument("--fake", action="append", default=[])
a = ap.parse_args()
real = pd.read_csv(os.path.join(a.root, "real", "meta.csv"))
real["episode"] = real.seg_id.str.split("_").str[0]
spl = pd.read_csv(os.path.join(a.root, "episode_splits.csv"), dtype={"episode": str})
real = real.merge(spl[["episode", "split"]], on="episode")
real = real[~real.transcription.astype(str).str.fullmatch(r"\s*\[[^\]]*\]\s*")]  # drop [Music]-only clips
info = real.set_index("file")
rows = [dict(path=f"real/{f}", label=1, generator="bonafide", src=f) for f in real.file]
for spec in a.fake:
    gen, d, mp = spec.split("=")
    mp = pd.read_csv(mp)
    for f, s in zip(mp.file, mp.src):
        if s in info.index:
            rows.append(dict(path=os.path.relpath(os.path.join(d, f), a.root), label=0, generator=gen, src=s))
m = pd.DataFrame(rows)
m = m.join(info[["episode", "split", "gender", "transcription"]], on="src")
m = m[[g in ROUTE[s] for g, s in zip(m.generator, m.split)]].reset_index(drop=True)

# resample fakes to 16 kHz mono PCM if needed; record durations
dur = []
for i, p in enumerate(m.path):
    full = os.path.join(a.root, p)
    x, sr = sf.read(full, dtype="float32", always_2d=True); x = x.mean(1)
    if sr != 16000:
        x = torchaudio.functional.resample(torch.from_numpy(x), sr, 16000).numpy()
        sf.write(full, x, 16000, subtype="PCM_16")
    dur.append(len(x) / 16000)
m["duration"] = dur

# copy the test clips into data/test so the evaluation image only carries the locked test set
test = m.split == "test"
for p in m.path[test]:
    dst = os.path.join(a.root, "test", p)
    os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.copyfile(os.path.join(a.root, p), dst)
m.loc[test, "path"] = "test/" + m.path[test]
m.to_csv(os.path.join(a.root, "manifest.csv"), index=False)
print(pd.crosstab(m.generator, m.split, margins=True))

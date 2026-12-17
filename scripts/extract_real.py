import io, glob, os, sys
import pyarrow.parquet as pq, soundfile as sf, numpy as np, torch, torchaudio, pandas as pd
out = sys.argv[2]; rows=[]
for f in sorted(glob.glob(sys.argv[1] + '/*.parquet')):
    split = os.path.basename(f).split('-')[0]
    t = pq.read_table(f).to_pandas()
    for _, r in t.iterrows():
        wav, sr = sf.read(io.BytesIO(r['audio']['bytes']), dtype='float32')
        if wav.ndim > 1: wav = wav.mean(1)
        if sr != 16000:
            wav = torchaudio.functional.resample(torch.from_numpy(wav), sr, 16000).numpy()
        name = f"{split}_{r['seg_id']}.wav"
        sf.write(os.path.join(out, name), wav, 16000, subtype='PCM_16')
        rows.append(dict(file=name, cas_split=split, seg_id=r['seg_id'], episode=r['seg_id'].split('_')[0],
                         transcription=r['transcription'], gender=r['gender'], duration=len(wav)/16000, orig_sr=sr))
pd.DataFrame(rows).to_csv(os.path.join(out, 'meta.csv'), index=False)
print(len(rows))

import os, sys, torch, pandas as pd, soundfile as sf, re
from transformers import VitsModel, AutoTokenizer
torch.set_num_threads(4)
meta = pd.read_csv(sys.argv[1]); out = sys.argv[2]
tok = AutoTokenizer.from_pretrained('facebook/mms-tts-ara'); m = VitsModel.from_pretrained('facebook/mms-tts-ara').eval()
rows = []
limit = int(sys.argv[3]) if len(sys.argv) > 3 else 10**9; made = 0
for i, r in meta.iterrows():
    text = re.sub(r'\[[^\]]*\]', ' ', str(r['transcription'])).strip()
    if len(re.sub(r'[^؀-ۿ]', '', text)) < 2: continue
    text = text[:160]  # cap length: long inputs exhaust memory
    name = 'mms_' + r['file']
    if not os.path.exists(os.path.join(out, name)):
        torch.manual_seed(1000 + i)
        ids = tok(text, return_tensors='pt')
        if ids.input_ids.shape[1] < 2: continue
        with torch.no_grad(): w = m(**ids).waveform[0].numpy()
        sf.write(os.path.join(out, name), w, 16000, subtype='PCM_16')
        made += 1
        if made >= limit: print('limit reached'); sys.exit(3)  # restart process: VITS inference leaks memory
    rows.append(dict(file=name, src=r['file']))
    if i % 100 == 0: print(i, flush=True)
pd.DataFrame(rows).to_csv(os.path.join(out, 'meta.csv'), index=False); print('done', len(rows))

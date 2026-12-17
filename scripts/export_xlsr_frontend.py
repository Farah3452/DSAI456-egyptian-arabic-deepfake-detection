"""Cut facebook/wav2vec2-xls-r-300m to its first 8 layers and save it (fp16) + its config into weights/."""
import json, os, sys, torch
from transformers import Wav2Vec2Model
out = sys.argv[1]
m = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-xls-r-300m")
m.encoder.layers = m.encoder.layers[:8]
m.config.num_hidden_layers = 8
cfg = m.config.to_dict(); cfg.pop("transformers_version", None)
json.dump(cfg, open(os.path.join(out, "xlsr8_config.json"), "w"), indent=1)
state = {k: v.half() for k, v in m.state_dict().items()}
parts, size = [{}, {}, {}], [0, 0, 0]  # 3 files, each under GitHub's 100 MB limit
for k, v in state.items():
    i = size.index(min(size)); parts[i][k] = v; size[i] += v.numel()
for i, p in enumerate(parts):
    torch.save(p, os.path.join(out, f"xlsr8_frontend_fp16_part{i}.pth"))
print(sum(p.numel() for p in m.parameters()) / 1e6, "M params")

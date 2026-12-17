"""wav2vec 2.0 / XLS-R detector (Babu et al., 2022; Tak et al., 2022 style front-end).

Front-end: facebook/wav2vec2-xls-r-300m (multilingual, 128 languages incl. Arabic), frozen and cut to its
first 8 transformer layers. That keeps CPU inference practical, and lower and middle layers carry most of the
spoofing cues. Back-end: learnable softmax weights over the 9 hidden states (CNN output + 8 layers),
mean+std pooling over time, then a small MLP. Only the back-end is trained.
"""
import json
import os

import torch
import torch.nn as nn
from transformers import Wav2Vec2Config, Wav2Vec2Model

N_LAYERS = 8
DIM = 1024


def build_frontend(weights_dir: str) -> Wav2Vec2Model:
    cfg = Wav2Vec2Config(**json.load(open(os.path.join(weights_dir, "xlsr8_config.json"))))
    m = Wav2Vec2Model(cfg)
    state = {}  # stored in 3 parts so every file stays under GitHub's 100 MB limit
    for i in range(3):
        state.update(torch.load(os.path.join(weights_dir, f"xlsr8_frontend_fp16_part{i}.pth"), map_location="cpu", weights_only=True))
    m.load_state_dict({k: v.float() for k, v in state.items()})
    return m.eval()


@torch.no_grad()
def layer_stats(frontend: Wav2Vec2Model, wav: torch.Tensor) -> torch.Tensor:
    """wav (B, T) at 16 kHz -> (B, 9, 2*DIM): per-layer mean and std over time."""
    wav = (wav - wav.mean(1, keepdim=True)) / (wav.std(1, keepdim=True) + 1e-7)
    hs = frontend(wav, output_hidden_states=True).hidden_states       # 9 x (B, T', DIM)
    h = torch.stack(hs, 1)                                              # (B, 9, T', DIM)
    return torch.cat([h.mean(2), h.std(2)], -1)


class XLSRHead(nn.Module):
    def __init__(self, n_states=N_LAYERS + 1, dim=2 * DIM):
        super().__init__()
        self.layer_w = nn.Parameter(torch.zeros(n_states))
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(0.2), nn.Linear(dim, 256), nn.GELU(),
                                 nn.Dropout(0.3), nn.Linear(256, 2))

    def forward(self, stats):                                           # (B, 9, 2*DIM)
        x = (torch.softmax(self.layer_w, 0)[None, :, None] * stats).sum(1)
        return x, self.net(x)


class XLSRDetector(nn.Module):
    """Front-end + head, used for evaluation and the web demo (same call signature as the other models)."""
    def __init__(self, weights_dir: str, head_file: str = "xlsr_head_egyptian.pth"):
        super().__init__()
        self.frontend = build_frontend(weights_dir)
        self.head = XLSRHead()
        self.head.load_state_dict(torch.load(os.path.join(weights_dir, head_file), map_location="cpu", weights_only=True))
        self.eval()

    def forward(self, wav):
        return self.head(layer_stats(self.frontend, wav))

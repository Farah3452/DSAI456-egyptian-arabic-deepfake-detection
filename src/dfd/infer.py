"""Inference for arbitrary-length audio (used by the web demo).

The clip is resampled to 16 kHz mono, peak-normalised, cut into 4.04 s windows with a 2 s hop, and each
window is scored. The clip score is the mean window score. Confidence is a logistic function of the score
relative to the threshold chosen on the validation set, so 50% sits exactly at the decision boundary.
"""
import io
import json
import os

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF

from .common import NB_SAMP, ROOT, SR, build_model
from .explain import gradcam_lcnn
from .lcnn import LFCCLCNN

W = os.path.join(ROOT, "weights")
HOP = 2 * SR

MODEL_INFO = {
    "lcnn": ("LFCC-LCNN", "lcnn_egyptian.pth", "lcnn_egyptian_history.json"),
    "aasist_ft": ("AASIST fine-tuned", "aasist_egyptian.pth", "aasist_egyptian_history.json"),
    "xlsr": ("wav2vec 2.0 XLS-R + MLP", "xlsr_head_egyptian.pth", "xlsr_head_egyptian_history.json"),
    "aasist_zs": ("AASIST zero-shot (English ASVspoof)", "aasist_asvspoof19_pretrained.pth", None),
}


def read_audio(data: bytes) -> np.ndarray:
    wav, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    wav = wav.mean(1)
    if sr != SR:
        wav = AF.resample(torch.from_numpy(wav), sr, SR).numpy()
    peak = np.abs(wav).max()
    return (wav / peak * 0.95 if peak > 0 else wav).astype(np.float32)


def windows(wav: np.ndarray):
    if len(wav) <= NB_SAMP:
        reps = int(np.ceil(NB_SAMP / max(len(wav), 1)))
        return [np.tile(wav, reps)[:NB_SAMP]], [0]
    starts = list(range(0, len(wav) - NB_SAMP + 1, HOP))
    if starts[-1] + NB_SAMP < len(wav):
        starts.append(len(wav) - NB_SAMP)
    return [wav[s:s + NB_SAMP] for s in starts], starts


class Detector:
    def __init__(self, key: str):
        self.key = key
        self.name, wfile, hfile = MODEL_INFO[key]
        self.threshold = json.load(open(os.path.join(W, hfile))).get("val_threshold", 0.0) if hfile else 0.0
        if key == "lcnn":
            self.model = LFCCLCNN()
            self.model.load_state_dict(torch.load(os.path.join(W, wfile), map_location="cpu", weights_only=True))
        elif key == "xlsr":
            from .w2v import XLSRDetector
            self.model = XLSRDetector(W, wfile)
        else:
            self.model = build_model(os.path.join(W, wfile))
        self.model.eval()

    @torch.no_grad()
    def window_scores(self, wins):
        x = torch.from_numpy(np.stack(wins))
        out = [self.model(x[i:i + 4])[1] for i in range(0, len(x), 4)]
        lo = torch.cat(out)
        return (lo[:, 1] - lo[:, 0]).numpy()

    def predict(self, wav: np.ndarray) -> dict:
        wins, starts = windows(wav)
        s = self.window_scores(wins)
        score = float(s.mean())
        p_fake = float(1 / (1 + np.exp(score - self.threshold)))
        return dict(model=self.name, score=score, p_fake=p_fake, verdict="FAKE" if p_fake >= 0.5 else "REAL",
                    window_starts=[st / SR for st in starts],
                    window_p_fake=(1 / (1 + np.exp(s - self.threshold))).tolist())

    def heatmap(self, wav: np.ndarray, frame_hop=0.01):
        """LCNN only: Grad-CAM 'fake' evidence over time (and the time-frequency map of each window)."""
        assert self.key == "lcnn"
        wins, starts = windows(wav)
        n = max(len(wav), NB_SAMP)
        total = np.zeros(int(n / SR / frame_hop) + 1); count = np.zeros_like(total)
        maps = []
        for w_, st in zip(wins, starts):
            feat, cam = gradcam_lcnn(self.model, torch.from_numpy(w_))
            prof = cam.mean(0)
            i0 = int(st / SR / frame_hop)
            j = min(len(prof), len(total) - i0)
            total[i0:i0 + j] += prof[:j]; count[i0:i0 + j] += 1
            maps.append((feat, cam))
        prof = total / np.maximum(count, 1)
        if len(wav) < NB_SAMP:
            prof = prof[: int(len(wav) / SR / frame_hop) + 1]
        return prof, maps

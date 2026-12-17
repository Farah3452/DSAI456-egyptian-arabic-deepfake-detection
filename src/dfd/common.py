"""Shared helpers: seeding, audio loading, model construction."""
import json
import os
import random

import numpy as np
import soundfile as sf
import torch

from .aasist import Model as AASIST

SR = 16000
NB_SAMP = 64600  # ~4.04 s, the AASIST input length
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def set_seed(seed: int = 1234) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))


def load_wav(path: str) -> np.ndarray:
    wav, sr = sf.read(path, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(1)
    assert sr == SR, f"{path}: expected {SR} Hz, got {sr}"
    peak = np.abs(wav).max()
    if peak > 0:  # peak-normalise so loudness cannot be a shortcut
        wav = wav / peak * 0.95
    return wav


def fix_length(wav: np.ndarray, n: int = NB_SAMP, rng: np.random.Generator | None = None) -> np.ndarray:
    """Repeat-pad short clips; crop long ones (random crop if rng given, else from the start)."""
    if len(wav) >= n:
        start = 0 if rng is None else int(rng.integers(0, len(wav) - n + 1))
        return wav[start:start + n]
    reps = int(np.ceil(n / max(len(wav), 1)))
    return np.tile(wav, reps)[:n]


def build_model(weights: str | None = None) -> torch.nn.Module:
    cfg = json.load(open(os.path.join(ROOT, "configs", "aasist.json")))["model_config"]
    model = AASIST(cfg)
    if weights:
        state = torch.load(weights, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
    return model

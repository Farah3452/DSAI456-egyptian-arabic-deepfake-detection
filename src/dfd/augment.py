"""Training-time augmentation (proposal Sec. 6): phone-codec simulation, noise, volume.
Also the deterministic 'telephone' channel used for the robustness test."""
import numpy as np
import torch
import torchaudio.functional as AF

SR = 16000


def telephone(wav: np.ndarray) -> np.ndarray:
    """Narrow-band phone channel: 16 kHz -> 8 kHz, G.711 mu-law 8-bit, -> 16 kHz.
    Deterministic, so the robustness numbers are reproducible."""
    x = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))
    x = AF.resample(x, SR, 8000)
    x = AF.mu_law_decoding(AF.mu_law_encoding(x.clamp(-1, 1), 256), 256)
    x = AF.resample(x, 8000, SR)
    return x.numpy()[: len(wav)].astype(np.float32)


def augment(wav: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if rng.random() < 0.3:
        wav = telephone(wav)
    if rng.random() < 0.5:  # additive white noise at 15-40 dB SNR
        snr = rng.uniform(15, 40)
        p = np.mean(wav ** 2) + 1e-8
        wav = wav + rng.normal(0, np.sqrt(p / 10 ** (snr / 10)), size=wav.shape).astype(np.float32)
    if rng.random() < 0.5:  # volume change
        wav = wav * rng.uniform(0.3, 1.0)
    return wav.astype(np.float32)

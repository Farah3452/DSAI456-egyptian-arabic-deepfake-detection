"""Manifest loading. manifest.csv columns: path, label (1 real / 0 fake), generator, episode, split."""
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .augment import augment, telephone
from .common import NB_SAMP, fix_length, load_wav

TEST_A_GENS = ["bonafide", "xtts2", "vits"]          # generators seen in training
TEST_B_GENS = ["bonafide", "fishspeech", "mms"]      # generators never seen


def load_manifest(data_root: str) -> pd.DataFrame:
    m = pd.read_csv(os.path.join(data_root, "manifest.csv"))
    m["abspath"] = [os.path.join(data_root, p) for p in m.path]
    return m


def test_sets(m: pd.DataFrame) -> dict:
    t = m[m.split == "test"]
    return {"Test A (unseen speakers, seen generators)": t[t.generator.isin(TEST_A_GENS)],
            "Test B (unseen speakers, unseen generators)": t[t.generator.isin(TEST_B_GENS)]}


class AudioSet(Dataset):
    def __init__(self, df, train=False, n_samp=NB_SAMP, seed=0, channel=None):
        self.df = df.reset_index(drop=True)
        self.train, self.n_samp, self.channel = train, n_samp, channel
        self.wavs = [load_wav(p) for p in self.df.abspath]
        self.seed, self.epoch = seed, 0

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        wav = self.wavs[i]
        if self.train:
            rng = np.random.default_rng((self.seed, self.epoch, i))
            wav = augment(fix_length(wav, self.n_samp, rng), rng)
        else:
            wav = fix_length(wav, self.n_samp)
            if self.channel == "telephone":
                wav = telephone(wav)
        return torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32)), int(self.df.label[i])

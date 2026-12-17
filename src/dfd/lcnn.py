"""LFCC front-end + Light CNN (LCNN) back-end, after the ASVspoof 2021 LFCC-LCNN baseline
(Wang & Yamagishi, 2021). Small and fast enough to evaluate thousands of clips on a laptop CPU."""
import torch
import torch.nn as nn
import torchaudio


class MaxFeatureMap(nn.Module):
    def forward(self, x):
        a, b = x.chunk(2, dim=1)
        return torch.max(a, b)


def mfm_conv(cin, cout, k, s=1, p=0):
    return nn.Sequential(nn.Conv2d(cin, 2 * cout, k, s, p), MaxFeatureMap())


class LFCCLCNN(nn.Module):
    def __init__(self, sr=16000, n_lfcc=20):
        super().__init__()
        self.lfcc = torchaudio.transforms.LFCC(
            sample_rate=sr, n_filter=20, n_lfcc=n_lfcc, log_lf=True,
            speckwargs={"n_fft": 512, "win_length": 320, "hop_length": 160, "center": False})
        self.n_lfcc = n_lfcc
        self.net = nn.Sequential(
            mfm_conv(1, 32, 5, 1, 2), nn.MaxPool2d(2, 2),
            mfm_conv(32, 32, 1), nn.BatchNorm2d(32), mfm_conv(32, 48, 3, 1, 1),
            nn.MaxPool2d(2, 2), nn.BatchNorm2d(48),
            mfm_conv(48, 48, 1), nn.BatchNorm2d(48), mfm_conv(48, 64, 3, 1, 1),
            nn.MaxPool2d(2, 2),
            mfm_conv(64, 64, 1), nn.BatchNorm2d(64), mfm_conv(64, 32, 3, 1, 1), nn.BatchNorm2d(32),
            mfm_conv(32, 32, 1), nn.BatchNorm2d(32), mfm_conv(32, 32, 3, 1, 1),
            nn.MaxPool2d(2, 2),
        )
        self.drop = nn.Dropout(0.5)
        self.out = nn.Linear(32 * (3 * n_lfcc // 16), 2)

    def features(self, wav):
        x = self.lfcc(wav)                               # (B, n_lfcc, T)
        d1 = torchaudio.functional.compute_deltas(x)
        d2 = torchaudio.functional.compute_deltas(d1)
        x = torch.cat([x, d1, d2], dim=1)                # (B, 3*n_lfcc, T)
        x = (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-5)
        return x.unsqueeze(1)                            # (B, 1, F, T)

    def forward(self, wav):
        fmap = self.net(self.features(wav))              # (B, 32, F', T')
        emb = fmap.mean(-1).flatten(1)                   # average over time
        return emb, self.out(self.drop(emb))

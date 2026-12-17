"""Equal Error Rate and bootstrap confidence intervals. Scores: higher = more likely bona fide."""
import numpy as np
from sklearn.metrics import roc_curve


def eer(labels, scores):
    """labels: 1 = bona fide (real), 0 = spoof (fake). Returns (eer, threshold)."""
    labels = np.asarray(labels); scores = np.asarray(scores)
    fpr, tpr, thr = roc_curve(labels, scores, pos_label=1)
    fnr = 1 - tpr  # real rejected as fake
    i = np.nanargmin(np.abs(fnr - fpr))  # fpr = fake accepted as real
    return float((fpr[i] + fnr[i]) / 2), float(thr[i])


def eer_ci(labels, scores, n_boot=1000, seed=0, alpha=0.05):
    """Percentile bootstrap CI, resampling real and fake clips separately."""
    labels = np.asarray(labels); scores = np.asarray(scores)
    rng = np.random.default_rng(seed)
    pos, neg = np.where(labels == 1)[0], np.where(labels == 0)[0]
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        vals.append(eer(labels[idx], scores[idx])[0])
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)

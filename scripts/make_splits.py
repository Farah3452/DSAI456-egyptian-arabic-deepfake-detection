"""Assign each Casablanca Egyptian episode (seg_id prefix, our speaker proxy) to train/val/test.
All clips of an episode, real and every fake derived from it, share the episode's split.
Usage: python scripts/make_splits.py data/real/meta.csv data/episode_splits.csv"""
import sys
import numpy as np, pandas as pd

meta = pd.read_csv(sys.argv[1])
meta["episode"] = meta.seg_id.str.split("_").str[0]  # same prefix in both Casablanca splits treated as one episode (conservative)
eps = meta.groupby("episode").size().sample(frac=1, random_state=1234)
cum = eps.cumsum() / eps.sum()
split = np.where(cum <= 0.60, "train", np.where(cum <= 0.75, "val", "test"))
out = pd.DataFrame({"episode": eps.index, "split": split, "n_clips": eps.values})
out.to_csv(sys.argv[2], index=False)
print(out.groupby("split").agg(episodes=("episode", "size"), clips=("n_clips", "sum")))

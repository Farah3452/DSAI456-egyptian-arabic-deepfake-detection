"""Train a detector on the Egyptian training split. Never touches the test split.
Usage: python -m dfd.train --model lcnn|aasist --data data --out weights/NAME.pth"""
import argparse, json, os, time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .common import NB_SAMP, ROOT, build_model, set_seed
from .data import AudioSet, load_manifest
from .lcnn import LFCCLCNN
from .metrics import eer


@torch.no_grad()
def score(model, loader):
    model.eval(); out, labs, loss = [], [], 0.0
    for x, y in loader:
        _, logits = model(x)
        loss += F.cross_entropy(logits, y, reduction="sum").item()
        out.append((logits[:, 1] - logits[:, 0]).numpy()); labs.append(y.numpy())
    s, l = np.concatenate(out), np.concatenate(labs)
    return s, l, loss / len(l)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["lcnn", "aasist"], required=True)
    ap.add_argument("--data", default=os.path.join(ROOT, "data"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--train_samp", type=int, default=NB_SAMP)
    ap.add_argument("--init", default=None, help="initial weights (AASIST: ASVspoof 2019 checkpoint)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--max_train", type=int, default=0, help="seeded per-generator subsample of the training split (CPU budget)")
    a = ap.parse_args()
    set_seed(a.seed); torch.set_num_threads(a.threads)

    m = load_manifest(a.data)
    tr, va = m[m.split == "train"], m[m.split == "val"]
    if a.max_train:
        tr = tr.groupby("generator", group_keys=False).apply(lambda g: g.sample(min(len(g), a.max_train // 3), random_state=a.seed))
    print(f"train {len(tr)} ({tr.label.sum()} real) | val {len(va)} ({va.label.sum()} real)")
    print("train generators:", tr.generator.value_counts().to_dict())
    print("val generators:", va.generator.value_counts().to_dict())
    tr_ds, va_ds = AudioSet(tr, train=True, n_samp=a.train_samp, seed=a.seed), AudioSet(va)
    g = torch.Generator(); g.manual_seed(a.seed)
    tr_dl = DataLoader(tr_ds, batch_size=a.bs, shuffle=True, generator=g, drop_last=True)
    va_dl = DataLoader(va_ds, batch_size=64)

    model = build_model(a.init) if a.model == "aasist" else LFCCLCNN()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs * len(tr_dl))
    n_real = tr.label.sum(); w = torch.tensor([n_real / len(tr), 1 - n_real / len(tr)], dtype=torch.float32) * 2
    hist, best, bad, best_thr, best_loss = [], 1.0, 0, 0.0, float('inf')
    for ep in range(a.epochs):
        tr_ds.epoch = ep; model.train(); t0 = time.time(); tl, tc, n = 0.0, 0, 0
        for x, y in tr_dl:
            _, logits = model(x) if a.model == "lcnn" else model(x, Freq_aug=True)
            loss = F.cross_entropy(logits, y, weight=w)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tl += loss.item() * len(y); tc += (logits.argmax(1) == y).sum().item(); n += len(y)
        s, l, vl = score(model, va_dl); ve, vthr = eer(l, s)
        hist.append(dict(epoch=ep + 1, train_loss=tl / n, train_acc=tc / n, val_loss=vl, val_eer=ve,
                         val_acc=float(((s > 0).astype(int) == l).mean()), sec=time.time() - t0))
        print(json.dumps(hist[-1]), flush=True)
        # ArTST validation saturates at EER 0 quickly, so select on validation loss (EER as tie info)
        json.dump(dict(args=vars(a), history=hist, best_val_eer=best if hist[:-1] else ve), open(a.out.replace('.pth', '_history.json'), 'w'), indent=1)
        if vl < best_loss:
            best_loss, best, bad, best_thr = vl, ve, 0, vthr
            torch.save(model.state_dict(), a.out)
        else:
            bad += 1
            if bad >= a.patience:
                print("early stop"); break
    json.dump(dict(args=vars(a), history=hist, best_val_eer=best, best_val_loss=best_loss, val_threshold=best_thr),
              open(a.out.replace(".pth", "_history.json"), "w"), indent=1)
    print("best val EER", best)


if __name__ == "__main__":
    main()

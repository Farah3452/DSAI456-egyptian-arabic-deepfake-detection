"""Train the XLS-R back-end on pre-computed frozen features (scripts/extract_xlsr_features.py).
Usage: PYTHONPATH=src python -m dfd.train_xlsr --data DATA --feats feats.pt --out weights/xlsr_head_egyptian.pth"""
import argparse, json
import numpy as np, torch, torch.nn.functional as F
from .common import set_seed
from .data import load_manifest
from .metrics import eer
from .w2v import XLSRHead


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--feats", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=10); ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args(); set_seed(a.seed); torch.set_num_threads(4)
    m = load_manifest(a.data); feats = torch.load(a.feats, weights_only=True)
    def xy(df):
        return torch.stack([feats[p].float() for p in df.path]), torch.tensor(df.label.values)
    Xtr, ytr = xy(m[m.split == "train"]); Xva, yva = xy(m[m.split == "val"])
    model = XLSRHead(); opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    n_real = ytr.float().mean(); w = torch.tensor([n_real, 1 - n_real]) * 2
    g = torch.Generator().manual_seed(a.seed); hist, best_loss, bad = [], float("inf"), 0
    for ep in range(a.epochs):
        model.train(); perm = torch.randperm(len(ytr), generator=g); tl = tc = 0.0
        for i in range(0, len(perm), 64):
            idx = perm[i:i + 64]; x = Xtr[idx] + 0.05 * torch.randn(Xtr[idx].shape, generator=g) * Xtr[idx].std()
            _, lo = model(x); loss = F.cross_entropy(lo, ytr[idx], weight=w)
            opt.zero_grad(); loss.backward(); opt.step()
            tl += loss.item() * len(idx); tc += (lo.argmax(1) == ytr[idx]).sum().item()
        model.eval()
        with torch.no_grad():
            _, lo = model(Xva); vl = F.cross_entropy(lo, yva).item(); s = (lo[:, 1] - lo[:, 0]).numpy()
        ve, thr = eer(yva.numpy(), s)
        hist.append(dict(epoch=ep + 1, train_loss=tl / len(ytr), train_acc=tc / len(ytr), val_loss=vl, val_eer=ve,
                         val_acc=float(((s > 0).astype(int) == yva.numpy()).mean())))
        if vl < best_loss:
            best_loss, best, best_thr, bad = vl, ve, thr, 0; torch.save(model.state_dict(), a.out)
        else:
            bad += 1
            if bad >= a.patience: break
    print(json.dumps(hist[-1]))
    model.load_state_dict(torch.load(a.out, weights_only=True))
    json.dump(dict(args=vars(a), history=hist, best_val_eer=best, best_val_loss=best_loss, val_threshold=best_thr,
                   layer_weights=torch.softmax(model.layer_w, 0).tolist()),
              open(a.out.replace(".pth", "_history.json"), "w"), indent=1)
    print("best val EER", best, "epochs", len(hist))


if __name__ == "__main__":
    main()

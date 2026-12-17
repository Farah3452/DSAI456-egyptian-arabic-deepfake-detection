"""Grad-CAM (Selvaraju et al., 2017) on the LFCC-LCNN feature map: which time-frequency regions
pushed the clip towards 'fake'."""
import numpy as np
import torch
import torch.nn.functional as F


def gradcam_lcnn(model, wav: torch.Tensor, target: int = 0):
    """wav: (T,) tensor. target 0 = fake class. Returns (feature image, cam) both (F, T')."""
    model.eval()
    feats = model.features(wav[None])                  # (1,1,F,T)
    acts = {}
    layer = model.net[-2]                              # last MFM conv block before final pooling
    h = layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    fmap = model.net(feats)
    logits = model.out(fmap.mean(-1).flatten(1))
    h.remove()
    a = acts["a"]
    g = torch.autograd.grad(logits[0, target], a)[0]
    cam = F.relu((g.mean(dim=(2, 3), keepdim=True) * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=feats.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam / (cam.max() + 1e-8)
    return feats[0, 0].detach().numpy(), cam.detach().numpy()

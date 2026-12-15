"""fdnet.py - feature network used to score generated samples (Frechet distance on its 128-d features).
Not a Phase 1 model; it runs first. A few minutes on one RTX 4090.  python p1/fdnet.py [--epochs 8]"""
import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FDNet, Run, device, load_crops, seed_all  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--max-min", type=float, default=30)
    a = ap.parse_args()
    seed_all()
    dev = device()
    (xtr, ytr), (xte, yte) = load_crops(dev)[0].values()
    run = Run("fdnet", "tool", "S-train", a.max_min)
    m = FDNet().to(dev)
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    step = 0
    for ep in range(a.epochs):
        perm = torch.randperm(len(xtr), device=dev)
        for i in range(0, len(xtr), 256):
            j = perm[i:i + 256]
            x = xtr[j] + 0.05 * torch.randn_like(xtr[j])
            loss = F.cross_entropy(m(x), ytr[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % 20 == 0:
                run.log(step, loss=loss.item(), epoch=ep)
            step += 1
    m.eval()
    with torch.no_grad():
        acc = sum((m(xte[i:i + 1000]).argmax(1) == yte[i:i + 1000]).sum().item() for i in range(0, len(xte), 1000))
    acc /= len(xte)
    torch.save(m.state_dict(), run.dir / "fdnet.pth")
    ok = acc > 0.5
    run.finish("pass" if ok else "fail", "test accuracy" if ok else "feature network too weak", "top1", acc, 1 / 36)


if __name__ == "__main__":
    main()

"""gen.py - generative models on Crop36 64 px, first-pass convergence check (S).

    python p1/gen.py --model dcgan            # gan | dcgan | cgan | ddpm | ddim | cfm
Compact Workshop implementations of the core method of each paper (no tricks beyond the paper), fixed budget,
seed 777, data held on the GPU. Score: Frechet distance (FD) on fdnet features, 2,000 samples vs the Crop36 test
crops, compared with the FD of uniform noise ("chance").
Pass: FD < 0.5 x noise FD, and the training signal improved (GANs: final FD < first FD; ddpm/ddim/cfm: loss).
ddpm and ddim train the same objective (eps prediction, 1,000 steps, linear betas); they differ in the sampler
(ddpm: ancestral 1,000 steps; ddim: deterministic 50 steps, eta 0). cfm: conditional flow matching with the
straight (rectified) path, Euler 50 steps.
"""
import argparse
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Run, device, feats, frechet, load_crops, load_fdnet, loss_decreased, save_grid, seed_all  # noqa

NZ = 100


# ------------------------------------------------------------------ GANs
class MLPG(nn.Module):
    def __init__(self):
        super().__init__()
        self.n = nn.Sequential(nn.Linear(NZ, 256), nn.LeakyReLU(0.2), nn.Linear(256, 512), nn.LeakyReLU(0.2),
                               nn.Linear(512, 1024), nn.LeakyReLU(0.2), nn.Linear(1024, 64 * 64), nn.Tanh())

    def forward(self, z, y=None):
        return self.n(z).view(-1, 1, 64, 64)


class MLPD(nn.Module):
    def __init__(self):
        super().__init__()
        self.n = nn.Sequential(nn.Flatten(), nn.Linear(64 * 64, 1024), nn.LeakyReLU(0.2), nn.Dropout(0.3),
                               nn.Linear(1024, 512), nn.LeakyReLU(0.2), nn.Dropout(0.3), nn.Linear(512, 1))

    def forward(self, x, y=None):
        return self.n(x).squeeze(1)


class ConvG(nn.Module):
    """DCGAN generator (Radford et al. 2016) for 64 x 64; conditional: label embedding concatenated to z."""

    def __init__(self, cond=False, f=64):
        super().__init__()
        self.emb = nn.Embedding(36, 36) if cond else None
        nin = NZ + (36 if cond else 0)
        b = lambda i, o, s, p: [nn.ConvTranspose2d(i, o, 4, s, p, bias=False), nn.BatchNorm2d(o), nn.ReLU(True)]
        self.n = nn.Sequential(*b(nin, f * 8, 1, 0), *b(f * 8, f * 4, 2, 1), *b(f * 4, f * 2, 2, 1),
                               *b(f * 2, f, 2, 1), nn.ConvTranspose2d(f, 1, 4, 2, 1, bias=False), nn.Tanh())

    def forward(self, z, y=None):
        if self.emb is not None:
            z = torch.cat([z, self.emb(y)], 1)
        return self.n(z[:, :, None, None])


class ConvD(nn.Module):
    """DCGAN discriminator; conditional: an extra input plane from a label embedding (Mirza & Osindero 2014)."""

    def __init__(self, cond=False, f=64):
        super().__init__()
        self.emb = nn.Embedding(36, 64 * 64) if cond else None
        b = lambda i, o, bn: [nn.Conv2d(i, o, 4, 2, 1, bias=False)] + ([nn.BatchNorm2d(o)] if bn else []) + \
            [nn.LeakyReLU(0.2, True)]
        self.n = nn.Sequential(*b(1 + (1 if cond else 0), f, False), *b(f, f * 2, True), *b(f * 2, f * 4, True),
                               *b(f * 4, f * 8, True), nn.Conv2d(f * 8, 1, 4, 1, 0, bias=False))

    def forward(self, x, y=None):
        if self.emb is not None:
            x = torch.cat([x, self.emb(y).view(-1, 1, 64, 64)], 1)
        return self.n(x).view(-1)


def init_dcgan(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(m.weight, 0, 0.02)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight, 1, 0.02)
        nn.init.zeros_(m.bias)


# ------------------------------------------------------------------ U-Net for ddpm / ddim / cfm
def temb(t, dim):
    half = dim // 2
    f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t.float()[:, None] * f[None]
    return torch.cat([a.sin(), a.cos()], 1)


class RB(nn.Module):
    def __init__(self, i, o, td):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, i), nn.Conv2d(i, o, 3, padding=1)
        self.t = nn.Linear(td, o)
        self.n2, self.c2 = nn.GroupNorm(8, o), nn.Conv2d(o, o, 3, padding=1)
        self.s = nn.Conv2d(i, o, 1) if i != o else nn.Identity()

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x))) + self.t(e)[:, :, None, None]
        return self.c2(F.silu(self.n2(h))) + self.s(x)


class UNet(nn.Module):
    def __init__(self, ch=64, mult=(1, 2, 4, 4)):
        super().__init__()
        td = ch * 4
        self.ch = ch
        self.tm = nn.Sequential(nn.Linear(ch, td), nn.SiLU(), nn.Linear(td, td))
        self.inp = nn.Conv2d(1, ch, 3, padding=1)
        cs = [ch * m for m in mult]
        self.down, self.up = nn.ModuleList(), nn.ModuleList()
        c = ch
        for co in cs:
            self.down.append(nn.ModuleList([RB(c, co, td), RB(co, co, td), nn.Conv2d(co, co, 3, 2, 1)]))
            c = co
        self.mid = nn.ModuleList([RB(c, c, td), RB(c, c, td)])
        for co in reversed(cs):
            self.up.append(nn.ModuleList([nn.ConvTranspose2d(c, c, 4, 2, 1), RB(c + co, co, td), RB(co, co, td)]))
            c = co
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, 1, 3, padding=1))

    def forward(self, x, t):
        e = self.tm(temb(t, self.ch))
        h = self.inp(x)
        skips = []
        for r1, r2, dn in self.down:
            h = r2(r1(h, e), e)
            skips.append(h)
            h = dn(h)
        for r in self.mid:
            h = r(h, e)
        for upc, r1, r2 in self.up:
            h = upc(h)
            h = r2(r1(torch.cat([h, skips.pop()], 1), e), e)
        return self.out(h)


class Diffusion:
    def __init__(self, dev, T=1000):
        self.T = T
        self.beta = torch.linspace(1e-4, 0.02, T, device=dev)
        self.ab = torch.cumprod(1 - self.beta, 0)

    def loss(self, net, x0):
        t = torch.randint(0, self.T, (len(x0),), device=x0.device)
        n = torch.randn_like(x0)
        a = self.ab[t][:, None, None, None]
        return F.mse_loss(net(a.sqrt() * x0 + (1 - a).sqrt() * n, t), n)

    @torch.no_grad()
    def ancestral(self, net, n, dev):
        x = torch.randn(n, 1, 64, 64, device=dev)
        for i in reversed(range(self.T)):
            t = torch.full((n,), i, device=dev)
            eps = net(x, t)
            a, ab, b = 1 - self.beta[i], self.ab[i], self.beta[i]
            x = (x - b / (1 - ab).sqrt() * eps) / a.sqrt()
            if i > 0:
                x = x + b.sqrt() * torch.randn_like(x)
        return x.clamp(-1, 1)

    @torch.no_grad()
    def ddim(self, net, n, dev, steps=50):
        ts = torch.linspace(self.T - 1, 0, steps, device=dev).long()
        x = torch.randn(n, 1, 64, 64, device=dev)
        for k, i in enumerate(ts):
            ab = self.ab[i]
            eps = net(x, torch.full((n,), int(i), device=dev))
            x0 = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-1, 1)
            abp = self.ab[ts[k + 1]] if k + 1 < steps else torch.tensor(1.0, device=dev)
            x = abp.sqrt() * x0 + (1 - abp).sqrt() * eps
        return x.clamp(-1, 1)


def cfm_loss(net, x1):
    x0 = torch.randn_like(x1)
    t = torch.rand(len(x1), device=x1.device)
    xt = (1 - t[:, None, None, None]) * x0 + t[:, None, None, None] * x1
    return F.mse_loss(net(xt, t * 999), x1 - x0)


@torch.no_grad()
def cfm_sample(net, n, dev, steps=50):
    x = torch.randn(n, 1, 64, 64, device=dev)
    for k in range(steps):
        t = torch.full((n,), k / steps, device=dev)
        x = x + net(x, t * 999) / steps
    return x.clamp(-1, 1)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["gan", "dcgan", "cgan", "ddpm", "ddim", "cfm"])
    ap.add_argument("--steps", type=int, default=0, help="optimizer steps (default: GANs 10k, others 20k)")
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--max-min", type=float, default=110)
    ap.add_argument("--n-eval", type=int, default=2000)
    a = ap.parse_args()
    seed_all()
    dev = device()
    data, meta = load_crops(dev)
    xtr, ytr = data["train"]
    xte, _ = data["test"]
    fd = load_fdnet(dev)
    real = feats(fd, xte[: a.n_eval])
    chance = frechet(feats(fd, torch.rand(a.n_eval, 1, 64, 64, device=dev) * 2 - 1), real)
    gan = a.model in ("gan", "dcgan", "cgan")
    steps = a.steps or (10000 if gan else 20000)
    run = Run(f"gen_{a.model}", "GEN", "S-train", a.max_min)
    run.log(0, fd_noise=chance)

    if gan:
        cond = a.model == "cgan"
        G, D = (MLPG(), MLPD()) if a.model == "gan" else (ConvG(cond), ConvD(cond))
        G, D = G.to(dev), D.to(dev)
        if a.model != "gan":
            G.apply(init_dcgan)
            D.apply(init_dcgan)
        lr, betas = (2e-4, (0.5, 0.999))
        og, od = torch.optim.Adam(G.parameters(), lr, betas=betas), torch.optim.Adam(D.parameters(), lr, betas=betas)
        bce = nn.BCEWithLogitsLoss()

        def sample(n):
            G.eval()
            with torch.no_grad():
                y = torch.arange(n, device=dev) % 36
                out = torch.cat([G(torch.randn(min(500, n - i), NZ, device=dev), y[i:i + 500])
                                 for i in range(0, n, 500)])
            G.train()
            return out, y
    else:
        net = UNet().to(dev)
        opt = torch.optim.Adam(net.parameters(), 2e-4)
        diff = Diffusion(dev)

        def sample(n, final=False):
            net.eval()
            parts = []
            ac = torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda")
            ac.__enter__()
            for i in range(0, n, 500):
                k = min(500, n - i)
                if a.model == "cfm":
                    parts.append(cfm_sample(net, k, dev))
                elif a.model == "ddpm" and final:
                    parts.append(diff.ancestral(net, k, dev))
                else:
                    parts.append(diff.ddim(net, k, dev))
            ac.__exit__(None, None, None)
            net.train()
            return torch.cat(parts).float(), None

    fds = []
    for step in range(1, steps + 1):
        j = torch.randint(0, len(xtr), (a.bs,), device=dev)
        x, y = xtr[j], ytr[j]
        if gan:
            z = torch.randn(a.bs, NZ, device=dev)
            fake = G(z, y)
            ld = bce(D(x, y), torch.ones(a.bs, device=dev)) + bce(D(fake.detach(), y), torch.zeros(a.bs, device=dev))
            od.zero_grad()
            ld.backward()
            od.step()
            lg = bce(D(fake, y), torch.ones(a.bs, device=dev))
            og.zero_grad()
            lg.backward()
            og.step()
            if step % 50 == 0:
                run.log(step, loss=lg.item(), loss_d=ld.item())
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):   # halves memory
                loss = cfm_loss(net, x) if a.model == "cfm" else diff.loss(net, x)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % 50 == 0:
                run.log(step, loss=loss.item())
        if step % (steps // 4) == 0 and step < steps:
            fds.append(frechet(feats(fd, sample(a.n_eval)[0]), real))
            run.log(step, fd=fds[-1])
        if run.out_of_time():
            run.log(step, stopped="time cap")
            break

    g, y = sample(a.n_eval, final=True) if not gan else sample(a.n_eval)
    fds.append(frechet(feats(fd, g), real))
    run.log(step, fd=fds[-1])
    save_grid(g, run.dir / "samples.png")
    notes = f"steps {step}/{steps}, FD curve {[round(v, 1) for v in fds]}"
    if a.model == "cgan":
        with torch.no_grad():
            acc = (fd(g).argmax(1) == y).float().mean().item()
        notes += f", class match of generated samples {acc:.3f} (chance 0.028)"
    improved = (fds[-1] < fds[0]) if gan and len(fds) > 1 else (True if gan else loss_decreased(run))
    ok = fds[-1] < 0.5 * chance and improved
    reason = "converged" if ok else ("FD not below half of noise FD" if fds[-1] >= 0.5 * chance else "no improvement")
    run.finish("pass" if ok else "fail", reason, "FD", fds[-1], chance, notes)


if __name__ == "__main__":
    main()

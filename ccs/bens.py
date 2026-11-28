"""批量集成：K 个 SetTransformer 成员的参数叠成一个张量，一次运算算完所有成员。

与 ccs.active2.Ensemble（逐个成员前向）数学上相同：同样的结构（预归一化 Transformer 编码器，d=64、3 层、4 头、
前馈 4d、GELU、无 dropout；输出 LayerNorm + MLP(d,128,fout)），同样的初始权重（按相同种子逐个构造成员再拷贝），
Adam 是逐元素的，所以一个优化器管叠起来的参数 = K 个独立 Adam。损失对成员求和，使每个成员的梯度等于它自己的损失梯度。
目的：小模型在显卡上受"指令下发开销"限制（每个成员每层都是很多个小运算）；叠起来后运算次数少 K 倍、每次更大。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ccs.models import SetTransformer


def _ln(x, w, b, eps=1e-5):
    mu = x.mean(-1, keepdim=True)
    var = x.var(-1, unbiased=False, keepdim=True)
    return (x - mu) / torch.sqrt(var + eps) * w[:, None, None] + b[:, None, None]


def _lin(x, W, b):                       # x: K,B,N,i   W: K,i,o   b: K,o
    return torch.einsum("kbni,kio->kbno", x, W) + b[:, None, None]


class BatchedSetTransformer(nn.Module):
    def __init__(self, k, fin, fout, seeds, d=64, layers=3, heads=4):
        super().__init__()
        self.k, self.d, self.h, self.L = k, d, heads, layers
        mods = []
        for s in seeds:                                                  # 与 Ensemble 相同的逐成员初始化
            torch.manual_seed(s)
            mods.append(SetTransformer(None, fin, fout, d=d, layers=layers, heads=heads))
        st = lambda f: nn.Parameter(torch.stack([f(m).detach().clone() for m in mods]))
        self.inW, self.inb = st(lambda m: m.inp.weight.t()), st(lambda m: m.inp.bias)
        P = {}
        for li in range(layers):
            L_ = lambda m: m.enc.layers[li]
            P[f"l{li}_n1w"], P[f"l{li}_n1b"] = st(lambda m: L_(m).norm1.weight), st(lambda m: L_(m).norm1.bias)
            P[f"l{li}_qkvW"], P[f"l{li}_qkvb"] = st(lambda m: L_(m).self_attn.in_proj_weight.t()), st(lambda m: L_(m).self_attn.in_proj_bias)
            P[f"l{li}_oW"], P[f"l{li}_ob"] = st(lambda m: L_(m).self_attn.out_proj.weight.t()), st(lambda m: L_(m).self_attn.out_proj.bias)
            P[f"l{li}_n2w"], P[f"l{li}_n2b"] = st(lambda m: L_(m).norm2.weight), st(lambda m: L_(m).norm2.bias)
            P[f"l{li}_f1W"], P[f"l{li}_f1b"] = st(lambda m: L_(m).linear1.weight.t()), st(lambda m: L_(m).linear1.bias)
            P[f"l{li}_f2W"], P[f"l{li}_f2b"] = st(lambda m: L_(m).linear2.weight.t()), st(lambda m: L_(m).linear2.bias)
        self.p = nn.ParameterDict(P)
        self.onw, self.onb = st(lambda m: m.out[0].weight), st(lambda m: m.out[0].bias)
        self.o1W, self.o1b = st(lambda m: m.out[1][0].weight.t()), st(lambda m: m.out[1][0].bias)
        self.o2W, self.o2b = st(lambda m: m.out[1][2].weight.t()), st(lambda m: m.out[1][2].bias)

    def forward(self, x):
        """x: (K, B, N, fin)，或 (B, N, fin) 时广播给所有成员。返回 (K, B, N, fout)。"""
        if x.dim() == 3:
            x = x.unsqueeze(0).expand(self.k, -1, -1, -1)
        K, B, N, _ = x.shape
        H, dh = self.h, self.d // self.h
        h = _lin(x, self.inW, self.inb)
        p = self.p
        for li in range(self.L):
            y = _ln(h, p[f"l{li}_n1w"], p[f"l{li}_n1b"])
            qkv = _lin(y, p[f"l{li}_qkvW"], p[f"l{li}_qkvb"]).view(K, B, N, 3, H, dh)
            q, k_, v = qkv[..., 0, :, :], qkv[..., 1, :, :], qkv[..., 2, :, :]
            att = torch.softmax(torch.einsum("kbnhd,kbmhd->kbhnm", q, k_) / math.sqrt(dh), -1)
            o = torch.einsum("kbhnm,kbmhd->kbnhd", att, v).reshape(K, B, N, self.d)
            h = h + _lin(o, p[f"l{li}_oW"], p[f"l{li}_ob"])
            y = _ln(h, p[f"l{li}_n2w"], p[f"l{li}_n2b"])
            h = h + _lin(F.gelu(_lin(y, p[f"l{li}_f1W"], p[f"l{li}_f1b"])), p[f"l{li}_f2W"], p[f"l{li}_f2b"])
        y = _ln(h, self.onw, self.onb)
        return _lin(F.gelu(_lin(y, self.o1W, self.o1b)), self.o2W, self.o2b)


class SimpleAdam:
    """只用基本运算的 Adam（与 torch.optim.Adam 默认设置同公式）。DirectML 不支持 lerp_，torch 的 Adam 会每步把参数搬回 CPU。"""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        self.params = [p for p in params]
        self.param_groups = [{"lr": lr}]
        self.b1, self.b2, self.eps, self.t = betas[0], betas[1], eps, 0
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self):
        self.t += 1
        lr = self.param_groups[0]["lr"]
        c1, c2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        for p, m, v in zip(self.params, self.m, self.v):
            if p.grad is None:
                continue
            g = p.grad
            m.mul_(self.b1).add_(g * (1 - self.b1))
            v.mul_(self.b2).add_(g * g * (1 - self.b2))
            p.sub_(lr * (m / c1) / (torch.sqrt(v / c2) + self.eps))


class BatchedEnsemble:
    """接口对应 ccs.active2.Ensemble(nll=True)：predict_all、predict_mu_var、train_step、set_lr。"""

    def __init__(self, k, seed, fin, fout, lr=1e-3, beta=0.5, device="cpu", foreach=None):
        self.k, self.fout, self.beta, self.dev = k, fout, beta, torch.device(device) if isinstance(device, str) else device
        self.net = BatchedSetTransformer(k, fin, 2 * fout, [seed * 100 + i for i in range(k)]).to(self.dev)
        # 搬设备之后再建优化器（DirectML 上 .to() 会换参数对象）
        if self.dev.type == "cpu":
            self.opt = torch.optim.Adam(self.net.parameters(), lr=lr, foreach=True if foreach is None else foreach)
        else:
            self.opt = SimpleAdam(self.net.parameters(), lr=lr)

    def set_lr(self, lr):
        for g in self.opt.param_groups:
            g["lr"] = lr

    def _split(self, out):
        return out[..., :self.fout], out[..., self.fout:].clamp(-10, 6)

    @torch.no_grad()
    def predict_mu_var(self, X, chunk=8192):
        mus, vs = [], []
        for i in range(0, len(X), chunk):
            mu, lv = self._split(self.net(X[i:i + chunk].to(self.dev)))
            mus.append(mu); vs.append(lv.exp())
        return torch.cat(mus, 1), torch.cat(vs, 1)

    @torch.no_grad()
    def predict_all(self, X, chunk=8192):
        return self.predict_mu_var(X, chunk)[0]

    def train_step(self, xb, tb):
        """xb: (K, B, N, fin)、tb: (K, B, N, fout)，每个成员各自的一批。β-NLL，成员求和。"""
        mu, lv = self._split(self.net(xb.to(self.dev)))
        var = lv.exp()
        nll = 0.5 * (lv + (tb.to(self.dev) - mu) ** 2 / var)
        loss = (nll * var.detach() ** self.beta).mean(dim=(1, 2, 3)).sum()
        self.opt.zero_grad(); loss.backward(); self.opt.step()
        return float(loss.detach()) / self.k

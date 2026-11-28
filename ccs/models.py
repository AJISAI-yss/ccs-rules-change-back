"""CCS-0 对照模型。所有模型输出相同：每个物体未来 H 帧的 (Δx, Δy, Δvx, Δvy)（标准化后）。

A   MLP            —— 无循环，展平全部物体
B0  DeepUnshared   —— K 个不共享参数的残差块：计算量 = B，参数 ≈ K 倍
B0' DeepThin       —— K 个变窄（隐藏 256/K）的不共享块：参数 ≈ B，计算量 ≈ B/K
                      （前馈网络的计算量与参数量成正比，二者无法同时与 B 对齐；用 B0 与 B0' 从两侧夹住 B）
B   RecGlobal      —— 全局向量 + 共享参数残差循环 K 步
C0  RecNode        —— 每物体一个状态槽 + 共享循环，但没有物体间消息（图消融）
C   RecGraph       —— 每物体状态槽 + 关系图消息传递 + 共享循环 K 步
D   RecGraph+Rule  —— C 的输入再拼上规则模拟器（无球球碰撞）的预测
"""
from __future__ import annotations

import torch
import torch.nn as nn


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))


class Block(nn.Module):
    """预归一化残差更新：z ← z + α·F(LN(z))"""

    def __init__(self, d, h, alpha=1.0):
        super().__init__()
        self.ln, self.f, self.alpha = nn.LayerNorm(d), mlp(d, h, d), alpha

    def forward(self, z):
        return z + self.alpha * self.f(self.ln(z))


class MLP(nn.Module):
    def __init__(self, n, fin, fout, hid=224, **_):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n * fin, hid), nn.GELU(), nn.Linear(hid, hid), nn.GELU(),
                                 nn.Linear(hid, hid), nn.GELU(), nn.Linear(hid, n * fout))
        self.n, self.fout = n, fout

    def forward(self, x, pos):
        return self.net(x.flatten(1)).view(x.shape[0], self.n, self.fout)


class RecGlobal(nn.Module):
    def __init__(self, n, fin, fout, K=4, d=256, hid=256, shared=True, **_):
        super().__init__()
        self.enc = nn.Linear(n * fin, d)
        self.blocks = nn.ModuleList([Block(d, hid)] if shared else [Block(d, hid) for _ in range(K)])
        self.K, self.shared = K, shared
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, n * fout))
        self.n, self.fout = n, fout

    def forward(self, x, pos):
        z = self.enc(x.flatten(1))
        for k in range(self.K):
            z = self.blocks[0 if self.shared else k](z)
        return self.out(z).view(x.shape[0], self.n, self.fout)


class EdgeMLP(nn.Module):
    """φ([h_i, h_j, geo_ij])，第一层按输入拆开计算：W·[h_i;h_j;g] = W_i h_i + W_j h_j + W_g g。
    与"先拼接再过线性层"数学上完全相同，但第一层成本从 N² 次降到 N 次。"""

    def __init__(self, d, hid, out):
        super().__init__()
        self.l1, self.l2, self.act, self.d = nn.Linear(2 * d + 3, hid), nn.Linear(hid, out), nn.GELU(), d

    def forward(self, h, geo):
        w, d = self.l1.weight, self.d
        a = h @ w[:, :d].T                     # B,N,hid  (作为 i)
        b = h @ w[:, d:2 * d].T                # B,N,hid  (作为 j)
        c = geo @ w[:, 2 * d:].T + self.l1.bias
        return self.l2(self.act(a[:, :, None] + b[:, None, :] + c))


class GraphStep(nn.Module):
    """recall=True：每一轮把编码后的输入 u 重新拼进更新（Bansal 等 2022 的 recall；补回 v0.1 的输入项 u）。"""

    def __init__(self, d, hid, graph, recall=False):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.edge = EdgeMLP(d, hid, d) if graph else None
        self.recall = recall
        self.upd = mlp((2 * d if graph else d) + (d if recall else 0), hid, d)

    def forward(self, z, geo, mask, u=None):
        h = self.ln(z)
        parts = [h]
        if self.edge is not None:
            parts.append((self.edge(h, geo) * mask).sum(2))
        if self.recall:
            parts.append(u)
        return z + self.upd(torch.cat(parts, -1))


class RecGraph(nn.Module):
    """每个物体一个 d 维状态槽；每轮：边消息 m_i = Σ_j φ(z_i, z_j, p_j - p_i, |p_j - p_i|)，
    再残差更新 z_i ← z_i + F(LN(z_i), m_i)。与物体数无关、对物体置换等变。
    shared=True 为循环（K 轮共享一个 GraphStep）；False 为 K 个不共享的 GraphStep。"""

    def __init__(self, n, fin, fout, K=4, d=128, hid=128, graph=True, shared=True, recall=False, **_):
        super().__init__()
        self.enc = mlp(fin, 128, d)
        self.steps = nn.ModuleList([GraphStep(d, hid, graph, recall) for _ in range(1 if shared else K)])
        self.out = nn.Sequential(nn.LayerNorm(d), mlp(d, 128, fout))
        self.K, self.shared, self.graph, self.recall = K, shared, graph, recall

    def forward(self, x, pos, K=None):
        """K 只对共享参数（循环）模型有效：训练时可随机取 K，测试时可扫 K（含超出训练范围）。"""
        K = self.K if (K is None or not self.shared) else K
        z = self.enc(x)                                       # B,N,d
        u = z if self.recall else None
        geo = mask = None
        if self.graph:
            rel = pos[:, None, :, :] - pos[:, :, None, :]     # B,N,N,2  (p_j - p_i)
            geo = torch.cat([rel, rel.norm(dim=-1, keepdim=True)], -1)
            n = x.shape[1]
            mask = (1 - torch.eye(n, device=x.device))[None, :, :, None]
        for k in range(K):
            z = self.steps[0 if self.shared else k](z, geo, mask, u)
        return self.out(z)


class SetTransformer(nn.Module):
    """T_set：每个物体一个 token 的标准 Transformer 编码器（预归一化、无位置编码 → 对物体置换等变、可处理任意物体数）。
    作为"大语言模型同类架构"的对照（H6′）：注意力 = 全连接图上可学习权重的消息传递，但不预设几何边。"""

    def __init__(self, n, fin, fout, d=64, layers=3, heads=4, **_):
        super().__init__()
        self.inp = nn.Linear(fin, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(d), mlp(d, 128, fout))

    def forward(self, x, pos, K=None, mask=None):
        """mask：(n, 物体数) bool，True = 这个物体存在（成长世界里不同房间球数不同，补齐的位置用掩码忽略）。
        不给 mask 时与原来完全相同。"""
        if mask is None:
            return self.out(self.enc(self.inp(x)))
        return self.out(self.enc(self.inp(x), src_key_padding_mask=~mask))


class SeqTransformer(nn.Module):
    """T_seq：把所有物体的每个数值当作一个 token（带可学习位置编码），更接近"语言模型读数字"的方式。固定物体数。"""

    def __init__(self, n, fin, fout, d=64, layers=3, heads=4, **_):
        super().__init__()
        self.n, self.fin, self.fout = n, fin, fout
        self.val = nn.Linear(1, d)
        self.posemb = nn.Parameter(torch.zeros(1, n * fin, d))
        nn.init.normal_(self.posemb, std=0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(d * fin), nn.Linear(d * fin, fout))

    def forward(self, x, pos, K=None):
        b = x.shape[0]
        h = self.enc(self.val(x.reshape(b, -1, 1)) + self.posemb)   # B, n*fin, d
        return self.out(h.reshape(b, self.n, -1))                     # 每个物体：拼接它的 fin 个 token


def build(name, n, fin, fout, K):
    if name == "A_mlp":
        return MLP(n, fin, fout)
    if name == "B0_deep":
        return RecGlobal(n, fin, fout, K=K, shared=False)
    if name == "B0p_thin":  # 参数量≈B、计算量≈B/K：K 个隐藏宽度 256/K 的不共享块
        return RecGlobal(n, fin, fout, K=K, hid=max(256 // K, 8), shared=False)
    if name == "B_rec":
        return RecGlobal(n, fin, fout, K=K, shared=True)
    if name == "C0_node":
        return RecGraph(n, fin, fout, K=K, graph=False)
    if name in ("C_graph", "D_graph_rule"):
        return RecGraph(n, fin, fout, K=K, graph=True)
    if name in ("C_graph_recall", "D_graph_rule_recall"):
        return RecGraph(n, fin, fout, K=K, graph=True, recall=True)
    if name == "T_set_s":      # ≈ C_graph 参数量
        return SetTransformer(n, fin, fout, d=64, layers=3)
    if name == "T_set_m":      # ≈ 10×
        return SetTransformer(n, fin, fout, d=128, layers=7)
    if name == "T_set_l":      # ≈ 100×
        return SetTransformer(n, fin, fout, d=384, layers=8)
    if name == "T_seq":        # ≈ C_graph 参数量，固定物体数
        return SeqTransformer(n, fin, fout, d=64, layers=3)
    if name == "C_deep":    # 等计算量：K 个不共享的图消息块，参数 ≈ K 倍
        return RecGraph(n, fin, fout, K=K, graph=True, shared=False)
    if name == "C_thin":    # 等参数：K 个隐藏宽度 128/K 的不共享图消息块，计算量 ≈ 1/K
        return RecGraph(n, fin, fout, K=K, hid=max(128 // K, 8), graph=True, shared=False)
    raise ValueError(name)

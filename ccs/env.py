"""CCS-0 环境：方形盒子里的多个等质量小球，受重力，与墙壁及彼此发生弹性碰撞。

- 真值模拟器：完整物理（重力 + 墙壁反弹 + 球球碰撞），子步积分。
- 规则模拟器：只含重力 + 墙壁反弹，**不含球球碰撞**。它既是对照组 E（规则基线），
  也是对照组 D 的"规则特征"来源。因为缺少交互项，规则特征不会泄露完整答案。
"""
from __future__ import annotations

import os

import numpy as np

W = 10.0          # 盒子边长
R = 0.5           # 小球半径
FRAME_DT = 0.1    # 每帧时长（秒）
SUBSTEPS = 10     # 每帧积分子步
H = 10            # 预测跨度（帧）
POS_SCALE, VEL_SCALE, G_SCALE = W, 5.0, 10.0

# 数据划分：按初始条件 / 环境参数区间划分，不按相邻帧随机拆分
SPLITS = {
    #  name     n       balls  g 区间        初速度区间
    "train":  (50_000, 4, (5.0, 10.0), (0.0, 4.0)),
    "val":    (5_000,  4, (5.0, 10.0), (0.0, 4.0)),
    "test":   (5_000,  4, (5.0, 10.0), (0.0, 4.0)),
    "ood_g":  (5_000,  4, (10.0, 14.0), (0.0, 4.0)),   # 未见过的重力
    "ood_v":  (5_000,  4, (5.0, 10.0), (4.0, 6.0)),    # 未见过的初速度
    "ood_n6": (5_000,  6, (5.0, 10.0), (0.0, 4.0)),    # 未见过的物体数（只有图模型能处理）
}
SPLIT_SEEDS = {name: 1000 + i for i, name in enumerate(SPLITS)}


def sample_init(n, balls, g_range, v_range, rng):
    pos = rng.uniform(R, W - R, size=(n, balls, 2))
    for _ in range(1000):  # 拒绝采样：重采有重叠的样本
        d = np.linalg.norm(pos[:, :, None] - pos[:, None, :], axis=-1)
        d[:, np.arange(balls), np.arange(balls)] = np.inf
        bad = (d < 2 * R + 0.05).any(axis=(1, 2))
        if not bad.any():
            break
        pos[bad] = rng.uniform(R, W - R, size=(bad.sum(), balls, 2))
    speed = rng.uniform(*v_range, size=(n, balls))
    ang = rng.uniform(0, 2 * np.pi, size=(n, balls))
    vel = np.stack([speed * np.cos(ang), speed * np.sin(ang)], -1)
    g = rng.uniform(*g_range, size=n)
    return pos, vel, g


def _substep(pos, vel, g, dt, collide_balls):
    vel[..., 1] -= g[:, None] * dt
    pos += vel * dt
    lo, hi = pos < R, pos > W - R
    pos[lo] = 2 * R - pos[lo]
    vel[lo] = np.abs(vel[lo])
    pos[hi] = 2 * (W - R) - pos[hi]
    vel[hi] = -np.abs(vel[hi])
    hits = np.zeros(pos.shape[0], dtype=np.int64)
    if collide_balls:
        n_b = pos.shape[1]
        for i in range(n_b):
            for j in range(i + 1, n_b):
                d = pos[:, j] - pos[:, i]
                dist = np.linalg.norm(d, axis=-1).clip(1e-6)
                nrm = d / dist[:, None]
                rel = ((vel[:, i] - vel[:, j]) * nrm).sum(-1)  # >0 表示相互靠近
                m = (dist < 2 * R) & (rel > 0)
                if m.any():
                    imp = rel[m, None] * nrm[m]
                    vel[m, i] -= imp
                    vel[m, j] += imp
                    push = ((2 * R - dist[m]) / 2)[:, None] * nrm[m]
                    pos[m, i] -= push
                    pos[m, j] += push
                    hits += m
    return hits


def simulate(pos, vel, g, frames=H, collide_balls=True):
    """返回 (n, frames, balls, 4) 的未来状态序列，以及每个样本的球球碰撞次数。"""
    pos, vel = pos.copy(), vel.copy()
    out = np.zeros((pos.shape[0], frames, pos.shape[1], 4))
    hits = np.zeros(pos.shape[0], dtype=np.int64)
    dt = FRAME_DT / SUBSTEPS
    for f in range(frames):
        for _ in range(SUBSTEPS):
            hits += _substep(pos, vel, g, dt, collide_balls)
        out[:, f, :, :2], out[:, f, :, 2:] = pos, vel
    return out, hits


def make_split(name, seed=None):
    n, balls, g_range, v_range = SPLITS[name]
    rng = np.random.default_rng(SPLIT_SEEDS[name] if seed is None else seed)
    pos, vel, g = sample_init(n, balls, g_range, v_range, rng)
    y, coll = simulate(pos, vel, g, collide_balls=True)
    rule, _ = simulate(pos, vel, g, collide_balls=False)
    x0 = np.concatenate([pos, vel], -1)
    return dict(x0=x0.astype(np.float32), g=g.astype(np.float32), y=y.astype(np.float32),
                rule=rule.astype(np.float32), coll=coll)


def load_split(name, data_dir="data", seed=None):
    """seed=None 用划分的固定种子；给定 seed 时生成同分布的另一份样本（用于"换数据集种子"）。"""
    path = os.path.join(data_dir, f"{name}.npz" if seed is None else f"{name}_d{seed}.npz")
    if not os.path.exists(path):
        os.makedirs(data_dir, exist_ok=True)
        np.savez_compressed(path, **make_split(name, seed))
    return dict(np.load(path))


if __name__ == "__main__":
    import time
    for name in SPLITS:
        t = time.time()
        d = load_split(name)
        print(f"{name:7s} x0={d['x0'].shape} 有球球碰撞的样本={np.mean(d['coll'] > 0):.1%}  "
              f"规则基线 10 帧位置 RMSE={np.sqrt(((d['rule'][..., :2] - d['y'][..., :2]) ** 2).sum(-1).mean()):.3f}  "
              f"{time.time() - t:.1f}s")

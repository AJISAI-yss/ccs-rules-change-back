"""诊断（描述，不进判定）：O1b 显卡批量位置检查里只有第 0 位不同——是代码对第 0 行区别对待，还是设备算法与位置有关？
同一个体（v0.1 tick 1000 存档的行 3）放在批量位置 0、1、3（位置 2 放行 1），逐位比较：① 不训练时的前向预测；② 活 1、2、3 tick 后的网络参数。
  .venv/Scripts/python.exe tools/o1b_poscheck.py cpu
  .venv-rocm/Scripts/python.exe tools/o1b_poscheck.py cuda
"""
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tools"))
torch.set_num_threads(2)
import o1b_gate as O

dev = sys.argv[1]
ROWS = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [3, 3, 1, 3]
NT = int(sys.argv[3]) if len(sys.argv) > 3 else 3
V, C = O.setup(dev)
K = V.K
S = torch.load(os.path.join(ROOT, "results", "v01", "pop", "state_t1000.pt"), weights_only=False)
pop = V.Pop(O.SEEDS, [V.DEFAULT_TUN] * len(O.SEEDS)); pop.load(S["pop"])
rows = ROWS
copies = [i for i, r in enumerate(rows) if r == rows[0]]
sp = pop.subpop(rows, [pop.tun[r] for r in rows])


def same(a, b):
    return bool(torch.equal(a, b)), float((a - b).abs().max())


def report(tag):
    """位置 0 与其余拷贝逐位比较：慢 / 快记忆、误差预测器参数、门控误差、噪声估计、回放缓冲。返回是否全部相同。"""
    diff = []
    for name in ("slow", "fast", "g"):
        net = getattr(sp, name); kk = 1 if name == "g" else K
        for c in copies[1:]:
            md = max(float((p.data[0:kk] - p.data[c * kk:(c + 1) * kk]).abs().max()) for p in net.net.parameters())
            if md > 0:
                diff.append(f"{name} 位置{c} 差 {md:.2e}")
        if len(copies) > 2:
            c1, c2 = copies[1], copies[2]
            md = max(float((p.data[c1 * kk:(c1 + 1) * kk] - p.data[c2 * kk:(c2 + 1) * kk]).abs().max()) for p in net.net.parameters())
            if md > 0:
                diff.append(f"{name} 位置{c1} vs {c2} 差 {md:.2e}")
    for a in ("ef", "es", "alea_sum", "bufX", "seen"):
        arr = getattr(sp, a)
        for c in copies[1:]:
            if not np.array_equal(arr[0], arr[c]):
                diff.append(f"{a} 位置{c} 不同")
    print(f"[{dev}] {tag}: " + ("全部逐位相同" if not diff else "；".join(diff)), flush=True)
    return not diff


# ① 前向（不训练）：同一批输入广播给所有成员
X = C["gen"][0][:256].to(V.DEV)
with torch.no_grad():
    mu, _ = sp._mu_var(sp.slow, X)                                       # (n, B, balls, F)
for c in copies[1:]:
    e, m = same(mu[0], mu[c])
    print(f"[{dev}] 前向 慢记忆：位置0 vs 位置{c} 逐位相同={e}（最大差 {m:.2e}）", flush=True)
report("活 0 tick（复制后）")
tick = 1000
for k in range(NT):
    t = tick + k
    cur = [C["scheds"][O.SEEDS[r]][t // V.E] for r in rows]
    sp.step([np.random.default_rng(700_000_000 + O.SEEDS[r] * 1_000_000 + t) for r in rows], [[c] for c in cur], C["var"])
    if not report(f"活 {k + 1} tick") and k + 1 >= 3:
        break

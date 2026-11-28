"""CB 的三条参照线里的下限与上限（预注册 §2.18d，描述，不进判定）。在 CB 跑完后运行（用 T_periodic 存档里的全部经历）。
  下限：  "状态不变"——预测变化为 0（目标就是相对当前状态的变化），误差 = mean(T² / var)。
  上限：  用 T_periodic 在 tick 2000 / 3000 时保存的全部经历（存储按时间顺序写入），打乱后离线训练一个全新的同结构世界模型到收敛
          （每 2,500 步在评估集上看一次，相对改善 < 1% 停，最多 40,000 步），考一般本领；
          每条规则另训一个：只用该规则下的经历（规则按事件日志定），到收敛，考该规则（当前规则误差的下界参照）。
  .venv-rocm/Scripts/python.exe tools/cb_refs.py g3|w2      → results/cb_refs_<世界>.json
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ccs.v01 as V
V.DEV = torch.device(os.environ.get("REFS_DEV", "cuda"))          # 重训天花板（refs2）在 CPU 服务器 上跑：REFS_DEV=cpu
import ccs.g3 as G
import ccs.g3w2 as W

world = sys.argv[1]
D = os.environ.get("REFS_DIR", f"results/cb_{world}/T_periodic")          # 测代码时可指向 G3S 的 T_periodic（种子 400–407）
seeds = [int(x) for x in os.environ.get("REFS_SEEDS", "600,601,602,603,604,605,606,607").split(",")]
SMOKE = bool(os.environ.get("REFS_SMOKE"))
n, K, BS = len(seeds), G.K, G.BS
if world == "g3":
    gen, rules, var_cpu = G.eval_sets()
    from ccs.active import n_actions, sample_states
    from ccs.active2 import is_noisy
    rng0 = np.random.default_rng(9000); sample_states(1500, 4, rng0)
    gen_a = rng0.integers(0, n_actions(4), 1500)
    gen_a[np.isin(gen_a, [1 + d for d, _ in G.RULES]) | is_noisy(gen_a, 4)] = 0
    rule_a = [np.full(300, 1 + d) for d, _ in G.RULES]
    Pop = G.PopG3
else:
    gen, gen_a, rules, rule_a, var_cpu = W.eval_sets()
    Pop = W.PopW2
var = var_cpu.to(V.DEV)
st = torch.load(f"{D}/state_t3000.pt", weights_only=False)["pop"]
BX, BT = st["bufX"], st["bufT"]                                            # (n, 192000, balls, ·)，按时间顺序
ev = [json.loads(l) for l in open(f"{D}/events.jsonl", encoding="utf-8") if '"metric"' in l]
tick_rule = {}
for e in ev:
    for t in range(e["tick"] - 4, e["tick"] + 1):
        tick_rule[t] = e["rule"]
sample_rule = np.array([[tick_rule[s // G.BATCH + 1][i] for s in range(BX.shape[1])] for i in range(n)])
out = {"world": world}

T_gen = gen[1].to(V.DEV)
out["floor_gen"] = float(((T_gen ** 2) / var).mean())
out["floor_rule"] = {str(r): float(((rules[r][1].to(V.DEV) ** 2) / var).mean()) for r in range(len(rules))}


# refs2（11-27 下午）：第一版天花板没训到收敛（≤4 万步，T_periodic 一生 12 万步；停时每 2,500 步仍降约 1%）。
# 重训：REFS_GEN_ONLY=1 只训一般本领；最多 REFS_MAX 步；每 REFS_EVERY 步评估；最近 REFS_PATIENCE 步内相对改善 < 1% 才停。
GEN_ONLY = bool(os.environ.get("REFS_GEN_ONLY"))
MAX = int(os.environ.get("REFS_MAX", 40_000)); EVERY = int(os.environ.get("REFS_EVERY", 2_500)); PAT = int(os.environ.get("REFS_PATIENCE", 0))
TAG = os.environ.get("REFS_TAG", "")


def fit(idx_per_seed, eval_fn, max_steps=None, every=None, tag=""):
    max_steps = max_steps or MAX; every = every or EVERY
    if SMOKE:
        max_steps, every = 200, 100
    pop = Pop(seeds, G.ALL_CONDS["T_periodic"])
    rng = [np.random.default_rng(31_000 + s) for s in seeds]
    best = None; hist = []
    for step in range(1, max_steps + 1):
        xb, tb = [], []
        for i in range(n):
            ii = idx_per_seed[i][rng[i].integers(0, len(idx_per_seed[i]), (K, BS))]
            xb.append(BX[i][ii]); tb.append(BT[i][ii])
        pop._train_mem(pop.slow, xb, tb)
        if step % every == 0:
            e = eval_fn(pop); hist.append(e.tolist())
            m = float(np.nanmean(e))
            print(f"  {tag} step {step}: {m:.4f}", flush=True)
            if PAT:
                back = PAT // every
                if len(hist) > back and m > np.mean(hist[-1 - back]) * 0.99:
                    break
            else:
                if best is not None and m > best * 0.99:
                    break
            best = m if best is None else min(best, m)
    return hist


for T in ((3000,) if GEN_ONLY else (2000, 3000)):
    idx = [np.arange(T * G.BATCH) for _ in range(n)]
    h = fit(idx, lambda p: p.errs(*gen, gen_a, var), tag=f"gen t{T}")
    out[f"ceiling_gen_t{T}"] = h[-1] if len(h) < 2 else min(h, key=lambda v: np.mean(v))
out["ceiling_rule_t3000"] = {}
for r in ([] if GEN_ONLY else range(len(rules))):
    idx = [np.flatnonzero(sample_rule[i] == r) for i in range(n)]
    have = [len(x) > 0 for x in idx]
    if not any(have):
        continue
    idx = [x if len(x) else np.arange(1) for x in idx]
    h = fit(idx, lambda p: np.where(have, p.errs(*rules[r], rule_a[r], var), np.nan), max_steps=20_000, tag=f"rule {r}")
    out["ceiling_rule_t3000"][str(r)] = min(h, key=lambda v: np.nanmean(v))
json.dump(out, open(f"results/cb_refs_{world}{TAG}{'_smoke' if SMOKE else ''}.json", "w", encoding="utf-8"))
print("DONE refs", world)

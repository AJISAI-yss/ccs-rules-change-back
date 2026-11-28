"""L7 开跑前校准（预注册 §2.16 L7，规则在看校准数据之前写定）：由种子 99、100 的 L7_hyp（LR_THR = 无穷大）定 LR_THR。

正确答案：质疑始于换规则后 10 tick 内且该规则以前出现过 → 上次这条规则那一段结束时采用的观点；没出现过 → "new"；
不在换规则附近 → 维持当前观点（质疑开始时的 cur）。
LR_THR = max(20, 1.5 × 验证 ≥ 3 tick 时"错误候选领先"的最大领先幅度)。
  python tools/l7_calibrate.py results/life7_calib
"""
import glob
import json
import sys

import numpy as np

E = 150
d = sys.argv[1] if len(sys.argv) > 1 else "results/life7_calib"
wrong, right, n_doubt = [], [], 0
for f in sorted(glob.glob(f"{d}/L7_hyp_s*.json")):
    r = json.load(open(f))
    sched = r["config"]["schedule"]
    ticks = np.array(r["ticks"]); cur = np.array(r["cur"])
    end_ctx = {}                                                        # 段号 → 该段结束时采用的观点
    for k in range(len(ticks) // (E // 5)):
        end_ctx[k] = int(cur[(ticks - 1) // E == k][-1])
    ev = r["events"]
    for e in ev:
        if e["kind"] != "doubt":
            continue
        n_doubt += 1
        t0, ep = e["tick"], e["tick"] // E
        if t0 % E < 10 and ep >= 1:
            rr = sched[ep]
            prev = [k for k in range(ep) if sched[k] == rr]
            answer = end_ctx[prev[-1]] if prev else "new"
        else:
            answer = e["cur"]
        if answer == e["cur"]:                                          # 2026-11-24 校准后改：维持现状由"stay"草稿代表
            answer = "stay"
        for v in ev:
            if v["kind"] == "verify" and v["tick"] > t0 and v["tick"] <= t0 + 21 and v["n_ver"] >= 3:
                if v["tick"] - v["n_ver"] != t0:                         # 属于这次质疑
                    continue
                (right if v["best"] == answer else wrong).append(v["margin"])
thr = max(20.0, 1.5 * max(wrong)) if wrong else 20.0
print(f"质疑 {n_doubt} 次；验证 ≥3 tick 的记录：正确领先 {len(right)} 条（领先幅度中位数 {np.median(right) if right else float('nan'):.1f}），"
      f"错误领先 {len(wrong)} 条（最大 {max(wrong) if wrong else float('nan'):.1f}）→ LR_THR = {thr:.1f}")

"""W2 判定（预注册 §2.18b，开跑前写定）：主判定用 G3 的同一份代码（summarize_g3.py，G3_DIR=results/w2，G3_LABEL=W2），
再加描述：C_sleep（扩展条件，不参与阈值与判定）对 CCS 的一般本领与 AUC；各条件的房间状态与实际触发规则的比例。
  .venv/Scripts/python.exe summarize_w2.py   → results/w2_summary.md
"""
import json
import os
import runpy
import sys

import numpy as np

BASE = os.environ.get("W2_DIR", "results/w2")
os.environ["G3_DIR"], os.environ["G3_LABEL"] = BASE, "W2"
sys.argv = [sys.argv[0]]
g = runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "summarize_g3.py"), run_name="__main__")
L = list(g["L"])
TOTAL, E, n, seeds = g["TOTAL"], g["E"], g["n"], g["seeds"]


def load(c):
    m = {}
    for line in open(f"{BASE}/{c}/events.jsonl", encoding="utf-8"):
        e = json.loads(line)
        if e["kind"] == "metric":
            m[e["tick"]] = e
    return m


M = {c: load(c) for c in ("CCS", "T_online", "T_periodic", "T_online_deup", "C_sleep") if os.path.exists(f"{BASE}/{c}/events.jsonl")}
L.append("\n## W2 描述（不进判定）\n")
if "C_sleep" in M and max(M["C_sleep"]) == TOTAL:
    assert M["C_sleep"][TOTAL]["rule"] == M["CCS"][TOTAL]["rule"]
    gen_t = [t for t in range(25, TOTAL + 1, 25) if t > 1500]
    gc = {c: np.array([np.mean([M[c][t]["gen"][i] for t in gen_t]) for i in range(n)]) for c in ("CCS", "C_sleep")}
    d = gc["C_sleep"] - gc["CCS"]
    L.append(f"- **C_sleep 对 CCS 的一般本领（后半生，配对）：** {d.mean() / gc['CCS'].mean():+.1%}（配对差 {d.mean():+.4f}，2·SE {2 * d.std(ddof=1) / np.sqrt(n):.4f}，"
             f"{int((d < 0).sum())}/{n} 种子更好）；C_sleep {gc['C_sleep'].mean():.4f}，CCS {gc['CCS'].mean():.4f}")
    ticks = list(range(5, TOTAL + 1, 5)); epoch = (np.array(ticks) - 1) // E
    rule = np.array([M["CCS"][t]["rule"] for t in ticks])
    kinds = g["kinds"]
    for kind in ("new", "old"):
        a = {c: np.array([np.mean([np.mean([M[c][t]["trig"][i] for t, ep in zip(ticks, epoch) if ep == k])
                                   for k in range(1, TOTAL // E) if kinds[(i, k)] == kind]) for i in range(n)]) for c in ("CCS", "C_sleep")}
        L.append(f"- C_sleep 对 CCS 的{'新' if kind == 'new' else '旧'}规则 AUC：{(a['C_sleep'].mean() - a['CCS'].mean()) / a['CCS'].mean():+.1%}")
else:
    L.append("- C_sleep 没有跑完，不报。")
for c, m in M.items():
    ks = [t for t in sorted(m) if "speed" in m[t]]
    sp = np.mean([m[t]["speed"] for t in ks]); vm = np.mean([m[t]["vmax"] for t in ks]); tr = np.mean([m[t]["trig_rate"] for t in ks])
    L.append(f"- {c}：房间里球的平均速度 {sp:.2f}，碰到限速的比例 {vm:.2%}，所选动作触发当前规则的比例 {tr:.2%}，一生成员梯度步 {m[max(m)]['member_steps']}")
open("results/w2_summary.md" if BASE == "results/w2" else f"{BASE}/summary_w2.md", "w", encoding="utf-8", newline="").write("\n".join(L) + "\n")
print("\n".join(L[-(len(M) + 4):]))

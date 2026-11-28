"""G3S 判定（预注册 §2.18c，2026-11-26 开跑前写定）：C_sleep 在两个环境（机关世界、W2 持续场景）用全新种子 400–407 确认。
每个环境用 G3 的同一份判定代码（summarize_g3.py，被检验条件 = C_sleep，条件 = C_sleep, CCS, T_online, T_periodic），再按 §2.18c 给总判定。
  .venv/Scripts/python.exe summarize_g3s.py   → results/g3s_summary.md
  环境变量 G3S_DIRS="目录1,目录2" 可改数据目录（只用于用已看过的数据测代码）
"""
import contextlib
import io
import os
import runpy
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DIRS = os.environ.get("G3S_DIRS", "results/g3s_g3,results/g3s_w2").split(",")
NAMES = ["环境 1（机关世界）", "环境 2（W2 持续场景）"]
CONDS = "C_sleep,CCS,T_online,T_periodic"

out, V = [], []
for k, (d, name) in enumerate(zip(DIRS, NAMES)):
    os.environ.update(G3_DIR=d, G3_LABEL=f"S{k + 1}", G3_CONDS=CONDS, G3_TESTED="C_sleep")
    sys.argv = [sys.argv[0]]
    with contextlib.redirect_stdout(io.StringIO()):
        g = runpy.run_path(os.path.join(HERE, "summarize_g3.py"), run_name="__main__")
    L = list(g["L"])
    L[0] = L[0].replace(f"# S{k + 1} 汇总", f"# S{k + 1} {name}")
    M, n, TOTAL, auc = g["M"], g["n"], g["TOTAL"], g["auc"]
    gen_t = [t for t in range(25, TOTAL + 1, 25) if t > 1500]
    gc = {c: np.array([np.mean([M[c][t]["gen"][i] for t in gen_t]) for i in range(n)]) for c in ("C_sleep", "CCS")}
    dd = gc["C_sleep"] - gc["CCS"]
    L.append(f"\n**C_sleep 对 CCS（描述，配对）：** 一般本领 {dd.mean() / gc['CCS'].mean():+.1%}（2·SE {2 * dd.std(ddof=1) / np.sqrt(n) / gc['CCS'].mean():.1%}，{int((dd < 0).sum())}/{n} 种子更好）；"
             + "；".join(f"{'新' if kd == 'new' else '旧'}规则 AUC {(auc('C_sleep', kd).mean() - auc('CCS', kd).mean()) / auc('CCS', kd).mean():+.1%}" for kd in ("new", "old")))
    if os.path.exists(os.path.join(d, "C_sleep", "events.jsonl")) and "speed" in next(iter(M["C_sleep"].values())):
        for c in CONDS.split(","):
            ks = [t for t in sorted(M[c]) if "speed" in M[c][t]]
            L.append(f"- {c}：房间球速 {np.mean([M[c][t]['speed'] for t in ks]):.2f}，碰到限速 {np.mean([M[c][t]['vmax'] for t in ks]):.2%}，触发当前规则 {np.mean([M[c][t]['trig_rate'] for t in ks]):.2%}")
    out += L
    V.append((g["va"], g["vb"], g["vc"]))

a_ok = all(v[0] == "支持" for v in V); b_ok = all(v[1] == "支持" for v in V); nc = sum(v[2] == "支持" for v in V)
if a_ok and b_ok and nc == 2:
    verdict = "支持"
elif a_ok and b_ok and nc == 1:
    verdict = "部分支持（一般本领依赖环境）"
elif a_ok and b_ok:
    verdict = "未支持（C_sleep 只补回部分代价）"
else:
    verdict = "规则上的优势未在两个环境都保住（如实报告）"
out.append("\n## G3S 总判定（§2.18c）\n")
for name, v in zip(NAMES, V):
    out.append(f"- {name}：Sa {v[0]}，Sb {v[1]}，Sc {v[2]}")
out.append(f"\n**G3S：{verdict}**")
open("results/g3s_summary.md" if DIRS == ["results/g3s_g3", "results/g3s_w2"] else os.path.join(DIRS[0], "summary_g3s.md"), "w", encoding="utf-8", newline="").write("\n".join(out) + "\n")
print("\n".join(out))

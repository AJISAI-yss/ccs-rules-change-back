"""CB 判定（预注册 §2.18d 定稿 + 11-27 凌晨补写的判定口径，看结果前写定）。
  CB-①：CCS 对 CLS_ER，新规则首次到达、旧规则恢复各自配对差 ≥ 20% 且 > 2·SE；阈值用该种子 8 个条件的最低误差 × 2。两个环境都满足 → 支持；一个 → 部分支持；都不 → 未支持。
  CB-②：C_sleep_32k 按 G3S 的三条（summarize_g3.py，条件 C_sleep_32k、CCS、T_online、T_periodic）每个环境分别判。
         两环境三条都满足 → 支持；Sa、Sb 都满足、Sc 只一个环境 → 部分支持；Sc 两个都不满足 → 未支持；Sa 或 Sb 有不满足 → 如实报告。
  CB-③：环境 1 C_sleep 对 T_periodic 一般本领，种子 400–407（results/g3s_g3）+ 600–607（results/cb_g3）合起来：点估计 ≤ 5% → 维持，否则改写；报 95% 区间。
  .venv/Scripts/python.exe summarize_cb.py      → results/cb_summary.md
"""
import contextlib
import io
import os
import runpy
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ENVS = [("results/cb_g3", "环境 1（机关世界）"), ("results/cb_w2", "环境 2（W2 持续场景）")]
ALL = "CCS,CLS_ER,CLS_ER20,C_sleep,C_sleep_32k,C_sleep_4k,T_online,T_periodic"


def g3(d, conds, tested, label):
    os.environ.update(G3_DIR=d, G3_LABEL=label, G3_CONDS=conds, G3_TESTED=tested)
    sys.argv = [sys.argv[0]]
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(os.path.join(HERE, "summarize_g3.py"), run_name="__main__")


def done(d):
    try:
        g3(d, ALL, "CCS", "chk"); return True
    except (AssertionError, FileNotFoundError, KeyError, ValueError):
        return False


def gen_seed(g, c):
    M, n, TOTAL = g["M"], g["n"], g["TOTAL"]
    ts = [t for t in range(25, TOTAL + 1, 25) if t > 1500]
    return np.array([np.mean([M[c][t]["gen"][i] for t in ts]) for i in range(n)])


L = ["# CB 汇总：文献基线 CLS-ER 与存储对齐（§2.18d）\n"]
pick = open("results/cb_dev/pick.txt").read().strip()
L.append(f"CLS_ER = 开发阶段选出的 {pick}（α 0.99、λ 0.01、r_P 0.9、r_S 0.1）；CLS_ER20 = 同参数、每 tick 20 步（描述）。")
V1, V2, G1 = [], [], None
for d, name in ENVS:
    if not done(d):
        L.append(f"\n## {name}\n\n（未跑完，不判定）"); V1.append(None); V2.append(None); continue
    L.append(f"\n## {name}")
    g = g3(d, ALL, "CCS", "CB")
    if d.endswith("cb_g3"):
        G1 = g
    n = g["n"]
    # CB-①
    ok = []
    for kind, nm in (("new", "新规则首次到达"), ("old", "旧规则恢复")):
        a, b = g["per_seed"]("CCS", kind), g["per_seed"]("CLS_ER", kind)
        dd = a - b; rel = dd.mean() / b.mean(); se = dd.std(ddof=1) / np.sqrt(n)
        w = rel <= -0.20 and abs(dd.mean()) > 2 * se; ok.append(w)
        L.append(f"- CB-① {nm}：CCS {a.mean():.1f} 对 CLS_ER {b.mean():.1f} tick，{rel:+.1%}（2·SE {2 * se:.1f} tick，{int((dd < 0).sum())}/{n} 种子 CCS 更快）→ {'满足' if w else '不满足'}")
    V1.append(all(ok))
    gc, gl = gen_seed(g, "CCS"), gen_seed(g, "CLS_ER")
    L.append(f"- 描述：一般本领 CCS {gc.mean():.4f} 对 CLS_ER {gl.mean():.4f}（{gc.mean() / gl.mean() - 1:+.1%}）")
    # 全条件描述
    L.append("\n| 条件 | 新规则 tick | 旧规则 tick | AUC 新 / 旧 | 一般本领（后半生） | 成员步 |\n|---|---|---|---|---|---|")
    for c in ALL.split(","):
        L.append(f"| {c} | {g['per_seed'](c, 'new').mean():.1f} | {g['per_seed'](c, 'old').mean():.1f} | {g['auc'](c, 'new').mean():.3f} / {g['auc'](c, 'old').mean():.3f} | "
                 f"{gen_seed(g, c).mean():.4f} | {g['M'][c][g['TOTAL']]['member_steps']} |")
    # CB-②
    h = g3(d, "C_sleep_32k,CCS,T_online,T_periodic", "C_sleep_32k", "CB2")
    V2.append((h["va"], h["vb"], h["vc"]))
    gs, gp = gen_seed(h, "C_sleep_32k"), gen_seed(h, "T_periodic")
    L.append(f"\n- CB-②（C_sleep_32k，存储 1/6）：Sa {h['va']}，Sb {h['vb']}，Sc {h['vc']}（一般本领对 T_periodic {gs.mean() / gp.mean() - 1:+.1%}）")
    for c in ("C_sleep", "C_sleep_4k"):
        L.append(f"- 描述：{c} 一般本领对 T_periodic {gen_seed(g, c).mean() / gen_seed(g, 'T_periodic').mean() - 1:+.1%}")

L.append("\n## 判定\n")
if None not in V1:
    k = sum(V1)
    L.append(f"**CB-①（分开存放 vs 权重平均）：{'支持' if k == 2 else ('部分支持' if k == 1 else '未支持')}**")
if None not in V2:
    ab = all(v[0] == "支持" and v[1] == "支持" for v in V2); nc = sum(v[2] == "支持" for v in V2)
    v2 = ("支持" if nc == 2 else ("部分支持" if nc == 1 else "未支持（存储减到六分之一，一般本领的修复不再成立）")) if ab else "Sa 或 Sb 未在两个环境都满足（如实报告）"
    L.append(f"\n**CB-②（六分之一存储）：{v2}**")
if G1 is not None:
    h0 = g3("results/g3s_g3", "C_sleep,CCS,T_online,T_periodic", "C_sleep", "S1")
    cs = np.concatenate([gen_seed(h0, "C_sleep"), gen_seed(G1, "C_sleep")])
    tp = np.concatenate([gen_seed(h0, "T_periodic"), gen_seed(G1, "T_periodic")])
    rel = cs.mean() / tp.mean() - 1
    rng = np.random.default_rng(0)
    bs = [cs[i].mean() / tp[i].mean() - 1 for i in (rng.integers(0, len(cs), len(cs)) for _ in range(4000))]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    L.append(f"\n**CB-③（环境 1 压线复现，16 个种子）：** C_sleep 对 T_periodic 一般本领 {rel:+.2%}（95% 区间 [{lo:+.1%}, {hi:+.1%}]；种子 600–607 单独 {gen_seed(G1, 'C_sleep').mean() / gen_seed(G1, 'T_periodic').mean() - 1:+.2%}）→ **{'维持' if rel <= 0.05 else '改写为差约 5–6%，略超边界'}**")
open("results/cb_summary.md", "w", encoding="utf-8", newline="").write("\n".join(L) + "\n")
print("\n".join(L))

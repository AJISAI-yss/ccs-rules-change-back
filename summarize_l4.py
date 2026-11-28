"""L4 判定（预注册 §2.16 L4，开跑前写定）。"""
import glob
import json

import numpy as np

R = {}
for f in glob.glob("results/life4/*.json"):
    r = json.load(open(f)); R[(r["cond"], r["seed"])] = r
S = sorted({s for _, s in R})
auc = {c: np.array([[np.mean(R[(c, s)]["curves"][k]) for k in range(6)] for s in S]) for c in ("L4_seq", "L4_phys")}
L = [f"# L4 汇总（{len(R)} 个 run，种子 {S}）\n", "各规则 AUC（规则段内新规则误差曲线均值，越低越快；种子均值）：\n",
     "| 条件 | 规则0 反向 | 规则1 归零 | 规则2 加倍 | 规则3 反向 | 规则4 归零 | 规则5 加倍 |", "|---|---|---|---|---|---|---|"]
for c in auc:
    L.append(f"| {c} | " + " | ".join(f"{v:.3f}" for v in auc[c].mean(0)) + " |")


def rel_test(a, b, thr):
    d = a - b; rel = d.mean() / b.mean(); se = d.std(ddof=1) / np.sqrt(len(d))
    return rel <= -thr and abs(d.mean()) > 2 * se, rel, se


late_seq, early_seq = auc["L4_seq"][:, 3:].mean(1), auc["L4_seq"][:, :3].mean(1)
ok_a, rel_a, se_a = rel_test(late_seq, early_seq, 0.20)
late_phys, early_phys = auc["L4_phys"][:, 3:].mean(1), auc["L4_phys"][:, :3].mean(1)
ctrl = abs(late_phys.mean() - early_phys.mean()) / early_phys.mean()
ok_b, rel_b, se_b = rel_test(late_seq, late_phys, 0.20)
L.append(f"\n**L4a（越学越快）：** L4_seq 后三条 vs 前三条 {rel_a:+.1%}（SE {se_a:.3f}）→ **{'支持' if ok_a else '未支持'}**")
L.append(f"  对照检查：L4_phys 后三条 vs 前三条 {(late_phys.mean() - early_phys.mean()) / early_phys.mean():+.1%} → {'难度配平' if ctrl < 0.20 else '难度没配平，L4a 记为不可靠'}")
L.append(f"**L4b（不只是物理更熟）：** L4_seq 后三条 vs L4_phys 后三条 {rel_b:+.1%}（SE {se_b:.3f}）→ **{'支持' if ok_b else '未支持'}**")
L.append("\n各种子（L4_seq 后三条 / 前三条 / L4_phys 后三条）：")
for i, s in enumerate(S):
    L.append(f"- s{s}: {late_seq[i]:.3f} / {early_seq[i]:.3f} / {late_phys[i]:.3f}")
ge = np.array([R[("L4_seq", s)]["gen_end"] for s in S]).mean(0)
L.append(f"\n描述：L4_seq 每段末一般动力学误差 {np.round(ge, 3).tolist()}；L4_phys 物理预学后 {np.mean([R[('L4_phys', s)]['gen_pre'] for s in S]):.3f}")
open("results/life4_summary.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))

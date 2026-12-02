"""L4c 判定（预注册 §2.16 L4c，开跑前写定）。L4 结果作对照（同在 G15 CPU、同一经历流）。
L4c-d 算力对照（L4_seq2x，L4c 结果出来后补写、开跑前写定）：结果齐了才判定。"""
import glob
import json

import numpy as np

R = {}
for d in ("life4", "life4c"):
    for f in glob.glob(f"results/{d}/*.json"):
        r = json.load(open(f)); R[(r["cond"], r["seed"])] = r
CONDS = ("L4_seq", "L4_phys", "L4c_seq", "L4c_phys")
S = sorted({s for c, s in R if c == "L4c_seq"})
for c in CONDS:
    assert all((c, s) in R for s in S), f"{c} 缺种子"
auc = {c: np.array([[np.mean(R[(c, s)]["curves"][k]) for k in range(6)] for s in S]) for c in CONDS}
late = {c: auc[c][:, 3:].mean(1) for c in CONDS}
early = {c: auc[c][:, :3].mean(1) for c in CONDS}


def rel_test(a, b, thr=0.20):
    d = a - b; rel = d.mean() / b.mean(); se = d.std(ddof=1) / np.sqrt(len(d))
    return rel <= -thr and abs(d.mean()) > 2 * se, rel, 2 * se / b.mean()


L = [f"# L4c 汇总（双记忆版越学越快；种子 {S}；L4 行为对照）\n",
     "各规则 AUC（规则段内新规则误差曲线均值，越低越快；种子均值）：\n",
     "| 条件 | 规则0 反向 | 规则1 归零 | 规则2 加倍 | 规则3 反向 | 规则4 归零 | 规则5 加倍 | 前三条 | 后三条 |",
     "|---|---|---|---|---|---|---|---|---|"]
for c in CONDS:
    L.append(f"| {c} | " + " | ".join(f"{v:.3f}" for v in auc[c].mean(0)) + f" | {early[c].mean():.3f} | {late[c].mean():.3f} |")

ok_a, rel_a, s_a = rel_test(late["L4c_seq"], early["L4c_seq"])
ctrl = (late["L4c_phys"].mean() - early["L4c_phys"].mean()) / early["L4c_phys"].mean()
ok_b, rel_b, s_b = rel_test(late["L4c_seq"], late["L4_seq"])
ok_c, rel_c, s_c = rel_test(late["L4c_seq"], late["L4c_phys"])
L.append(f"\n**L4c-a（越学越快）：** L4c_seq 后三条 vs 前三条 {rel_a:+.1%}（2·SE 相当于 {s_a:.1%}）→ **{'支持' if ok_a else '未支持'}**")
L.append(f"  对照检查：L4c_phys 后三条 vs 前三条 {ctrl:+.1%} → {'难度配平' if abs(ctrl) < 0.20 else '难度没配平，L4c-a 记为不可靠'}")
L.append(f"**L4c-b（双记忆消除越学越慢）：** L4c_seq 后三条 vs L4_seq 后三条 {rel_b:+.1%}（2·SE 相当于 {s_b:.1%}）→ **{'支持' if ok_b else '未支持'}**")
L.append(f"**L4c-c（不只是物理更熟）：** L4c_seq 后三条 vs L4c_phys 后三条 {rel_c:+.1%}（2·SE 相当于 {s_c:.1%}）→ **{'支持' if ok_c else '未支持'}**")

have2x = all(("L4_seq2x", s) in R for s in S)
if have2x:
    auc["L4_seq2x"] = np.array([[np.mean(R[("L4_seq2x", s)]["curves"][k]) for k in range(6)] for s in S])
    late["L4_seq2x"], early["L4_seq2x"] = auc["L4_seq2x"][:, 3:].mean(1), auc["L4_seq2x"][:, :3].mean(1)
    ok_d, rel_d, s_d = rel_test(late["L4c_seq"], late["L4_seq2x"])
    L.append(f"\n**L4c-d（算力对照）：** L4c_seq 后三条 vs L4_seq2x 后三条 {rel_d:+.1%}（2·SE 相当于 {s_d:.1%}）→ **"
             + ("支持：L4c-b 的优势不是算力带来的" if ok_d else "未支持：L4c-b 改记为不能与算力区分") + "**")
    _, r2, s2 = rel_test(late["L4_seq2x"], early["L4_seq2x"])
    L.append(f"  描述：L4_seq2x 各规则 AUC {np.round(auc['L4_seq2x'].mean(0), 3).tolist()}；后三条 vs 前三条 {r2:+.1%}（2·SE 相当于 {s2:.1%}）")
else:
    L.append("\nL4c-d（算力对照 L4_seq2x）：结果未齐，暂不判定。")

L.append("\n## 描述\n")
L.append("各种子（L4c_seq 后三条 / 前三条 / L4c_phys 后三条 / L4_seq 后三条）：")
for i, s in enumerate(S):
    L.append(f"- s{s}: {late['L4c_seq'][i]:.3f} / {early['L4c_seq'][i]:.3f} / {late['L4c_phys'][i]:.3f} / {late['L4_seq'][i]:.3f}")
for name, a, b in (("L4c_seq 前三条 vs L4_seq 前三条", early["L4c_seq"], early["L4_seq"]),
                   ("L4c_phys 全部 vs L4_phys 全部", auc["L4c_phys"].mean(1), auc["L4_phys"].mean(1))):
    _, r, s2 = rel_test(a, b)
    L.append(f"- {name}：{r:+.1%}（2·SE 相当于 {s2:.1%}）")
for k in range(3):
    _, r, s2 = rel_test(auc["L4c_seq"][:, k + 3], auc["L4c_seq"][:, k])
    L.append(f"- L4c_seq 规则{k + 3} vs 规则{k}（同效果）：{r:+.1%}（2·SE 相当于 {s2:.1%}）")
for c in ("L4_seq", "L4c_seq") + (("L4_seq2x",) if have2x else ()):
    ge = np.array([R[(c, s)]["gen_end"] for s in S]).mean(0)
    L.append(f"- {c} 每段末一般动力学误差 {np.round(ge, 3).tolist()}")
L.append(f"- 物理预学后一般动力学误差：L4_phys {np.mean([R[('L4_phys', s)]['gen_pre'] for s in S]):.3f}，"
         f"L4c_phys {np.mean([R[('L4c_phys', s)]['gen_pre'] for s in S]):.3f}")
L.append(f"- 墙钟（秒/run，均值）：" + "，".join(f"{c} {np.mean([R[(c, s)]['wall_s'] for s in S]):.0f}" for c in CONDS))
open("results/life4c_summary.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))

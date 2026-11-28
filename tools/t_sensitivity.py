"""论文附录 D：把"差值 > 2·SE"换成配对差的 t 分布 95% 区间，看各主判据的结论是否改变。
python tools/t_sensitivity.py → results/t_sensitivity.md（只读各实验的 summary.md，不重算任何实验）。
"""
import re
import numpy as np

T975 = {3: 3.182, 7: 2.365, 15: 2.131}


def t_sf(t, df):
    """t 分布的上尾概率 P(T > t)，数值积分（无 scipy）。"""
    from math import lgamma, pi, exp, log
    c = exp(lgamma((df + 1) / 2) - lgamma(df / 2)) / (df * pi) ** 0.5
    if t < 0:
        return 1 - t_sf(-t, df)
    xs = np.linspace(t, t + 200, 400001)
    ys = c * (1 + xs ** 2 / df) ** (-(df + 1) / 2)
    return float(np.trapezoid(ys, xs))


def read(path):
    """summary.md → {节序号: {条件: 各种子数组}}，节按"新规则 / 旧规则 / 一般本领"识别。"""
    txt = open(path, encoding="utf-8").read()
    out = {}
    for blk in txt.split("\n## ")[1:]:
        head = blk.split("\n", 1)[0]
        key = "a" if "新规则" in head and "首次" in head else "b" if "旧规则恢复" in head else "c" if "一般本领" in head else None
        if key and key not in out:
            out[key] = {m.group(1): np.array(eval(m.group(2))) for m in re.finditer(r"^\| (\w+) \| [0-9.]+ \| (\[[^\]]+\]) \|", blk, re.M)}
    return out


def raw(x, y, margin=0.0):
    """原始配对差均值、t 95% 区间，以及单侧 p：规则判据 H0 差 ≥ 0；一般预测（非劣效）H0 差 ≥ margin × 对照均值。"""
    d = x - y; n = len(d); se = d.std(ddof=1) / np.sqrt(n); h = T975[n - 1] * se
    p = t_sf((margin * y.mean() - d.mean()) / se, n - 1)
    return d.mean(), d.mean() - h, d.mean() + h, p


def ci(x, y):
    d = x - y; n = len(d); h = T975[n - 1] * d.std(ddof=1) / np.sqrt(n)
    base = y.mean()
    return d.mean() / base, (d.mean() - h) / base, (d.mean() + h) / base, (d.mean() - 2 * d.std(ddof=1) / np.sqrt(n)) / base, (d.mean() + 2 * d.std(ddof=1) / np.sqrt(n)) / base


rows = []
EXP = [("主实验（环境 1）", "results/g3_summary.md", "CCS"), ("环境 2 复现", "results/w2_summary.md", "CCS"),
       ("离线巩固确认，环境 1", "results/g3s_g3/summary.md", "C_sleep"), ("离线巩固确认，环境 2", "results/g3s_w2/summary.md", "C_sleep")]
for name, path, test in EXP:
    D = read(path)
    for k, lab in (("a", "学新规则 tick"), ("b", "恢复旧规则 tick")):
        for base in ("T_online", "T_periodic"):
            r, lo, hi, lo2, hi2 = ci(D[k][test], D[k][base])
            ok_t, ok_2 = (r <= -0.20 and hi < 0), (r <= -0.20 and hi2 < 0)
            rows.append((name, f"{lab}：{test} 对 {base}", r, lo, hi, "满足" if ok_2 else "不满足", "满足" if ok_t else "不满足", raw(D[k][test], D[k][base])))
    base = "T_periodic"
    r, lo, hi, lo2, hi2 = ci(D["c"][test], D["c"][base])
    rows.append((name, f"一般预测：{test} 对 {base}（门槛 ≤ +5%）", r, lo, hi, "满足" if r <= 0.05 else "不满足", "满足" if hi <= 0.05 else "不满足", raw(D["c"][test], D["c"][base], 0.05)))
for name, path in (("文献基线，环境 1", "results/cb_g3/summary.md"), ("文献基线，环境 2", "results/cb_w2/summary.md")):
    D = read(path)
    for k, lab in (("a", "学新规则 tick"), ("b", "恢复旧规则 tick")):
        r, lo, hi, lo2, hi2 = ci(D[k]["CCS"], D[k]["CLS_ER"])
        rows.append((name, f"{lab}：CCS 对 CLS_ER", r, lo, hi, "满足" if hi2 < 0 else "不满足", "满足" if hi < 0 else "不满足", raw(D[k]["CCS"], D[k]["CLS_ER"])))
L = ["# t 分布敏感性检查（论文附录 D）", "", "相对差 = 配对差均值 ÷ 对照均值；区间为配对差的 t 分布 95% 区间（8 个种子，t = 2.365）。",
     "\"原口径\"= 预先登记的规则（规则判据：相对差 ≤ −20% 且差 > 2·SE；一般预测：点估计 ≤ +5%）。\"t 口径\"= 规则判据要求 t 区间不含 0；一般预测按非劣效要求 t 区间上端 ≤ +5%。", "",
     "原始差值以 tick（规则）或误差（一般预测）为单位，不受\"按对照均值换算百分比\"的影响；单侧 p 的零假设：规则判据为\"差 ≥ 0\"，一般预测为\"差 ≥ 5% × 对照均值\"（非劣效）。Holm 校正把 24 项作为一个族（α = 0.05）。",
     "| 实验 | 比较 | 相对差 | 原始差值（t 95% 区间） | 单侧 p | Holm 后 | 原口径 | t 口径 |", "|---|---|---|---|---|---|---|---|"]
ps = np.array([r[7][3] for r in rows]); order = np.argsort(ps); m = len(ps); holm = np.zeros(m, bool); stop = False
for rank, i in enumerate(order):
    if not stop and ps[i] <= 0.05 / (m - rank):
        holm[i] = True
    else:
        stop = True
fmt = lambda v: f"{v:+.1f}" if abs(v) >= 1 else f"{v:+.4f}"
L += [f"| {a} | {b} | {r:+.1%} | {fmt(rw[0])}（{fmt(rw[1])} – {fmt(rw[2])}） | {rw[3]:.1e} | {'显著' if holm[k] else '不显著'} | {o2} | {ot} |"
      for k, (a, b, r, lo, hi, o2, ot, rw) in enumerate(rows)]
L += ["", "宽度稳健性检验（4 个种子，t = 3.182）：宽度 256 的新规则优势 +38.5%，t 区间半宽 12.7 个百分点（门槛 +22.3%，区间不含 0）；旧规则 +38.6%，半宽 18.3 个百分点（门槛 +24.3%，区间不含 0）。按原登记的规则（均值达到门槛、且显著不为 0），两项在 t 口径下仍满足；若要求区间下端也达到门槛，旧规则一项不满足（下端 +20.3%）。"]
changed = [r for r in rows if r[5] != r[6]]
L += ["", f"Holm 校正后显著：{int(holm.sum())}/{m} 项。不显著的：" + "；".join(f"{a}·{b}" for k, (a, b, *_ ) in enumerate(rows) if not holm[k])]
L += ["", f"**结论改变的比较：{len(changed)} 项。**" + ("".join(f" {a}·{b}（原口径{o2} → t 口径{ot}）；" for a, b, _, _, _, o2, ot, _ in changed))]
open("results/t_sensitivity.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))

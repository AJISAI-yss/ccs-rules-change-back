"""缩放检验判定（预注册 §2.19b 定稿，2026-11-26 晚，开跑前）。
每个宽度 d ∈ {32, 64, 128, 256}：CCS 与 T_online，种子 700–703，机关世界，1,500 tick。
AUC = 第 1 段起每段当前规则误差的平均（新 / 旧规则分开，同 G3）；优势 = (T_online − CCS) / T_online，按种子配对。
S-a（优势保持）：新规则与旧规则各自判——d = 256 的平均优势 ≥ d = 64 平均优势的一半，且 d = 256 的优势 > 2·SE。
两项都满足 → 支持；只一项 → 部分支持；都不满足 → 未支持。描述：一般本领（tick 751–1500）、两条件绝对误差随宽度、优势随 log d 的斜率、墙钟。
  .venv/Scripts/python.exe summarize_scale.py      → results/scale_summary.md
"""
import json
import os

import numpy as np

E, WIDTHS, CONDS = 150, (32, 64, 128, 256), ("CCS", "T_online")


def per_seed(path):
    ev = [json.loads(l) for l in open(path, encoding="utf-8") if '"metric"' in l]
    n = len(ev[0]["trig"]); new, old, gen = [], [], []
    for i in range(n):
        seg = {}
        for e in ev:
            seg.setdefault((e["tick"] - 1) // E, (e["rule"][i], []))[1].append(e["trig"][i])
        seen, a_new, a_old = set(), [], []
        for k in sorted(seg):
            r, v = seg[k]
            if k >= 1:
                (a_old if r in seen else a_new).append(np.mean(v))
            seen.add(r)
        new.append(np.mean(a_new)); old.append(np.mean(a_old) if a_old else np.nan)
        gen.append(np.mean([e["gen"][i] for e in ev if "gen" in e and 750 < e["tick"] <= 1500]))
    return np.array(new), np.array(old), np.array(gen)


R = {d: {c: per_seed(f"results/scale_d{d}/{c}/events.jsonl") for c in CONDS} for d in WIDTHS if os.path.exists(f"results/scale_d{d}/CCS/events.jsonl")}
L = ["# 缩放检验汇总（§2.19b）\n", "| 宽度 | CCS 新 / 旧 AUC | T_online 新 / 旧 AUC | 优势 新 / 旧 | 一般本领 CCS / T_online |", "|---|---|---|---|---|"]
adv = {}
for d in R:
    a = [(R[d]["T_online"][k] - R[d]["CCS"][k]) / R[d]["T_online"][k] for k in (0, 1)]
    adv[d] = a
    L.append(f"| {d} | {np.nanmean(R[d]['CCS'][0]):.3f} / {np.nanmean(R[d]['CCS'][1]):.3f} | {np.nanmean(R[d]['T_online'][0]):.3f} / {np.nanmean(R[d]['T_online'][1]):.3f} | "
             f"{np.nanmean(a[0]):+.1%} / {np.nanmean(a[1]):+.1%} | {np.mean(R[d]['CCS'][2]):.4f} / {np.mean(R[d]['T_online'][2]):.4f} |")
if 64 in adv and 256 in adv:
    ok = []
    for k, nm in ((0, "新规则"), (1, "旧规则")):
        a64, a256 = np.nanmean(adv[64][k]), adv[256][k]
        se2 = 2 * np.nanstd(a256, ddof=1) / np.sqrt(np.sum(~np.isnan(a256)))
        o = np.nanmean(a256) >= 0.5 * a64 and np.nanmean(a256) > se2
        ok.append(o)
        L.append(f"\n**S-a {nm}：** d=256 优势 {np.nanmean(a256):+.1%}（2·SE {se2:.1%}），d=64 优势 {a64:+.1%} 的一半 = {0.5 * a64:+.1%} → {'满足' if o else '不满足'}")
    v = "支持" if all(ok) else ("部分支持" if any(ok) else "未支持")
    L.append(f"\n**缩放检验：{v}**")
    ld = np.log(list(adv));
    for k, nm in ((0, "新规则"), (1, "旧规则")):
        L.append(f"- 描述：{nm}优势对 log d 的斜率 {np.polyfit(ld, [np.nanmean(adv[d][k]) for d in adv], 1)[0]:+.3f}")
open("results/scale_summary.md", "w", encoding="utf-8", newline="").write("\n".join(L) + "\n")
print("\n".join(L))

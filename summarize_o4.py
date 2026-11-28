"""O4a 慢记忆的定期巩固、O5a 好奇心的采样偏差（预注册 §2.21，2026-11-25 开跑前写定；两者判定规则相同）。

  python summarize_o4.py dev [o4|o5]       开发选择（种子 200–207）→ results/<实验>_dev_choice.json，最后一行 CHOICE <名字> / CHOICE NONE
  python summarize_o4.py confirm [o4|o5]   确认判定（种子 300–315，两组各 8 个）→ results/<实验>_summary.md
O5a 的基线 CCS 直接用 O4a 的运行（同程序、同种子、同设备，确定性已核对）；O4a 没走到确认时用 results/o5_confirm_* 里的 CCS。
"""
import json
import os
import sys

import numpy as np

E, TOTAL = 150, 3000
EXP = sys.argv[2] if len(sys.argv) > 2 else "o4"
CANDS = {"o4": ["C_sleep", "C_half", "C_bounded"], "o5": ["C_iw", "C_split", "C_eps75"]}[EXP]
PREFER = {"o4": ("C_bounded", "存储少"), "o5": ("C_eps75", "最简单")}[EXP]          # 与当选者相差不到 2% 时改选它
NAME = {"o4": "O4a", "o5": "O5a"}[EXP]


def dev_groups():
    return [{c: ("results/o4_dev" if c == "CCS" else f"results/{EXP}_dev") for c in ["CCS"] + CANDS}]


def confirm_groups(choice):
    G = []
    for part in "ab":
        ccs = f"results/o4_confirm_{part}" if os.path.exists(f"results/o4_confirm_{part}/CCS/events.jsonl") else f"results/{EXP}_confirm_{part}"
        G.append({"CCS": ccs, choice: f"results/{EXP}_confirm_{part}"})
    return G


def load(base, cond):
    ev = [json.loads(l) for l in open(os.path.join(base, cond, "events.jsonl"), encoding="utf-8")]
    m = {}
    for e in ev:
        if e["kind"] == "metric":
            m[e["tick"]] = e                                              # 续跑后的重复 tick 以后写的为准
    assert max(m) == TOTAL and sorted(m) == list(range(5, TOTAL + 1, 5)), f"{base}/{cond} 没跑完或有缺"
    return ev[0]["seeds"], m


def measures(groups, conds):
    """每个条件：按种子拼起来的 一般本领（1501–3000）、新 / 旧规则 AUC、首次到达阈值（共同阈值：同种子各条件最低误差 × 2）。"""
    seeds, M = [], {c: {} for c in conds}
    per = {c: {"gen": [], "auc_new": [], "auc_old": [], "t_new": [], "t_old": []} for c in conds}
    ticks = list(range(5, TOTAL + 1, 5)); epoch = (np.array(ticks) - 1) // E; n_ep = TOTAL // E
    gen_t = [t for t in range(25, TOTAL + 1, 25) if t > 1500]
    for grp in groups:
        L = {c: load(grp[c], c) for c in conds}
        s0 = L[conds[0]][0]
        assert all(L[c][0] == s0 for c in conds), "种子不一致"
        seeds += s0
        trig = {c: np.array([L[c][1][t]["trig"] for t in ticks]) for c in conds}
        rule = np.array([L[conds[0]][1][t]["rule"] for t in ticks])
        for c in conds:
            assert (np.array([L[c][1][t]["rule"] for t in ticks]) == rule).all(), "规则日程不一致"
        for i in range(len(s0)):
            kinds, seen = {}, set()
            for k in range(n_ep):
                r = rule[epoch == k, i][0]; kinds[k] = "old" if r in seen else "new"; seen.add(r)
            thr = {r: 2 * min(trig[c][rule[:, i] == r, i].min() for c in conds) for r in set(rule[:, i])}
            for c in conds:
                tt = {}
                for k in range(n_ep):
                    sel = epoch == k; r = rule[sel, i][0]
                    hit = np.where(trig[c][sel, i] <= thr[r])[0]
                    tt[k] = (hit[0] + 1) * 5 if len(hit) else 150
                p = per[c]
                p["gen"].append(np.mean([L[c][1][t]["gen"][i] for t in gen_t]))
                p["auc_new"].append(np.mean([trig[c][epoch == k, i].mean() for k in range(1, n_ep) if kinds[k] == "new"]))
                p["auc_old"].append(np.mean([trig[c][epoch == k, i].mean() for k in range(1, n_ep) if kinds[k] == "old"]))
                p["t_new"].append(np.mean([tt[k] for k in range(n_ep) if kinds[k] == "new"]))
                p["t_old"].append(np.mean([tt[k] for k in range(n_ep) if kinds[k] == "old"]))
    return seeds, {c: {k: np.array(v) for k, v in per[c].items()} for c in conds}


def table(per, conds):
    L = ["| 条件 | 一般本领（后半生） | 新规则 AUC | 旧规则 AUC | 新规则 tick | 旧规则 tick |", "|---|---|---|---|---|---|"]
    for c in conds:
        p = per[c]
        L.append(f"| {c} | {p['gen'].mean():.4f} | {p['auc_new'].mean():.4f} | {p['auc_old'].mean():.4f} | {p['t_new'].mean():.1f} | {p['t_old'].mean():.1f} |")
    return L


def dev():
    conds = ["CCS"] + CANDS
    seeds, per = measures(dev_groups(), conds)
    b = per["CCS"]
    L = [f"# {NAME} 开发阶段（种子 {seeds}，不进判定）", ""] + table(per, conds) + [""]
    ok = {}
    for c in CANDS:
        rn, ro = per[c]["auc_new"].mean() / b["auc_new"].mean(), per[c]["auc_old"].mean() / b["auc_old"].mean()
        ok[c] = rn <= 1.10 and ro <= 1.10
        L.append(f"- {c}：AUC 比基线 新 {rn - 1:+.1%} / 旧 {ro - 1:+.1%} → {'保留' if ok[c] else '淘汰（差超过 10%）'}；一般本领比基线 {per[c]['gen'].mean() / b['gen'].mean() - 1:+.1%}")
    elig = [c for c in CANDS if ok[c]]
    choice = None
    if elig:
        choice = min(elig, key=lambda c: per[c]["gen"].mean())
        pc, why = PREFER
        if choice != pc and pc in elig and (per[pc]["gen"].mean() - per[choice]["gen"].mean()) / per[choice]["gen"].mean() < 0.02:
            L.append(f"- {pc} 的一般本领与 {choice} 相差不到 2% → 按规则改选 {pc}（{why}）")
            choice = pc
    L += ["", f"**当选：{choice if choice else '无（没有候选满足 AUC 条件）→ ' + NAME + ' 在开发阶段结束，记为未支持'}**"]
    print("\n".join(L))
    open(f"results/{EXP}_dev_summary.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump({"choice": choice, "seeds": seeds, **{c: {k: v.tolist() for k, v in per[c].items()} for c in conds}},
              open(f"results/{EXP}_dev_choice.json", "w"), indent=1)
    print(f"CHOICE {choice if choice else 'NONE'}")


def confirm():
    choice = json.load(open(f"results/{EXP}_dev_choice.json"))["choice"]
    conds = ["CCS", choice]
    seeds, per = measures(confirm_groups(choice), conds)
    b, c = per["CCS"], per[choice]; n = len(seeds)
    d = c["gen"] - b["gen"]; rel = d.mean() / b["gen"].mean(); se = d.std(ddof=1) / np.sqrt(n)
    one = rel <= -0.05 and -d.mean() > 2 * se
    rn, ro = c["auc_new"].mean() / b["auc_new"].mean(), c["auc_old"].mean() / b["auc_old"].mean()
    two = rn <= 1.10 and ro <= 1.10
    verdict = "支持" if one and two else ("部分支持" if one else "未支持")
    L = [f"# {NAME} 确认（{choice} vs CCS，种子 {seeds[0]}–{seeds[-1]}，{n} 个）", ""] + table(per, conds) + ["",
         f"- **{NAME}-① 一般本领**：{choice} 比 CCS {rel:+.1%}（配对差 {d.mean():+.4f}，2·SE {2 * se:.4f}；{int((d < 0).sum())}/{n} 个种子更好）→ {'满足' if one else '不满足'}",
         f"- **{NAME}-② 规则 AUC 不差超过 10%**：新 {rn - 1:+.1%}、旧 {ro - 1:+.1%} → {'满足' if two else '不满足'}",
         "", f"**{NAME}：{verdict}**", "", "## 描述", "",
         f"- 各种子一般本领 CCS {np.round(b['gen'], 4).tolist()}；{choice} {np.round(c['gen'], 4).tolist()}",
         f"- 首次到达阈值（共同阈值）新 / 旧：CCS {b['t_new'].mean():.1f} / {b['t_old'].mean():.1f}；{choice} {c['t_new'].mean():.1f} / {c['t_old'].mean():.1f}",
         "- 参照（不同种子，不配对）：G3 的 T_periodic 一般本领 0.0648、CCS 0.0951"]
    print("\n".join(L))
    open(f"results/{EXP}_summary.md", "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    {"dev": dev, "confirm": confirm}[sys.argv[1]]()

"""L7 的补充描述（不进判定）：各条件两两配对比较、逐种子主判据、按质疑类型分开的采用正确率。python tools/l7_describe.py"""
import runpy, io, contextlib, numpy as np
from collections import Counter
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path("summarize_l7.py")
S, R, rule, epoch, E, n_ep, cmp = g["S"], g["R"], g["rule"], g["epoch"], g["E"], g["n_ep"], g["cmp"]
AO, AN, AH, G = g["AO"], g["AN"], g["AH"], g["G"]
print("逐种子 旧规则 AUC：")
for c in ("L7_replay", "L7_hyp", "L7_passive", "L7_noverify", "L7_dual"):
    print(f"  {c:12s}", np.round(AO[c], 3).tolist())
rel = (AO["L7_hyp"] - AO["L7_replay"]) / AO["L7_replay"]
print("hyp vs replay 旧规则 逐种子相对差", np.round(rel, 3).tolist())
relh = (AH["L7_hyp"] - AH["L7_replay"]) / AH["L7_replay"]
print("hyp vs replay 留出 逐种子相对差", np.round(relh, 3).tolist(), "更好的种子", int((relh < 0).sum()))
print("\n两两配对（a vs b：相对差，2·SE）：")
for a, b in [("L7_noverify", "L7_replay"), ("L7_passive", "L7_replay"), ("L7_hyp", "L7_passive"), ("L7_noverify", "L7_passive"), ("L7_dual", "L7_replay")]:
    out = []
    for nm, M in (("旧", AO), ("新", AN), ("留出", AH), ("一般", G)):
        _, r, s2 = cmp(M[a], M[b], 0); d = M[a] - M[b]
        out.append(f"{nm} {r:+.1%}（{'过 2SE' if abs(d.mean()) > s2 else '不过 2SE'}）")
    print(f"  {a} vs {b}：" + "；".join(out))
print("\n按质疑类型分开的采用正确率（口径同 summarize_l7.accuracy）：")
for c in ("L7_hyp", "L7_passive", "L7_noverify"):
    tally = {k: [0, 0] for k in ("new", "recall", "stay")}; whats = {k: Counter() for k in tally}
    for s in S:
        i = S.index(s); r_ = R[(c, s)]; cur = np.array(r_["cur"]); endc = {k: int(cur[epoch == k][-1]) for k in range(n_ep)}
        ev = r_["events"]
        for e in ev:
            if e["kind"] != "doubt":
                continue
            t0, ep = e["tick"], e["tick"] // E
            if t0 % E < 10 and ep >= 1:
                rr = rule[i, epoch == ep][0]; prev = [k for k in range(ep) if rule[i, epoch == k][0] == rr]
                ans = ("recall", endc[prev[-1]]) if prev else ("new", None)
            else:
                ans = ("stay", None)
            ad = next((a for a in ev if a["kind"] == "adopt" and a["tick"] >= t0), None)
            if ad is None:
                continue
            k = ans[0]; tally[k][1] += 1; whats[k][ad["what"]] += 1
            if k == "new":
                tally[k][0] += ad["what"] == "new"
            elif k == "recall":
                tally[k][0] += (ad["what"] == "recall" and ad["ctx"] == ans[1]) or (ad["what"] == "stay" and ad["prev"] == ans[1])
            else:
                tally[k][0] += ad["what"] == "stay"
    print(f"  {c}：" + "；".join(f"{k} {v[0]}/{v[1]} = {v[0] / max(v[1], 1):.2f} 采用分布 {dict(whats[k])}" for k, v in tally.items()))

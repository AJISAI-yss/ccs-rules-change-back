"""O2 情境检测（预注册 §2.21 O2）：在逐 tick 的"自信地错"统计量 z 上比较报警方法。

  python tools/o2_detect.py dev                 开发阶段：L6_slow / L6_fast 种子 0–7，扫描参数，按写定的规则选出一个配置
  python tools/o2_detect.py confirm <目录>      确认阶段：新种子的运行（JSON 里有 z 与 config.schedule），当选配置 vs z > 30
"""
import glob
import json
import os
import sys

import numpy as np

WARM, MERGE, HIT_WIN, FA_WIN, E = 30, 10, 10, 30, 150


def changes_of(cfg, total):
    sch = cfg["schedule"]
    return [E * k for k in range(1, total // E) if sch[k] != sch[k - 1]]


def onsets(flags):
    """逐 tick 的报警标志 → 报警起始时刻（前 WARM tick 不报，MERGE tick 内的连续报警算一次）。"""
    out, last = [], -10 ** 9
    for t, f in enumerate(flags):
        if t >= WARM and f:
            if t - last > MERGE:
                out.append(t)
            last = t
    return out


def score(al, ch, total):
    hits, lat = 0, []
    for c in ch:
        h = [a - c for a in al if c <= a <= c + HIT_WIN]
        if h:
            hits += 1; lat.append(h[0])
    fa = sum(1 for a in al if not any(c <= a <= c + FA_WIN for c in ch))
    return hits / max(len(ch), 1), fa * 1000.0 / total, (float(np.median(lat)) if lat else np.nan)


# ---------- 检测器：输入 z（逐 tick），输出逐 tick 的报警标志 ----------
def det_thresh(z, thr):
    return z > thr


def det_cusum(z, k, h, win=50):
    x = np.log(np.maximum(z, 1e-6)); S = 0.0; out = np.zeros(len(x), bool)
    for t in range(len(x)):
        ref = x[max(0, t - win):t]
        if len(ref) < 10:
            continue
        sd = ref.std() + 1e-6
        S = max(0.0, S + (x[t] - ref.mean()) / sd - k)
        if S > h:
            out[t] = True; S = 0.0
    return out


def det_bocpd(z, hazard, thr, rmax=300, short=5):
    """Adams & MacKay (2007)：log z 的高斯模型，正态-伽马共轭先验；报警 = 最近 short tick 内开始新段的后验概率 > thr。"""
    x = np.log(np.maximum(z, 1e-6))
    mu0, k0, a0, b0 = float(np.median(x[:WARM])), 1.0, 1.0, 1.0
    R = np.array([1.0]); mu = np.array([mu0]); kk = np.array([k0]); aa = np.array([a0]); bb = np.array([b0])
    out = np.zeros(len(x), bool)
    from math import lgamma
    lg = np.vectorize(lgamma)
    for t in range(len(x)):
        xt = x[t]
        df = 2 * aa; scale = np.sqrt(bb * (kk + 1) / (aa * kk))
        u = (xt - mu) / scale
        logp = lg((df + 1) / 2) - lg(df / 2) - 0.5 * np.log(df * np.pi) - np.log(scale) - (df + 1) / 2 * np.log1p(u * u / df)
        p = np.exp(logp - logp.max())
        growth = R * p * (1 - hazard); cp = (R * p * hazard).sum()
        R = np.concatenate([[cp], growth]); R /= R.sum()
        mu_n = (kk * mu + xt) / (kk + 1); kk_n = kk + 1; aa_n = aa + 0.5; bb_n = bb + kk * (xt - mu) ** 2 / (2 * (kk + 1))
        mu = np.concatenate([[mu0], mu_n]); kk = np.concatenate([[k0], kk_n]); aa = np.concatenate([[a0], aa_n]); bb = np.concatenate([[b0], bb_n])
        if len(R) > rmax:
            R, mu, kk, aa, bb = R[:rmax], mu[:rmax], kk[:rmax], aa[:rmax], bb[:rmax]; R /= R.sum()
        out[t] = R[:short].sum() > thr and t >= WARM
    return out


CONFIGS = ([("thresh", dict(thr=v)) for v in (10, 15, 20, 30, 40, 60, 80, 120)]
           + [("cusum", dict(k=k, h=h)) for k in (0.25, 0.5, 1.0) for h in (2, 4, 6, 8, 12, 16)]
           + [("bocpd", dict(hazard=hz, thr=th)) for hz in (1 / 50, 1 / 150, 1 / 300) for th in (0.3, 0.5, 0.7, 0.9)])
DET = {"thresh": det_thresh, "cusum": det_cusum, "bocpd": det_bocpd}


def load(paths):
    runs = []
    for p in paths:
        d = json.load(open(p))
        z = np.array(d["z"], float); runs.append((os.path.basename(p), z, changes_of(d["config"], len(z)), d["seed"]))
    return runs


def evaluate(runs, name, kw):
    rows = [score(onsets(DET[name](z, **kw)), ch, len(z)) for _, z, ch, _ in runs]
    return np.array(rows)


def fmt(kw):
    return ",".join(f"{k}={v:.4g}" for k, v in kw.items())


def dev():
    runs = load(sorted(glob.glob("results/life6/L6_slow_s*.json")) + sorted(glob.glob("results/life6/L6_fast_s*.json")))
    print(f"开发数据：{len(runs)} 个运行（L6_slow / L6_fast，种子 0–7），每个 {len(runs[0][1])} tick，换规则 {len(runs[0][2])} 次")
    base = evaluate(runs, "thresh", dict(thr=30.0))
    rb, fb, lb = base[:, 0].mean(), base[:, 1].mean(), np.nanmedian(base[:, 2])
    print(f"基线 z > 30：召回率@10 {rb:.3f}，误报 {fb:.2f} / 1000 tick，延迟中位数 {lb:.1f}")
    res = []
    for name, kw in CONFIGS:
        r = evaluate(runs, name, kw)
        res.append((name, kw, r[:, 0].mean(), r[:, 1].mean(), np.nanmedian(r[:, 2])))
        print(f"  {name:6s} {fmt(kw):28s} 召回 {res[-1][2]:.3f}  误报 {res[-1][3]:6.2f}  延迟 {res[-1][4]:.1f}", flush=True)
    ok = [x for x in res if x[2] >= rb - 0.05]
    best = min(ok, key=lambda x: x[3])
    print(f"\n当选（召回 ≥ {rb - 0.05:.3f} 中误报最少）：{best[0]} {fmt(best[1])}，召回 {best[2]:.3f}，误报 {best[3]:.2f}（基线的 {best[3] / fb:.0%}），延迟 {best[4]:.1f}")
    json.dump({"method": best[0], "params": best[1], "dev": {"recall": best[2], "fa_per_1000": best[3], "latency": best[4]},
               "baseline_dev": {"recall": rb, "fa_per_1000": fb, "latency": lb}}, open("results/o2_dev_choice.json", "w"), indent=1)


def confirm(d):
    ch = json.load(open("results/o2_dev_choice.json"))
    runs = load(sorted(glob.glob(os.path.join(d, "*.json"))))
    b = evaluate(runs, "thresh", dict(thr=30.0)); c = evaluate(runs, ch["method"], ch["params"])
    dfa = c[:, 1] - b[:, 1]; red = -dfa.mean() / b[:, 1].mean(); se = dfa.std(ddof=1) / np.sqrt(len(dfa))
    drec = c[:, 0].mean() - b[:, 0].mean()
    a1 = red >= 0.5 and -dfa.mean() > 2 * se; a2 = drec >= -0.05
    verdict = "支持" if a1 and a2 else ("部分支持" if a1 else "未支持")
    print(f"确认（{len(runs)} 个新种子）：误报 {b[:, 1].mean():.2f} → {c[:, 1].mean():.2f}（减少 {red:.0%}，2·SE {2 * se:.2f}）；召回 {b[:, 0].mean():.3f} → {c[:, 0].mean():.3f}；"
          f"延迟 {np.nanmedian(b[:, 2]):.1f} → {np.nanmedian(c[:, 2]):.1f} → **{verdict}**")


if __name__ == "__main__":
    dev() if sys.argv[1] == "dev" else confirm(sys.argv[2])

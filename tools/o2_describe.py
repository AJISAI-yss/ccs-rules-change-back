"""O2 确认的描述项（不进判定）：逐种子、全部配置、"任意报警"召回 / 精确率。python tools/o2_describe.py"""
import sys, glob, numpy as np
sys.path.insert(0, "tools")
import o2_detect as O
runs = O.load(sorted(glob.glob("results/o2_confirm/*.json")))
print("runs", len(runs), "ticks", len(runs[0][1]), "changes", [len(r[2]) for r in runs][:3])
b = O.evaluate(runs, "thresh", dict(thr=30.0)); c = O.evaluate(runs, "thresh", dict(thr=80.0))
print("seed  rec30 rec80  fa30  fa80  lat30 lat80")
for i,(n,z,ch,s) in enumerate(runs):
    print(s, f"{b[i,0]:.3f} {c[i,0]:.3f} {b[i,1]:6.2f} {c[i,1]:6.2f} {b[i,2]} {c[i,2]}")
dr = c[:,0]-b[:,0]
print("recall diff mean %.4f se %.4f  n worse %d / same %d / better %d" % (dr.mean(), dr.std(ddof=1)/4, (dr<0).sum(), (dr==0).sum(), (dr>0).sum()))
dfa = c[:,1]-b[:,1]; print("fa diff mean %.3f se %.3f, seeds fewer %d" % (dfa.mean(), dfa.std(ddof=1)/4, (dfa<0).sum()))
# any-alarm recall (L6 style): any z>thr within 10 ticks after change
def anyrec(thr):
    r=[]
    for n,z,ch,s in runs:
        r.append(np.mean([ (z[c:c+11]>thr).any() for c in ch]))
    return np.mean(r)
print("any-alarm recall 30 %.3f 80 %.3f" % (anyrec(30), anyrec(80)))
# swallowed hits: changes where an onset precedes within MERGE and suppresses
print("\nall configs on confirm (descriptive):")
for name, kw in O.CONFIGS:
    r = O.evaluate(runs, name, kw)
    print(f"  {name:6s} {O.fmt(kw):28s} rec {r[:,0].mean():.3f} fa {r[:,1].mean():6.2f} lat {np.nanmedian(r[:,2]):.1f}")

def stats(runs, name, kw):
    anyr, prec, fa_any = [], [], []
    for n,z,ch,s in runs:
        flags = O.DET[name](z, **kw)
        anyr.append(np.mean([flags[c:c+11].any() for c in ch]))
        al = O.onsets(flags)
        inw = sum(1 for a in al if any(c <= a <= c+O.HIT_WIN for c in ch))
        prec.append(inw/len(al) if al else np.nan)
        # pre-change swallow: changes where flags already on in [c-10,c-1]
        fa_any.append(np.mean([flags[c-O.MERGE:c].any() for c in ch]))
    return np.mean(anyr), np.nanmean(prec), np.mean(fa_any)
for lab, pat in [("dev", ["results/life6/L6_slow_s*.json","results/life6/L6_fast_s*.json"]), ("confirm", ["results/o2_confirm/*.json"])]:
    runs = O.load(sorted(sum([glob.glob(p) for p in pat], [])))
    for name, kw in [("thresh", dict(thr=30.0)), ("thresh", dict(thr=60.0)), ("thresh", dict(thr=80.0)), ("cusum", dict(k=0.25,h=4)), ("bocpd", dict(hazard=1/50,thr=0.3))]:
        a,p,sw = stats(runs, name, kw)
        print(lab, name, O.fmt(kw), "any-alarm recall %.3f  precision(onsets in hit window) %.3f  alarm on in 10 ticks before change %.3f" % (a,p,sw))

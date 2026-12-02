"""V01e（预注册 §2.17e）：从 V01d 迭代个体实际走过的可调项轨迹算出"固定日程"（留一法：种子 s 的日程 = 其余 11 个迭代个体的平均）。
lr、gate_a 取几何平均，eps 取算术平均；每 25 tick 一个点（metric 的间隔）。输出 results/v01e_sched.json。
"""
import glob, json, os
import numpy as np
traj = {}
for f in sorted(glob.glob("results/v01d/g*/events.jsonl")):
    ev = [json.loads(l) for l in open(f, encoding="utf-8")]
    head = next(e for e in ev if e["kind"] == "birth")
    for e in ev:
        if e["kind"] == "metric" and "tun" in e and head["iterate"][e["who"]]:
            traj.setdefault(head["seeds"][e["who"]], {})[e["tick"]] = e["tun"]
seeds = sorted(traj); ticks = sorted(set.intersection(*[set(traj[s]) for s in seeds]))
out = {}
for s in seeds:
    others = [o for o in seeds if o != s]
    out[s] = {t: {"lr": round(float(np.exp(np.mean([np.log(traj[o][t]["lr"]) for o in others]))), 10),
                  "gate_a": round(float(np.exp(np.mean([np.log(traj[o][t]["gate_a"]) for o in others]))), 10),
                  "eps": round(float(np.mean([traj[o][t]["eps"] for o in others])), 10)} for t in ticks}
json.dump({"seeds": seeds, "ticks": ticks, "sched": out}, open("results/v01e_sched.json", "w"))
s0 = seeds[0]
for t in (5, 500, 1000, 1500, 2000, 2500, 3000):
    if t in out[s0]: print(t, {k: round(v, 5) for k, v in out[s0][t].items()})
print(len(seeds), "seeds;", len(ticks), "ticks")

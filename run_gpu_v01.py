"""雏形个体 v0.1（预注册 §2.17b），台式机 GPU（--device dml：DirectML；--device rocm：Windows 原生 ROCm，2026-11-25 起默认），8 个个体一个进程批量地活。

需要临时让出显卡时 外部的暂停脚本 创建 results/.gpu_pause：子进程存档后退出（返回码 3），本脚本等标志消失后让它从存档继续。
tick 1500 处做一次计划内的"中断 → 从存档继续"。

  .venv/Scripts/python.exe run_gpu_v01.py [--ticks 3000] [--device rocm]
文件名以 run_gpu_ 开头：外部的暂停脚本 把它当显卡实验（不降优先级、不挂起，让出显卡时靠暂停标志存档退出）。
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = {"dml": os.path.join(ROOT, ".venv-dml", "Scripts", "python.exe"), "rocm": os.path.join(ROOT, ".venv-rocm", "Scripts", "python.exe")}
FLAG = os.path.join(ROOT, "results", ".gpu_pause")
OUT = os.path.join(ROOT, "results", "v01", "pop")
SEEDS = [0, 0, 1, 1, 2, 2, 3, 3]
ITER = [True, False] * 4


def child(ticks, device):
    # 显卡实验要不停地下发小指令：在"低于正常"优先级下会被满载的 CPU 实验饿着（实测慢约 10 倍），本进程设为正常优先级
    import ctypes
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x20)
    import torch
    if device == "dml":
        import torch_directml
        torch.backends.mha.set_fastpath_enabled(False)
        dev = torch_directml.device()
    else:
        dev = torch.device("cuda")
    sys.path.insert(0, ROOT)
    import ccs.v01 as V
    V.DEV, V.PAUSE_FLAG = dev, FLAG
    S = V.live(SEEDS, ITER, OUT, ticks, log=lambda m: print(m, flush=True))
    sys.exit(3 if S.get("paused") else 0)


def main(ticks, device):
    os.makedirs(OUT, exist_ok=True)
    retries = 0
    for target in (ticks // 2, ticks):                                   # 计划内中断在 ticks/2
        while True:
            while os.path.exists(FLAG):
                time.sleep(30)
            rc = subprocess.call([PY[device], os.path.abspath(__file__), "--child", str(target), "--device", device], cwd=ROOT)
            if rc == 3:
                print(time.strftime("%H:%M:%S"), "paused (flag); waiting", flush=True)
                continue
            if rc != 0 and retries < 3 and os.path.exists(os.path.join(OUT, "state.pt")):    # 2026-11-25：崩溃（含 NaN 防护报错）→ 从最近的干净存档重来，最多 3 次
                retries += 1; print(time.strftime("%H:%M:%S"), f"crashed rc={rc}, retry {retries}/3 from last checkpoint", flush=True); continue
            if rc != 0:
                print("FAILED rc", rc, flush=True); return
            print(time.strftime("%H:%M:%S"), f"reached tick {target}", flush=True)
            break
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticks", type=int, default=3000)
    ap.add_argument("--child", type=int)
    ap.add_argument("--device", default="rocm", choices=["dml", "rocm"])
    a = ap.parse_args()
    child(a.child, a.device) if a.child else main(a.ticks, a.device)

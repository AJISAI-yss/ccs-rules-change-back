# O2 确认：原始数字

`tools/o2_detect.py confirm results/o2_confirm`（CPU 服务器，L6_slow，种子 300–315，11-25 00:12 起，最后一个 08:3x 左右结束）：

```
确认（16 个新种子）：误报 21.44 → 5.62（减少 74%，2·SE 1.12）；召回 0.562 → 0.507；延迟 0.0 → 0.0 → **部分支持**
```

## 逐种子与全部配置（描述，`tools/o2_describe.py` 前半）

```
runs 16 ticks 3000 changes [19, 19, 19]
seed  rec30 rec80  fa30  fa80  lat30 lat80
300 0.474 0.579  20.33   5.00 0.0 0.0
301 0.526 0.368  22.00   6.67 0.0 0.0
302 0.474 0.579  23.00   6.33 0.0 0.0
303 0.579 0.474  22.33   5.67 0.0 0.0
304 0.579 0.526  21.67   4.00 0.0 0.0
305 0.579 0.684  18.33   4.33 0.0 0.0
306 0.632 0.526  20.00   5.67 0.0 0.0
307 0.684 0.684  23.00   7.67 0.0 0.0
308 0.526 0.579  20.33   4.67 0.0 0.0
309 0.421 0.421  20.00   9.00 0.0 0.0
310 0.632 0.421  20.67   6.33 0.0 0.0
311 0.684 0.526  23.67   5.00 0.0 0.5
312 0.474 0.474  24.00   3.00 0.0 0.0
313 0.632 0.368  22.33   5.00 0.0 0.0
314 0.474 0.368  21.33   6.67 0.0 0.0
315 0.632 0.526  20.00   5.00 0.5 0.5
recall diff mean -0.0559 se 0.0286  n worse 9 / same 3 / better 4
fa diff mean -15.812 se 0.562, seeds fewer 16
any-alarm recall 30 0.839 80 0.549

all configs on confirm (descriptive):
  thresh thr=10                       rec 0.112 fa  11.96 lat 0.0
  thresh thr=15                       rec 0.250 fa  21.92 lat 0.0
  thresh thr=20                       rec 0.418 fa  25.31 lat 0.0
  thresh thr=30                       rec 0.562 fa  21.44 lat 0.0
  thresh thr=40                       rec 0.605 fa  16.38 lat 0.0
  thresh thr=60                       rec 0.576 fa   9.38 lat 0.0
  thresh thr=80                       rec 0.507 fa   5.62 lat 0.0
  thresh thr=120                      rec 0.418 fa   2.44 lat 0.0
  cusum  k=0.25,h=2                   rec 0.477 fa  26.69 lat 0.0
  cusum  k=0.25,h=4                   rec 0.526 fa  10.21 lat 0.0
  cusum  k=0.25,h=6                   rec 0.378 fa   3.46 lat 1.0
  cusum  k=0.25,h=8                   rec 0.230 fa   1.15 lat 2.0
  cusum  k=0.25,h=12                  rec 0.095 fa   0.29 lat 4.0
  cusum  k=0.25,h=16                  rec 0.039 fa   0.21 lat 7.0
  cusum  k=0.5,h=2                    rec 0.556 fa  20.29 lat 0.0
  cusum  k=0.5,h=4                    rec 0.441 fa   4.23 lat 0.0
  cusum  k=0.5,h=6                    rec 0.240 fa   0.87 lat 2.0
  cusum  k=0.5,h=8                    rec 0.132 fa   0.25 lat 3.0
  cusum  k=0.5,h=12                   rec 0.049 fa   0.06 lat 5.0
  cusum  k=0.5,h=16                   rec 0.013 fa   0.00 lat 8.0
  cusum  k=1,h=2                      rec 0.556 fa   9.48 lat 0.0
  cusum  k=1,h=4                      rec 0.312 fa   0.69 lat 0.0
  cusum  k=1,h=6                      rec 0.112 fa   0.08 lat 1.8
  cusum  k=1,h=8                      rec 0.049 fa   0.00 lat 3.0
  cusum  k=1,h=12                     rec 0.007 fa   0.00 lat 7.5
  cusum  k=1,h=16                     rec 0.000 fa   0.00 lat nan
  bocpd  hazard=0.02,thr=0.3          rec 0.513 fa   6.48 lat 0.0
  bocpd  hazard=0.02,thr=0.5          rec 0.454 fa   2.92 lat 0.0
  bocpd  hazard=0.02,thr=0.7          rec 0.332 fa   1.27 lat 0.0
  bocpd  hazard=0.02,thr=0.9          rec 0.181 fa   0.23 lat 0.0
  bocpd  hazard=0.006667,thr=0.3      rec 0.444 fa   2.56 lat 0.0
  bocpd  hazard=0.006667,thr=0.5      rec 0.362 fa   1.25 lat 0.0
  bocpd  hazard=0.006667,thr=0.7      rec 0.273 fa   0.52 lat 0.0
  bocpd  hazard=0.006667,thr=0.9      rec 0.155 fa   0.12 lat 0.0
  bocpd  hazard=0.003333,thr=0.3      rec 0.388 fa   1.62 lat 0.0
  bocpd  hazard=0.003333,thr=0.5      rec 0.332 fa   0.71 lat 0.0
  bocpd  hazard=0.003333,thr=0.7      rec 0.247 fa   0.31 lat 0.0
  bocpd  hazard=0.003333,thr=0.9      rec 0.135 fa   0.10 lat 0.0
```

## "任意报警"召回、精确率、换规则前 10 tick 已在报警的比例（描述，`tools/o2_describe.py` 后半）

```
dev thresh thr=30 any-alarm recall 0.918  precision(onsets in hit window) 0.142  alarm on in 10 ticks before change 0.365
dev thresh thr=60 any-alarm recall 0.724  precision(onsets in hit window) 0.332  alarm on in 10 ticks before change 0.109
dev thresh thr=80 any-alarm recall 0.658  precision(onsets in hit window) 0.452  alarm on in 10 ticks before change 0.079
dev cusum k=0.25,h=4 any-alarm recall 0.743  precision(onsets in hit window) 0.275  alarm on in 10 ticks before change 0.161
dev bocpd hazard=0.02,thr=0.3 any-alarm recall 0.618  precision(onsets in hit window) 0.316  alarm on in 10 ticks before change 0.138
confirm thresh thr=30 any-alarm recall 0.839  precision(onsets in hit window) 0.125  alarm on in 10 ticks before change 0.345
confirm thresh thr=60 any-alarm recall 0.641  precision(onsets in hit window) 0.250  alarm on in 10 ticks before change 0.118
confirm thresh thr=80 any-alarm recall 0.549  precision(onsets in hit window) 0.328  alarm on in 10 ticks before change 0.089
confirm cusum k=0.25,h=4 any-alarm recall 0.625  precision(onsets in hit window) 0.227  alarm on in 10 ticks before change 0.181
confirm bocpd hazard=0.02,thr=0.3 any-alarm recall 0.562  precision(onsets in hit window) 0.313  alarm on in 10 ticks before change 0.122
```

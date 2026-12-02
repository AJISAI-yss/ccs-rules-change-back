"""成长世界（阶段 0–4）：一个持续存在、由简到繁、按掌握程度开门的世界。设计见 docs/ccs1_design.md 第 7 节。

· 64 个房间同时存在，每个房间里的球**跨 tick 持续存在**：上一 tick 模拟结束时的状态，就是下一 tick 的开始。
  个体每 tick 在每个房间里做一个动作（不动，或给某个球一个冲量），世界模拟 H = 10 帧，返回 64 条经历。
· 不同房间可以处在不同阶段（球数不同）。为了能放进同一批，所有房间都补齐到 MAX_BALLS 个"位置"，
  不存在的球用掩码标出（present = False）；世界模型用注意力掩码忽略它们（ccs/models.SetTransformer 的 mask 参数）。
· 能量控制：墙壁与碰撞都是弹性的，而每个 tick 都在推球，能量会越积越多。两个 tick 之间速度乘以 DAMP（相当于
  空气阻力），并限制最大速度 V_MAX。这是成长世界与 CCS-0 物理的唯一区别，写在这里以免被误用。

阶段（近期建议，不是固定路线）：
  0 出生：1 个球，没有噪声球、没有机关
  1 多个球：2–4 个球（每个房间重新开始时随机），碰撞
  2 乱动的球：4 个球，最后一个是噪声球（推它时实际方向随机）
  3 隐藏机关：4 个球（含噪声球），第 0 个球是"特别的球"，一条固定的规则（按种子从训练规则里选）
  4 规则会变：同阶段 3，但规则每 150 tick 换一条（40% 回到见过的规则）

规则文法（第一版）：规则 = 谁（第 0 个球）× 做什么（往哪个方向推）× 效果（这 10 帧的重力乘以多少）× 条件（总是）。
  训练规则：方向 {0,1,2,4,5,6} × 倍数 {−1, 0, 2}（18 条）；留出规则：方向 3、7 或倍数 3、0.5 的全部组合（22 条），
  只在考试里出现。以后加"碰撞触发""触发另一条规则""开关条件"等零件时，只扩充这里。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch

from ccs import env
from ccs.active import IMP, N_DIR

H = env.H
MAX_BALLS = 6                       # 考试里会出现 5–6 个球（没见过的球数）
FIN, FOUT = 9, H * 4                # 与 ccs.active2 的特征一致：位置 2、速度 2、g 1、意图冲量 2、噪声标记 1、特别标记 1
N_ROOMS = 64
DAMP, V_MAX = 0.8, 8.0            # 2026-11-24 校准：随机推 500 tick 后平均速度 2.1、95% 分位 4.6、碰到上限 0.4%（接近 CCS-0 初速度 0–4）
G_RANGE, V_RANGE = (5.0, 10.0), (0.0, 4.0)
RULE_PERIOD, RETURN_P = 150, 0.4


# ———————————————————— 规则文法 ————————————————————
@dataclass(frozen=True)
class Rule:
    who: int            # 哪个球（第一版只有第 0 个"特别的球"）
    direction: int      # 往哪个方向推（0–7）
    effect: float       # 这 10 帧的重力倍数
    cond: str = "always"

    def name(self):
        return f"推球{self.who}向{self.direction}→重力×{self.effect:g}"


ALL_DIRS, TRAIN_DIRS = tuple(range(8)), (0, 1, 2, 4, 5, 6)
ALL_MULTS, TRAIN_MULTS = (-1.0, 0.0, 2.0, 3.0, 0.5), (-1.0, 0.0, 2.0)
ALL_RULES = tuple(Rule(0, d, c) for d in ALL_DIRS for c in ALL_MULTS)
TRAIN_RULES = tuple(r for r in ALL_RULES if r.direction in TRAIN_DIRS and r.effect in TRAIN_MULTS)
HELD_RULES = tuple(r for r in ALL_RULES if r not in TRAIN_RULES)


def rule_schedule(seed, n=400):
    """阶段 4 的规则日程（下标指向 TRAIN_RULES）：每段一条，40% 回到见过的，不与上一段相同。"""
    rng = np.random.default_rng(321_000 + seed)
    seq = [int(rng.integers(len(TRAIN_RULES)))]
    for _ in range(n - 1):
        seen = sorted(set(seq))
        r = int(rng.choice(seen)) if rng.random() < RETURN_P else int(rng.integers(len(TRAIN_RULES)))
        while r == seq[-1]:
            r = int(rng.integers(len(TRAIN_RULES)))
        seq.append(r)
    return seq


# ———————————————————— 阶段 ————————————————————
@dataclass(frozen=True)
class Stage:
    sid: int
    balls: tuple            # 每个房间重新开始时，球数从这里随机选
    noisy: bool             # 最后一个球是不是噪声球
    special: bool           # 第 0 个球是不是"特别的球"（有机关）
    rules: str              # none / fixed / schedule
    name: str = ""


STAGES = (
    Stage(0, (1,), False, False, "none", "出生：一个球"),
    Stage(1, (2, 3, 4), False, False, "none", "多个球"),
    Stage(2, (4,), True, False, "none", "乱动的球"),
    Stage(3, (4,), True, True, "fixed", "隐藏机关"),
    Stage(4, (4,), True, True, "schedule", "规则会变"),
)


def n_actions(n_balls):
    return 1 + n_balls * N_DIR


def impulse(a, n_balls):
    """a: (n,) → (n, MAX_BALLS, 2) 意图冲量（只对存在的球）。"""
    imp = np.zeros((len(a), MAX_BALLS, 2))
    k = a > 0
    b, d = (a[k] - 1) // N_DIR, (a[k] - 1) % N_DIR
    assert (b < n_balls[k]).all(), "动作指向了不存在的球"
    ang = d * 2 * math.pi / N_DIR
    imp[np.nonzero(k)[0], b] = IMP * np.stack([np.cos(ang), np.sin(ang)], -1)
    return imp


def features(pos, vel, g, imp, present, noisy_idx, special):
    """(n, MAX_BALLS, FIN)；不存在的球全为 0。noisy_idx：每个房间噪声球的编号（−1 表示没有）。"""
    n = pos.shape[0]
    flags = np.zeros((n, MAX_BALLS, 2))
    rows = np.nonzero(noisy_idx >= 0)[0]
    flags[rows, noisy_idx[rows], 0] = 1
    flags[special, 0, 1] = 1
    x = np.concatenate([pos / env.POS_SCALE, vel / env.VEL_SCALE,
                        np.repeat((g / env.G_SCALE)[:, None, None], MAX_BALLS, 1), imp / env.VEL_SCALE, flags], -1)
    x[~present] = 0
    return x.astype(np.float32)


def targets(pos, vel, y, present):
    cur = np.concatenate([pos, vel], -1)[:, None]
    d = (y - cur) / np.array([env.POS_SCALE] * 2 + [env.VEL_SCALE] * 2)
    t = d.transpose(0, 2, 1, 3).reshape(y.shape[0], y.shape[2], -1)
    t[~present] = 0
    return t.astype(np.float32)


# ———————————————————— 世界 ————————————————————
@dataclass
class Batch:
    x: np.ndarray          # (64, MAX_BALLS, FIN)
    t: np.ndarray          # (64, MAX_BALLS, FOUT)
    present: np.ndarray    # (64, MAX_BALLS) bool
    stage: np.ndarray      # (64,) 每个房间的阶段
    action: np.ndarray     # (64,)
    rule: np.ndarray       # (64,) 生效规则在 ALL_RULES 里的下标（−1 = 没有）
    triggered: np.ndarray  # (64,) 这一 tick 是否触发了规则


class GrowWorld:
    """seed 决定一切随机性（房间初始状态、噪声方向、规则日程）；同样的种子 + 同样的动作 → 逐位相同。"""

    def __init__(self, seed, n_rooms=N_ROOMS, g_range=G_RANGE, v_range=V_RANGE, fixed_rule=None, rule_override=None,
                 noisy_at=None, ball_override=None):
        self.seed, self.n = seed, n_rooms
        self.g_range, self.v_range = g_range, v_range
        self.rng = np.random.default_rng(900_000 + seed)
        self.tick = 0
        self.s3_rule = fixed_rule if fixed_rule is not None else TRAIN_RULES[int(np.random.default_rng(322_000 + seed).integers(len(TRAIN_RULES)))]
        self.sched = rule_schedule(seed)
        self.rule_override = rule_override          # 考试用：所有带规则的房间都用这条（通常是留出规则）
        self.noisy_at = noisy_at                    # 考试用：噪声球放在第几个（没见过的位置）
        self.ball_override = ball_override          # 考试用：球数（如 5、6，没见过的球数）
        self.pos = np.zeros((n_rooms, MAX_BALLS, 2)); self.vel = np.zeros((n_rooms, MAX_BALLS, 2))
        self.g = np.zeros(n_rooms); self.nb = np.zeros(n_rooms, int); self.stage = np.full(n_rooms, -1)
        self.present = np.zeros((n_rooms, MAX_BALLS), bool); self.noisy_idx = np.full(n_rooms, -1)

    # —— 房间 ——
    def _init_rooms(self, rooms, sid):
        st = STAGES[sid]
        for r in rooms:
            nb = self.ball_override or int(self.rng.choice(st.balls))
            p, v, g = env.sample_init(1, nb, self.g_range, self.v_range, self.rng)
            self.pos[r] = 0; self.vel[r] = 0
            self.pos[r, :nb], self.vel[r, :nb], self.g[r] = p[0], v[0], g[0]
            self.nb[r], self.stage[r] = nb, sid
            self.present[r] = False; self.present[r, :nb] = True
            self.noisy_idx[r] = (self.noisy_at if self.noisy_at is not None else nb - 1) if st.noisy else -1

    def assign(self, stage_of_room):
        """stage_of_room: (64,)。阶段变了的房间重新开始（新的一组球），其余房间原样继续。"""
        stage_of_room = np.asarray(stage_of_room)
        for sid in np.unique(stage_of_room):
            rooms = np.nonzero((stage_of_room == sid) & (self.stage != sid))[0]
            if len(rooms):
                self._init_rooms(rooms, int(sid))

    def rule_of(self, sid):
        st = STAGES[sid]
        if st.rules == "none":
            return None
        if self.rule_override is not None:
            return self.rule_override
        if st.rules == "fixed":
            return self.s3_rule
        return TRAIN_RULES[self.sched[self.tick // RULE_PERIOD]]

    def n_actions(self):
        return 1 + self.nb * N_DIR                  # (64,) 每个房间可选的动作数

    # —— 一个 tick ——
    def step(self, a):
        a = np.asarray(a)
        assert (a >= 0).all() and (a < self.n_actions()).all(), "动作超出该房间的范围"
        intent = impulse(a, self.nb)                 # 个体知道的是"想往哪推"
        imp = intent.copy()                          # 实际施加的冲量（噪声球的方向随机）
        noisy_push = (a > 0) & ((a - 1) // N_DIR == self.noisy_idx)
        if noisy_push.any():
            ang = self.rng.uniform(0, 2 * math.pi, noisy_push.sum())
            rows = np.nonzero(noisy_push)[0]
            imp[rows, self.noisy_idx[rows]] = IMP * np.stack([np.cos(ang), np.sin(ang)], -1)
        g_eff = self.g.copy(); rule_ix = np.full(self.n, -1); trig = np.zeros(self.n, bool)
        for sid in np.unique(self.stage):
            rule = self.rule_of(int(sid))
            if rule is None:
                continue
            rows = np.nonzero(self.stage == sid)[0]
            rule_ix[rows] = ALL_RULES.index(rule)
            hit = rows[a[rows] == 1 + rule.who * N_DIR + rule.direction]
            g_eff[hit] *= rule.effect; trig[hit] = True
        special = np.array([STAGES[s].special for s in self.stage])
        x = features(self.pos, self.vel, self.g, intent, self.present, self.noisy_idx, special)
        y = np.zeros((self.n, H, MAX_BALLS, 4))
        v0 = self.vel + imp
        for nb in np.unique(self.nb):                # 按球数分组模拟（物理引擎要求同一批球数相同）
            rows = np.nonzero(self.nb == nb)[0]
            out, _ = env.simulate(self.pos[rows, :nb], v0[rows, :nb], g_eff[rows], frames=H, collide_balls=True)
            y[rows, :, :nb] = out
        t = targets(self.pos, self.vel, y, self.present)
        # 持续存在：模拟结束时的状态就是下一 tick 的开始（两 tick 之间加阻尼与限速）
        end_pos, end_vel = y[:, -1, :, :2], y[:, -1, :, 2:] * DAMP
        sp = np.linalg.norm(end_vel, axis=-1, keepdims=True)
        end_vel = np.where(sp > V_MAX, end_vel * V_MAX / np.maximum(sp, 1e-9), end_vel)
        self.pos = np.where(self.present[..., None], end_pos, 0.0)
        self.vel = np.where(self.present[..., None], end_vel, 0.0)
        self.tick += 1
        return Batch(x, t, self.present.copy(), self.stage.copy(), a.copy(), rule_ix, trig)


def eval_set(stage, seed, n_ticks=8, burn_in=20, **world_kw):
    """某阶段的评估集：一个只有该阶段的新世界，随机动作先跑 burn_in tick（得到持续世界里的典型状态），
    再记录 n_ticks tick 的经历（64 × n_ticks 条）。world_kw 可指定考试用的留出变化（rule_override、noisy_at、
    ball_override、g_range）。"""
    w = GrowWorld(seed, **world_kw)
    w.assign(np.full(w.n, stage))
    rng = np.random.default_rng(910_000 + seed)
    for _ in range(burn_in):
        w.step(rng.integers(0, w.n_actions()))
    xs, ts, ps, acts, trig = [], [], [], [], []
    for _ in range(n_ticks):
        b = w.step(rng.integers(0, w.n_actions()))
        xs.append(b.x); ts.append(b.t); ps.append(b.present); acts.append(b.action); trig.append(b.triggered)
    return (torch.from_numpy(np.concatenate(xs)), torch.from_numpy(np.concatenate(ts)), torch.from_numpy(np.concatenate(ps)),
            np.concatenate(acts), np.concatenate(trig))


# ———————————————————— 开门、自己选、兜底 ————————————————————
@dataclass
class StageController:
    """记录各阶段的期中考成绩，决定什么时候开门；执行世界的兜底规则。分房间的选择由个体自己做（allocate 之前），
    这里只负责：只能分到已开放的阶段；新阶段不低于兜底份额。参数是草案，正式实验开跑前写定。"""
    # 默认值来自 预注册 §2.19c 的校准（2026-11-24，种子 200/201，规则开跑前写定）：门槛 = 1.25 × 只住该阶段 1,200 tick 的可达水平
    master_thr: dict = field(default_factory=lambda: {0: 0.0654, 1: 0.152, 2: 0.1767, 3: 0.6488, 4: 0.5951})
    plateau_k: int = 2               # 最近 k 次考试都没比以往最好成绩好过 noise_tol，算"停止进步"
    noise_tol: float = 0.1134        # 相对改进小于这个算没进步（§2.19c：各阶段"最后 4 次相对标准差×2"的最大值；受阶段 0 未到平台影响，见 §2.19c 结果）
    fallback_after: int = 3          # 门开后连续几次考试
    fallback_low: float = 0.25       # 平均份额低于多少触发兜底
    fallback_step: float = 0.25
    fallback_max: float = 0.75
    opened: list = field(default_factory=lambda: [0])
    scores: dict = field(default_factory=dict)
    share_hist: list = field(default_factory=list)   # 门开后每次考试时它放在最新阶段的份额
    min_share: float = 0.0
    events: list = field(default_factory=list)

    @property
    def newest(self):
        return self.opened[-1]

    def mastered(self, sid):
        s = self.scores.get(sid, [])
        if len(s) < self.plateau_k + 1 or s[-1] > self.master_thr[sid]:
            return False
        best_before = min(s[:-self.plateau_k])
        return all(x > best_before * (1 - self.noise_tol) for x in s[-self.plateau_k:])

    def on_exam(self, tick, scores, share_newest):
        """scores: {阶段: 考分（越低越好）}，考的是所有已开放阶段。
        share_newest：这段时间里**个体自己想要**放在最新阶段的房间比例（兜底执行之前的值），否则兜底会把自己算成"它愿意去"。"""
        for sid, v in scores.items():
            self.scores.setdefault(sid, []).append(float(v))
        if self.newest > 0:
            self.share_hist.append(float(share_newest))
            n = len(self.share_hist)
            if self.min_share == 0.0 and n >= self.fallback_after and np.mean(self.share_hist[-self.fallback_after:]) < self.fallback_low:
                self.min_share = self.fallback_low
                self.events.append({"tick": tick, "kind": "fallback_on", "min_share": self.min_share})
            elif self.min_share > 0.0 and share_newest < self.min_share and self.min_share < self.fallback_max:
                self.min_share = min(self.fallback_max, self.min_share + self.fallback_step)
                self.events.append({"tick": tick, "kind": "fallback_up", "min_share": self.min_share})
        if self.mastered(self.newest) and self.newest + 1 < len(STAGES):
            self.opened.append(self.newest + 1)
            self.share_hist, self.min_share = [], 0.0
            self.events.append({"tick": tick, "kind": "door_open", "stage": self.newest})

    def enforce(self, alloc):
        """alloc: {阶段: 房间数}（个体自己的选择）→ 合法的分配：只含已开放阶段、总数 64、最新阶段不低于兜底份额。"""
        alloc = {s: int(alloc.get(s, 0)) for s in self.opened}
        total = sum(alloc.values())
        if total != N_ROOMS:                         # 按比例补齐 / 削减到 64
            if total == 0:
                alloc = {s: 0 for s in self.opened}; alloc[self.opened[0]] = N_ROOMS
            else:
                scaled = {s: alloc[s] * N_ROOMS / total for s in self.opened}
                alloc = {s: int(math.floor(v)) for s, v in scaled.items()}
                for s in sorted(self.opened, key=lambda s: scaled[s] - alloc[s], reverse=True)[:N_ROOMS - sum(alloc.values())]:
                    alloc[s] += 1
        need = int(math.ceil(self.min_share * N_ROOMS)) - alloc[self.newest]
        others = [s for s in self.opened if s != self.newest]
        while need > 0 and others:
            donor = max(others, key=lambda s: alloc[s])
            if alloc[donor] == 0:
                break
            alloc[donor] -= 1; alloc[self.newest] += 1; need -= 1
        return alloc


def rooms_from_alloc(alloc, current_stage):
    """把 {阶段: 房间数} 变成每个房间的阶段；尽量让已经在某阶段的房间留在原阶段（减少重新开始）。"""
    target = dict(alloc)
    out = np.full(len(current_stage), -1)
    for r, s in enumerate(current_stage):
        if s in target and target[s] > 0:
            out[r] = s; target[s] -= 1
    free = [r for r in range(len(current_stage)) if out[r] < 0]
    for s, k in target.items():
        for _ in range(k):
            out[free.pop(0)] = s
    return out

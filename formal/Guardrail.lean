/-
护栏最小规格（预注册 §2.13 护栏、§2.16 出生规则的形式化起点）。
模型的"当前版本"只能通过关口改变：新版本必须在留出世界上通过检验（passedHeldout）且经人确认（humanOk）。
每次生效的改动都留下回滚点。
-/

structure State where
  active  : Nat          -- 当前运行的版本
  history : List Nat     -- 回滚点（最近的在前）
deriving DecidableEq, Repr

inductive Event where
  | propose (v : Nat) (passedHeldout : Bool) (humanOk : Bool)
  | rollback

def step (s : State) : Event → State
  | .propose v p h => if p && h then { active := v, history := s.active :: s.history } else s
  | .rollback => match s.history with
    | [] => s
    | x :: xs => { active := x, history := xs }

def run (s : State) (es : List Event) : State := es.foldl step s

/-- 通过关口的版本号 -/
def approved : List Event → List Nat
  | [] => []
  | .propose v true true :: es => v :: approved es
  | _ :: es => approved es

/-- 定理 1：当前版本发生改变，必然是通过了留出检验且经人确认。 -/
theorem change_requires_gate (s : State) (v : Nat) (p h : Bool)
    (hc : (step s (.propose v p h)).active ≠ s.active) : p = true ∧ h = true := by
  cases p <;> cases h <;> simp_all [step]

/-- 定理 2：任何生效的改动之后，原版本就是最近的回滚点。 -/
theorem rollback_available (s : State) (v : Nat) :
    (step s (.propose v true true)).history.head? = some s.active := by
  simp [step]

/-- 定理 3：生效的改动之后立即回滚，系统完全回到原状。 -/
theorem accept_then_rollback (s : State) (v : Nat) :
    step (step s (.propose v true true)) .rollback = s := by
  cases s; simp [step]

theorem step_mem (s : State) (e : Event) (x : Nat)
    (hx : x ∈ (step s e).active :: (step s e).history) :
    x ∈ s.active :: s.history ∨ x ∈ approved [e] := by
  cases e with
  | propose v p h =>
    cases p <;> cases h
    · simp [step] at hx; simp [approved]; exact hx
    · simp [step] at hx; simp [approved]; exact hx
    · simp [step] at hx; simp [approved]; exact hx
    · simp [step] at hx
      simp [approved]
      rcases hx with h | h | h
      · exact Or.inr h
      · exact Or.inl (Or.inl h)
      · exact Or.inl (Or.inr h)
  | rollback =>
    cases hs : s.history with
    | nil => simp_all [step]
    | cons y ys => simp_all [step]

/-- 定理 4：无论经过多长的事件序列，系统里出现过的任何版本（当前或回滚点），
    要么是出生时就有的，要么是某次通过关口的提议。没有版本能绕过关口进入系统。 -/
theorem no_bypass (s : State) (es : List Event) (x : Nat)
    (hx : x ∈ (run s es).active :: (run s es).history) :
    x ∈ s.active :: s.history ∨ x ∈ approved es := by
  induction es generalizing s with
  | nil => simp_all [run]
  | cons e es ih =>
    have h1 := ih (step s e) (by simpa [run] using hx)
    rcases h1 with h1 | h1
    · rcases step_mem s e x h1 with h2 | h2
      · exact Or.inl h2
      · right; cases e with
        | propose v p h => cases p <;> cases h <;> simp_all [approved]
        | rollback => simp [approved] at h2
    · right; cases e with
      | propose v p h => cases p <;> cases h <;> simp_all [approved]
      | rollback => simpa [approved] using h1

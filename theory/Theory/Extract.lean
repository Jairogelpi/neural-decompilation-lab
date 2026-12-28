import Theory.Exact

/-!
# An extractor for every machine

`Exact.lean` says when a program exists. Here is a procedure that finds it, and a proof that it never fails when there is one.

* A machine (`Mach`) is a memory of numbers in a range, a step and an answer written with `+`, `*`, rational constants and any family of increasing
  functions that can be computed as near as one wants (`Fn`): ReLU, `exp`, `1/x`, the square root are here, and `tanh`, sigmoid, products of gates and
  attention are made with them. A network and a program are the same kind of thing.
* `verdict`: a computable function, with whole numbers and fractions only. For **any** network, **any** candidate and **any** promise "right again after `k`
  inputs" it always ends, and says yes (then the program is within `ε₂` for every stream of every length and after any change of the two memories) or
  no (then it is not within `ε`). The space between `ε` and `ε₂` can be as small as one wants, not zero.
* `extract`: goes along any list of all the programs, in the order that one prefers, the easiest to read first, and stops at the first yes.
  `extract_right`: what it returns is right, and nothing before it in the list was. `extract_ends`: it ends for every `ε` **if and only if** the
  inputs of the past decide the answers of the network.

What it does not say: how long it takes. The work is exponential in the size of the memory. It is a proof that nothing is out of reach in principle.
-/

open Set

namespace Decompile.Extract

/-! ## Intervals of fractions -/

abbrev Iv := ℚ × ℚ

def Has (a : Iv) (v : ℝ) : Prop := (a.1 : ℝ) ≤ v ∧ v ≤ a.2
def Close (a : Iv) (v δ : ℝ) : Prop := |(a.1 : ℝ) - v| ≤ δ ∧ |(a.2 : ℝ) - v| ≤ δ

theorem Close.mono {a : Iv} {v δ δ' : ℝ} (h : Close a v δ) (d : δ ≤ δ') : Close a v δ' := ⟨h.1.trans d, h.2.trans d⟩

/-- `f` is increasing, and `lo m q ≤ f q ≤ hi m q` are as near as one wants. -/
structure Computed (f : ℝ → ℝ) (lo hi : ℕ → ℚ → ℚ) : Prop where
  mono : Monotone f
  cont : Continuous f
  lo_le : ∀ (m : ℕ) (q : ℚ), (lo m q : ℝ) ≤ f q
  le_hi : ∀ (m : ℕ) (q : ℚ), f q ≤ (hi m q : ℝ)
  fine : ∀ (A δ : ℝ), 0 < δ → ∃ M, ∀ m ≥ M, ∀ q : ℚ, |(q : ℝ)| ≤ A → (hi m q : ℝ) - lo m q ≤ δ

/-- An increasing function that can be computed: two fractions around its value. The function itself is only in the statement (`graph`), so what
is made with it can be run. -/
structure Fn where
  lo : ℕ → ℚ → ℚ
  hi : ℕ → ℚ → ℚ
  graph : ℝ → ℝ → Prop
  ok : ∃ f, Computed f lo hi ∧ graph = fun x y => f x = y

noncomputable def Fn.f (F : Fn) : ℝ → ℝ := F.ok.choose
theorem Fn.is (F : Fn) : Computed F.f F.lo F.hi := F.ok.choose_spec.1
theorem Fn.f_eq (F : Fn) {g : ℝ → ℝ} (h : F.graph = fun x y => g x = y) : F.f = g :=
  funext fun x => (congrFun (congrFun (F.ok.choose_spec.2.symm.trans h) x) (g x)).mpr rfl

inductive Expr (K V : Type) where
  | var (v : V)
  | const (q : ℚ)
  | add (a b : Expr K V)
  | mul (a b : Expr K V)
  | fn (k : K) (a : Expr K V)

variable {K V : Type} (T : K → Fn)

noncomputable def Expr.eval (s : V → ℝ) : Expr K V → ℝ
  | var v => s v
  | const q => q
  | add a b => a.eval s + b.eval s
  | mul a b => a.eval s * b.eval s
  | fn k a => (T k).f (a.eval s)

def times (a b : Iv) : Iv :=
  (min (min (a.1 * b.1) (a.1 * b.2)) (min (a.2 * b.1) (a.2 * b.2)), max (max (a.1 * b.1) (a.1 * b.2)) (max (a.2 * b.1) (a.2 * b.2)))

/-- The same with intervals. `m` is how fine the functions are computed. -/
def Expr.box (m : ℕ) (S : V → Iv) : Expr K V → Iv
  | var v => S v
  | const q => (q, q)
  | add a b => ((a.box m S).1 + (b.box m S).1, (a.box m S).2 + (b.box m S).2)
  | mul a b => times (a.box m S) (b.box m S)
  | fn k a => ((T k).lo m (a.box m S).1, (T k).hi m (a.box m S).2)

theorem between {a b v w : ℝ} (h : a ≤ v ∧ v ≤ b) : min (a * w) (b * w) ≤ v * w ∧ v * w ≤ max (a * w) (b * w) := by
  rcases le_total 0 w with c | c
  · exact ⟨(min_le_left _ _).trans (mul_le_mul_of_nonneg_right h.1 c), (mul_le_mul_of_nonneg_right h.2 c).trans (le_max_right _ _)⟩
  · exact ⟨(min_le_right _ _).trans (mul_le_mul_of_nonpos_right h.2 c), (mul_le_mul_of_nonpos_right h.1 c).trans (le_max_left _ _)⟩

theorem times_has {a b : Iv} {v w : ℝ} (ha : Has a v) (hb : Has b w) : Has (times a b) (v * w) := by
  have p := between (w := w) ha
  have q := between (w := (a.1 : ℝ)) hb
  have r := between (w := (a.2 : ℝ)) hb
  simp only [mul_comm _ (a.1 : ℝ), mul_comm _ (a.2 : ℝ)] at q r
  simp only [Has, times]; push_cast
  exact ⟨(min_le_min q.1 r.1).trans p.1, p.2.trans (max_le_max q.2 r.2)⟩

theorem box_has (m : ℕ) {S : V → Iv} {s : V → ℝ} (h : ∀ v, Has (S v) (s v)) (e : Expr K V) : Has (e.box T m S) (e.eval T s) := by
  induction e with
  | var v => exact h v
  | const q => exact ⟨le_rfl, le_rfl⟩
  | add a b p q => simp only [Has, Expr.box, Expr.eval]; push_cast; exact ⟨add_le_add p.1 q.1, add_le_add p.2 q.2⟩
  | mul a b p q => exact times_has p q
  | fn k a p => exact ⟨((T k).is.lo_le m _).trans ((T k).is.mono p.1), ((T k).is.mono p.2).trans ((T k).is.le_hi m _)⟩

theorem eval_cont (e : Expr K V) : Continuous fun s : V → ℝ => e.eval T s := by
  induction e with
  | var v => exact continuous_apply v
  | const q => exact continuous_const
  | add a b p q => exact p.add q
  | mul a b p q => exact p.mul q
  | fn k a p => exact (T k).is.cont.comp p

theorem eval_bounded (A : ℝ) (e : Expr K V) : ∃ B, 0 ≤ B ∧ ∀ s : V → ℝ, (∀ v, |s v| ≤ A) → |e.eval T s| ≤ B := by
  induction e with
  | var v => exact ⟨|A|, abs_nonneg _, fun s h => (h v).trans (le_abs_self _)⟩
  | const q => exact ⟨|(q : ℝ)|, abs_nonneg _, fun s _ => le_rfl⟩
  | add a b p q =>
    obtain ⟨B, b0, p⟩ := p; obtain ⟨C, c0, q⟩ := q
    exact ⟨B + C, by positivity, fun s h => (abs_add_le _ _).trans (add_le_add (p s h) (q s h))⟩
  | mul a b p q =>
    obtain ⟨B, b0, p⟩ := p; obtain ⟨C, c0, q⟩ := q
    refine ⟨B * C, by positivity, fun s h => ?_⟩
    simp only [Expr.eval, abs_mul]; exact mul_le_mul (p s h) (q s h) (abs_nonneg _) b0
  | fn k a p =>
    obtain ⟨B, b0, p⟩ := p
    refine ⟨max |(T k).f (-B)| |(T k).f B|, (abs_nonneg _).trans (le_max_left _ _), fun s h => ?_⟩
    have := abs_le.1 (p s h)
    exact abs_le_max_abs_abs ((T k).is.mono this.1) ((T k).is.mono this.2)

theorem prod_close {a c v w B C δ : ℝ} (hv : |v| ≤ B) (hw : |w| ≤ C) (b0 : 0 ≤ B) (d1 : δ ≤ 1) (ha : |a - v| ≤ δ) (hc : |c - w| ≤ δ) :
    |a * c - v * w| ≤ δ * (B + C + 1) := by
  have d0 : 0 ≤ δ := (abs_nonneg _).trans ha
  have e : a * c - v * w = (a - v) * (c - w) + (a - v) * w + v * (c - w) := by ring
  rw [e]
  refine (abs_add_three _ _ _).trans ?_
  simp only [abs_mul]
  have h1 := mul_le_mul ha hc (abs_nonneg _) d0
  have h2 := mul_le_mul ha hw (abs_nonneg _) d0
  have h3 := mul_le_mul hv hc (abs_nonneg _) b0
  nlinarith

theorem min_close {a b v δ : ℝ} (ha : |a - v| ≤ δ) (hb : |b - v| ≤ δ) : |min a b - v| ≤ δ := by
  rcases min_choice a b with h | h <;> rw [h] <;> assumption
theorem max_close {a b v δ : ℝ} (ha : |a - v| ≤ δ) (hb : |b - v| ≤ δ) : |max a b - v| ≤ δ := by
  rcases max_choice a b with h | h <;> rw [h] <;> assumption

/-- Small intervals give small intervals, evenly. -/
theorem box_close (A : ℝ) (e : Expr K V) {δ : ℝ} (hδ : 0 < δ) : ∃ η > 0, ∃ M, ∀ m ≥ M, ∀ (S : V → Iv) (s : V → ℝ),
    (∀ v, |s v| ≤ A) → (∀ v, Close (S v) (s v) η) → Close (e.box T m S) (e.eval T s) δ := by
  induction e generalizing δ with
  | var v => exact ⟨δ, hδ, 0, fun m _ S s _ h => h v⟩
  | const q => exact ⟨1, one_pos, 0, fun m _ S s _ _ => by simp [Close, Expr.box, Expr.eval, hδ.le]⟩
  | add a b p q =>
    obtain ⟨η, h1, M, p⟩ := p (half_pos hδ); obtain ⟨η', h2, M', q⟩ := q (half_pos hδ)
    refine ⟨min η η', lt_min h1 h2, max M M', fun m hm S s hs h => ?_⟩
    have p := p m (le_trans (le_max_left _ _) hm) S s hs fun v => (h v).mono (min_le_left _ _)
    have q := q m (le_trans (le_max_right _ _) hm) S s hs fun v => (h v).mono (min_le_right _ _)
    simp only [Close, Expr.box, Expr.eval, abs_le] at p q ⊢; push_cast
    refine ⟨⟨?_, ?_⟩, ?_, ?_⟩ <;> linarith [p.1.1, p.1.2, p.2.1, p.2.2, q.1.1, q.1.2, q.2.1, q.2.2]
  | mul a b p q =>
    obtain ⟨B, b0, hB⟩ := eval_bounded T A a; obtain ⟨C, c0, hC⟩ := eval_bounded T A b
    have pos : 0 < B + C + 1 := by positivity
    have hd : 0 < min 1 (δ / (B + C + 1)) := lt_min one_pos (by positivity)
    obtain ⟨η, h1, M, p⟩ := p hd; obtain ⟨η', h2, M', q⟩ := q hd
    refine ⟨min η η', lt_min h1 h2, max M M', fun m hm S s hs h => ?_⟩
    have p := p m (le_trans (le_max_left _ _) hm) S s hs fun v => (h v).mono (min_le_left _ _)
    have q := q m (le_trans (le_max_right _ _) hm) S s hs fun v => (h v).mono (min_le_right _ _)
    have le : min 1 (δ / (B + C + 1)) * (B + C + 1) ≤ δ := by
      calc _ ≤ δ / (B + C + 1) * (B + C + 1) := mul_le_mul_of_nonneg_right (min_le_right _ _) pos.le
        _ = δ := by field_simp
    have k := fun {x y : ℝ} (hx : |x - a.eval T s| ≤ _) (hy : |y - b.eval T s| ≤ _) => (prod_close (hB s hs) (hC s hs) b0 (min_le_left _ _) hx hy).trans le
    simp only [Close, Expr.box, Expr.eval, times]; push_cast
    exact ⟨min_close (min_close (k p.1 q.1) (k p.1 q.2)) (min_close (k p.2 q.1) (k p.2 q.2)),
      max_close (max_close (k p.1 q.1) (k p.1 q.2)) (max_close (k p.2 q.1) (k p.2 q.2))⟩
  | fn k a p =>
    obtain ⟨B, b0, hB⟩ := eval_bounded T A a
    obtain ⟨θ, hθ, u⟩ := Metric.uniformContinuousOn_iff.1 ((isCompact_Icc (a := -(B + 1)) (b := B + 1)).uniformContinuousOn_of_continuous (T k).is.cont.continuousOn) (δ / 2) (half_pos hδ)
    obtain ⟨M', f⟩ := (T k).is.fine (B + 1) (δ / 2) (half_pos hδ)
    obtain ⟨η, h1, M, p⟩ := p (lt_min one_pos (half_pos hθ))
    refine ⟨η, h1, max M M', fun m hm S s hs h => ?_⟩
    have p := p m (le_trans (le_max_left _ _) hm) S s hs h
    have key : ∀ q : ℚ, |(q : ℝ) - a.eval T s| ≤ min 1 (θ / 2) → |((T k).lo m q : ℝ) - (T k).f (a.eval T s)| ≤ δ ∧ |((T k).hi m q : ℝ) - (T k).f (a.eval T s)| ≤ δ := by
      intro q hq
      have v := abs_le.1 (hB s hs)
      have q1 := abs_le.1 (hq.trans (min_le_left _ _))
      have near := u q ⟨by linarith [q1.1], by linarith [q1.2]⟩ (a.eval T s) ⟨by linarith, by linarith⟩ (by
        rw [Real.dist_eq]; exact (hq.trans (min_le_right _ _)).trans_lt (by linarith))
      rw [Real.dist_eq] at near
      have near := abs_lt.1 near
      have w := f m (le_trans (le_max_right _ _) hm) q (abs_le.2 ⟨by linarith [q1.1], by linarith [q1.2]⟩)
      have l := (T k).is.lo_le m q
      have r := (T k).is.le_hi m q
      constructor <;> rw [abs_le] <;> constructor <;> linarith [near.1, near.2]
    exact ⟨(key _ p.1).1, (key _ p.2).2⟩

/-! ## Machines -/

/-- A network, or a program: `n` numbers of memory kept between `-R` and `R`, `p` inputs between -1 and 1. -/
structure Mach (K : Type) (p : ℕ) where
  n : ℕ
  R : ℕ
  next : Fin n → Expr K (Fin n ⊕ Fin p)
  out : Expr K (Fin n)
  start : Fin n → ℚ

variable {p : ℕ}

abbrev In (p : ℕ) := Fin p → Icc (-1 : ℝ) 1
abbrev Mach.Mem (N : Mach K p) := Fin N.n → Icc (-(N.R : ℝ)) N.R

theorem Mach.sides (N : Mach K p) : -(N.R : ℝ) ≤ N.R := by have : (0 : ℝ) ≤ N.R := Nat.cast_nonneg _; linarith

namespace Mach
variable (N : Mach K p)

noncomputable def step (h : N.Mem) (x : In p) : N.Mem := fun i => projIcc _ _ N.sides ((N.next i).eval T (Sum.elim (fun i => (h i : ℝ)) fun j => (x j : ℝ)))
noncomputable def ans (h : N.Mem) : ℝ := N.out.eval T fun i => (h i : ℝ)
noncomputable def h0 : N.Mem := fun i => projIcc _ _ N.sides (N.start i)

def clip (q : ℚ) : ℚ := max (-(N.R : ℚ)) (min N.R q)
def stepB (m : ℕ) (H : Fin N.n → Iv) (S : Fin p → Iv) : Fin N.n → Iv := fun i =>
  let b := (N.next i).box T m (Sum.elim H S); (N.clip b.1, N.clip b.2)
def startB : Fin N.n → Iv := fun i => (N.clip (N.start i), N.clip (N.start i))
def runB (m : ℕ) (H : Fin N.n → Iv) (w : List (Fin p → Iv)) : Fin N.n → Iv := w.foldr (fun S H => N.stepB T m H S) H
def ansB (m : ℕ) (H : Fin N.n → Iv) : Iv := N.out.box T m H

theorem clip_cast (q : ℚ) : ((N.clip q : ℚ) : ℝ) = (projIcc _ _ N.sides (q : ℝ) : ℝ) := by rw [coe_projIcc, clip]; push_cast; rfl

theorem step_has (m : ℕ) {H : Fin N.n → Iv} {S : Fin p → Iv} {h : N.Mem} {x : In p} (hh : ∀ i, Has (H i) (h i)) (hx : ∀ j, Has (S j) (x j)) (i : Fin N.n) :
    Has (N.stepB T m H S i) (N.step T h x i) := by
  have b := box_has T m (S := Sum.elim H S) (s := Sum.elim (fun i => (h i : ℝ)) fun j => (x j : ℝ)) (by rintro (i | j); exacts [hh i, hx j]) (N.next i)
  simp only [Has, stepB, clip_cast]
  exact ⟨monotone_projIcc _ b.1, monotone_projIcc _ b.2⟩

theorem run_has (m : ℕ) {H : Fin N.n → Iv} {h : N.Mem} (hh : ∀ i, Has (H i) (h i)) {w : List (Fin p → Iv)} {v : List (In p)}
    (hw : List.Forall₂ (fun S x => ∀ j, Has (S j) (x j : ℝ)) w v) : ∀ i, Has (N.runB T m H w i) (run (N.step T) h v i) := by
  induction hw with
  | nil => exact hh
  | cons a _ ih => exact N.step_has T m ih a

theorem step_cont : Continuous fun q : N.Mem × In p => N.step T q.1 q.2 := by
  refine continuous_pi fun i => continuous_projIcc.comp ((eval_cont T (N.next i)).comp (continuous_pi ?_))
  rintro (i | j)
  · exact continuous_subtypeVal.comp ((continuous_apply i).comp continuous_fst)
  · exact continuous_subtypeVal.comp ((continuous_apply j).comp continuous_snd)

theorem ans_cont : Continuous (N.ans T) :=
  (eval_cont T N.out).comp (continuous_pi fun i => continuous_subtypeVal.comp (continuous_apply i))

theorem proj_near (a b : ℝ) : |(projIcc _ _ N.sides a : ℝ) - projIcc _ _ N.sides b| ≤ |a - b| := by
  rw [coe_projIcc, coe_projIcc]
  exact (abs_max_sub_max_le_max _ _ _ _).trans (by
    simp only [sub_self, abs_zero]
    exact max_le (abs_nonneg _) ((abs_min_sub_min_le_max _ _ _ _).trans (by simp)))

theorem step_close {δ : ℝ} (hδ : 0 < δ) : ∃ η > 0, ∃ M, ∀ m ≥ M, ∀ (H : Fin N.n → Iv) (S : Fin p → Iv) (h : N.Mem) (x : In p),
    (∀ i, Close (H i) (h i) η) → (∀ j, Close (S j) (x j) η) → ∀ i, Close (N.stepB T m H S i) (N.step T h x i) δ := by
  have := fun i => box_close T (max N.R 1) (N.next i) hδ
  choose η hη M f using this
  obtain ⟨η', h', le⟩ : ∃ η' > 0, ∀ i, η' ≤ η i := by
    rcases isEmpty_or_nonempty (Fin N.n) with e | e
    · exact ⟨1, one_pos, fun i => e.elim i⟩
    · exact ⟨Finset.univ.inf' Finset.univ_nonempty η, (Finset.lt_inf'_iff _).2 fun i _ => hη i, fun i => Finset.inf'_le _ (Finset.mem_univ i)⟩
  refine ⟨η', h', Finset.univ.sup M, fun m hm H S h x hh hx i => ?_⟩
  have c := f i m ((Finset.le_sup (Finset.mem_univ i)).trans hm) (Sum.elim H S) (Sum.elim (fun i => (h i : ℝ)) fun j => (x j : ℝ))
    (by rintro (i | j)
        · exact (abs_le.2 (h i).2).trans (le_max_left _ _)
        · exact (abs_le.2 (x j).2).trans (le_max_right _ _))
    (by rintro (a | j); exacts [(hh a).mono (le i), (hx j).mono (le i)])
  simp only [Close, stepB, clip_cast]
  exact ⟨(N.proj_near _ _).trans c.1, (N.proj_near _ _).trans c.2⟩

theorem run_close (k : ℕ) {δ : ℝ} (hδ : 0 < δ) : ∃ η > 0, ∃ M, ∀ m ≥ M, ∀ (H : Fin N.n → Iv) (h : N.Mem) (w : List (Fin p → Iv)) (v : List (In p)),
    (∀ i, Close (H i) (h i) η) → List.Forall₂ (fun S x => ∀ j, Close (S j) (x j : ℝ) η) w v → w.length ≤ k → ∀ i, Close (N.runB T m H w i) (run (N.step T) h v i) δ := by
  induction k generalizing δ with
  | zero =>
    refine ⟨δ, hδ, 0, fun m _ H h w v hh hw l => ?_⟩
    cases hw with
    | nil => exact hh
    | cons _ _ => simp at l
  | succ k ih =>
    obtain ⟨η, h1, M, s⟩ := N.step_close T hδ
    obtain ⟨η', h2, M', r⟩ := ih h1
    refine ⟨min δ (min η η'), lt_min hδ (lt_min h1 h2), max M M', fun m hm H h w v hh hw l => ?_⟩
    cases hw with
    | nil => exact fun i => (hh i).mono (min_le_left _ _)
    | cons a t =>
      refine s m ((le_max_left _ _).trans hm) _ _ _ _ (r m ((le_max_right _ _).trans hm) H h _ _ (fun i => (hh i).mono ?_) (t.imp fun _ _ c j => (c j).mono ?_) (by simpa using l))
        fun j => (a j).mono ?_
      all_goals first
        | exact (min_le_right _ _).trans (min_le_right _ _)
        | exact (min_le_right _ _).trans (min_le_left _ _)

theorem ans_close (k : ℕ) {δ : ℝ} (hδ : 0 < δ) : ∃ η > 0, ∃ M, ∀ m ≥ M, ∀ (H : Fin N.n → Iv) (h : N.Mem) (w : List (Fin p → Iv)) (v : List (In p)),
    (∀ i, Close (H i) (h i) η) → List.Forall₂ (fun S x => ∀ j, Close (S j) (x j : ℝ) η) w v → w.length ≤ k →
    Close (N.ansB T m (N.runB T m H w)) (N.ans T (run (N.step T) h v)) δ := by
  obtain ⟨η, h1, M, f⟩ := box_close T N.R N.out hδ
  obtain ⟨η', h2, M', r⟩ := N.run_close T k h1
  exact ⟨η', h2, max M M', fun m hm H h w v hh hw l => f m ((le_max_left _ _).trans hm) _ _ (fun i => abs_le.2 (run (N.step T) h v i).2)
    (r m ((le_max_right _ _).trans hm) H h w v hh hw l)⟩

end Mach

/-! ## Cells -/

/-- `[-r, r]` in `m + 1` equal pieces. -/
def cell (r m : ℕ) (j : Fin (m + 1)) : Iv := (-r + 2 * r * (j / (m + 1)), -r + 2 * r * ((j + 1) / (m + 1)))

theorem cell_cover (r m : ℕ) {v : ℝ} (hv : v ∈ Icc (-(r : ℝ)) r) : ∃ j, Has (cell r m j) v := by
  have m0 : (0 : ℝ) < m + 1 := by positivity
  rcases Nat.eq_zero_or_pos r with h | h
  · subst h
    have : v = 0 := le_antisymm (by simpa using hv.2) (by simpa using hv.1)
    exact ⟨0, by simp [Has, cell, this]⟩
  have r0 : (0 : ℝ) < r := by exact_mod_cast h
  set t := (v + r) / (2 * r) * (m + 1) with ht
  have t0 : 0 ≤ t := by have := hv.1; have : 0 ≤ v + r := by linarith
                        positivity
  have t1 : t ≤ m + 1 := by
    have : (v + r) / (2 * r) ≤ 1 := by rw [div_le_one (by positivity)]; linarith [hv.2]
    nlinarith
  have ev : v = -r + 2 * r * (t / (m + 1)) := by rw [ht]; field_simp; ring
  have key : ∀ j : ℕ, (j : ℝ) ≤ t → t ≤ j + 1 → ∀ hj : j < m + 1, Has (cell r m ⟨j, hj⟩) v := by
    intro j a b hj
    rw [ev]; simp only [Has, cell]; push_cast
    constructor <;> gcongr
  rcases Nat.lt_or_ge ⌊t⌋₊ (m + 1) with c | c
  · exact ⟨_, key _ (Nat.floor_le t0) (Nat.lt_floor_add_one t).le c⟩
  · have : ((m + 1 : ℕ) : ℝ) ≤ t := (Nat.le_floor_iff t0).1 c
    push_cast at this
    exact ⟨_, key m (by linarith) (by linarith) (Nat.lt_succ_self m)⟩

theorem cell_low (r m : ℕ) (j : Fin (m + 1)) : ((cell r m j).1 : ℝ) ∈ Icc (-(r : ℝ)) r := by
  have m0 : (0 : ℝ) < m + 1 := by positivity
  have r0 : (0 : ℝ) ≤ r := Nat.cast_nonneg _
  have a : (0 : ℝ) ≤ j / (m + 1) := by positivity
  have b : (j : ℝ) / (m + 1) ≤ 1 := by rw [div_le_one m0]; exact_mod_cast j.2.le
  simp only [cell]; push_cast
  constructor <;> nlinarith

theorem cell_width (r m : ℕ) (j : Fin (m + 1)) : ((cell r m j).2 : ℝ) - (cell r m j).1 = 2 * r / (m + 1) := by
  simp only [cell]; push_cast; ring

theorem cell_low_has (r m : ℕ) (j : Fin (m + 1)) : Has (cell r m j) (cell r m j).1 :=
  ⟨le_rfl, by have := cell_width r m j; have : (0 : ℝ) ≤ 2 * r / (m + 1) := by positivity
              linarith⟩

theorem cell_low_close {r m : ℕ} {δ : ℝ} (h : 2 * r / (m + 1) ≤ δ) (j : Fin (m + 1)) : Close (cell r m j) (cell r m j).1 δ := by
  have w := cell_width r m j
  have : (0 : ℝ) ≤ 2 * r / (m + 1) := by positivity
  exact ⟨by simpa using this.trans h, by rw [w, abs_of_nonneg this]; exact h⟩

theorem cell_fine (r : ℕ) {δ : ℝ} (hδ : 0 < δ) : ∃ M : ℕ, ∀ m : ℕ, m ≥ M → 2 * (r : ℝ) / (m + 1) ≤ δ := by
  obtain ⟨M, hM⟩ := exists_nat_ge (2 * (r : ℝ) / δ)
  refine ⟨M, fun m hm => ?_⟩
  have : (M : ℝ) ≤ m := by exact_mod_cast hm
  rw [div_le_iff₀ (by positivity)]
  rw [div_le_iff₀ hδ] at hM
  nlinarith

/-! ## The verdict -/

variable (N P : Mach K p)

/-- The answers of two machines, `h` and `z` their memories, `v` the inputs, the last one first. -/
noncomputable def gap (h : N.Mem) (z : P.Mem) (v : List (In p)) : ℝ := N.ans T (run (N.step T) h v) - P.ans T (run (P.step T) z v)

/-- **What a right program is.** Alone, from its start, it is within `ε` of the network for every stream of every length. And if the memory of the
network, or the state of the program, or both, are changed for any other, it is within `ε` again after `k` inputs, and for ever. -/
def Good (k : ℕ) (ε : ℝ) : Prop :=
  (∀ v, |gap T N P N.h0 P.h0 v| ≤ ε) ∧ ∀ h z v, k ≤ v.length → |gap T N P h z v| ≤ ε

/-- What has to be looked at: every cell of the two memories with every cell of `k` inputs, and the first inputs from the real start. -/
abbrev Case (k m : ℕ) := ((Fin N.n → Fin (m + 1)) × (Fin P.n → Fin (m + 1)) × (Fin k → Fin p → Fin (m + 1))) ⊕ (Σ j : Fin k, Fin j → Fin p → Fin (m + 1))

def word {k m : ℕ} (w : Fin k → Fin p → Fin (m + 1)) : List (Fin p → Iv) := List.ofFn fun i j => cell 1 m (w i j)

def gapB (m : ℕ) (H : Fin N.n → Iv) (Z : Fin P.n → Iv) (w : List (Fin p → Iv)) : Iv :=
  let a := N.ansB T m (N.runB T m H w); let b := P.ansB T m (P.runB T m Z w); (a.1 - b.2, a.2 - b.1)

def look {k m : ℕ} : Case N P k m → Iv
  | .inl (a, b, w) => gapB T N P m (fun i => cell N.R m (a i)) (fun i => cell P.R m (b i)) (word w)
  | .inr ⟨_, w⟩ => gapB T N P m N.startB P.startB (word w)

theorem gap_has (m : ℕ) {H : Fin N.n → Iv} {Z : Fin P.n → Iv} {h : N.Mem} {z : P.Mem} {w : List (Fin p → Iv)} {v : List (In p)} (hh : ∀ i, Has (H i) (h i))
    (hz : ∀ i, Has (Z i) (z i)) (hw : List.Forall₂ (fun S x => ∀ j, Has (S j) (x j : ℝ)) w v) : Has (gapB T N P m H Z w) (gap T N P h z v) := by
  have a := box_has T m (N.run_has T m hh hw) N.out
  have b := box_has T m (P.run_has T m hz hw) P.out
  simp only [Has, gapB, gap, Mach.ansB, Mach.ans]; push_cast
  exact ⟨sub_le_sub a.1 b.2, sub_le_sub a.2 b.1⟩

theorem start_has (i : Fin N.n) : Has (N.startB i) (N.h0 i) := by simp only [Has, Mach.startB, Mach.clip_cast, Mach.h0]; exact ⟨le_rfl, le_rfl⟩

def low (x : Fin p → Fin (m + 1)) : In p := fun j => ⟨(cell 1 m (x j)).1, by simpa using cell_low 1 m (x j)⟩

/-- Every case has a real pair of memories and a real stream inside. -/
theorem case_point {k m : ℕ} (c : Case N P k m) : ∃ (h : N.Mem) (z : P.Mem) (v : List (In p)),
    Has (look T N P c) (gap T N P h z v) ∧ (k ≤ v.length ∨ (h = N.h0 ∧ z = P.h0)) := by
  have wd : ∀ {n : ℕ} (w : Fin n → Fin p → Fin (m + 1)), List.Forall₂ (fun S (x : In p) => ∀ j, Has (S j) (x j : ℝ)) (word w) (List.ofFn fun i => low (w i)) := by
    intro n w
    exact List.forall₂_iff_get.2 ⟨by simp [word], fun i _ _ j => by simpa [word, low] using cell_low_has 1 m _⟩
  rcases c with ⟨a, b, w⟩ | ⟨j, w⟩
  · exact ⟨fun i => ⟨_, cell_low N.R m (a i)⟩, fun i => ⟨_, cell_low P.R m (b i)⟩, _, gap_has T N P m (fun i => cell_low_has _ _ _) (fun i => cell_low_has _ _ _) (wd w), .inl (by simp)⟩
  · exact ⟨_, _, _, gap_has T N P m (start_has N) (start_has P) (wd w), .inr ⟨rfl, rfl⟩⟩

theorem word_cover (m : ℕ) (v : List (In p)) : ∃ w : Fin v.length → Fin p → Fin (m + 1), List.Forall₂ (fun S (x : In p) => ∀ j, Has (S j) (x j : ℝ)) (word w) v := by
  have : ∀ (i : Fin v.length) (j : Fin p), ∃ c, Has (cell 1 m c) (v[i] j : ℝ) := fun i j => cell_cover 1 m (by simpa using (v[i] j).2)
  choose w hw using this
  exact ⟨w, List.forall₂_iff_get.2 ⟨by simp [word], fun i a b j => by simpa [word] using hw ⟨i, b⟩ j⟩⟩

/-- If all the cases are within `ε`, the program is right, for every length and after every change. -/
theorem all_cases {k m : ℕ} {ε : ℚ} (h : ∀ c : Case N P k m, -ε ≤ (look T N P c).1 ∧ (look T N P c).2 ≤ ε) : Good T N P k ε := by
  have fin : ∀ {a : Iv} {v : ℝ}, Has a v → -ε ≤ a.1 ∧ a.2 ≤ ε → |v| ≤ ε := by
    intro a v h b
    have b1 : ((-ε : ℚ) : ℝ) ≤ a.1 := by exact_mod_cast b.1
    have b2 : (a.2 : ℝ) ≤ ε := by exact_mod_cast b.2
    push_cast at b1
    exact abs_le.2 ⟨b1.trans h.1, h.2.trans b2⟩
  have full : ∀ h z v, k ≤ v.length → |gap T N P h z v| ≤ ε := by
    intro g z v hv
    have l : (v.take k).length = k := by simpa using hv
    have e : gap T N P g z v = gap T N P (run (N.step T) g (v.drop k)) (run (P.step T) z (v.drop k)) (v.take k) := by
      simp only [gap, ← run_append, List.take_append_drop]
    rw [e]
    generalize run (N.step T) g (v.drop k) = g'
    generalize run (P.step T) z (v.drop k) = z'
    obtain ⟨w, hw⟩ := word_cover m (v.take k)
    revert w; rw [l]; intro w hw
    have ca := fun i => cell_cover N.R m (g' i).2
    have cb := fun i => cell_cover P.R m (z' i).2
    choose a ha using ca
    choose b hb using cb
    exact fin (gap_has T N P m ha hb hw) (h (.inl (a, b, w)))
  refine ⟨fun v => ?_, full⟩
  rcases Nat.lt_or_ge v.length k with c | c
  · obtain ⟨w, hw⟩ := word_cover m v
    exact fin (gap_has T N P m (start_has N) (start_has P) hw) (h (.inr ⟨⟨_, c⟩, w⟩))
  · exact full _ _ _ c

/-- For every pair of machines and every tolerance there are cells small enough. -/
theorem fine_enough (k : ℕ) {τ : ℚ} (hτ : 0 < τ) : ∃ m, ∀ c : Case N P k m, (look T N P c).2 - (look T N P c).1 ≤ τ := by
  have h4 : (0 : ℝ) < τ / 4 := by have : (0 : ℝ) < τ := by exact_mod_cast hτ
                                  linarith
  obtain ⟨η, h1, M, f⟩ := N.ans_close T k h4
  obtain ⟨η', h2, M', g⟩ := P.ans_close T k h4
  obtain ⟨A, hA⟩ := cell_fine N.R h1
  obtain ⟨B, hB⟩ := cell_fine P.R h2
  obtain ⟨C, hC⟩ := cell_fine 1 (lt_min h1 h2)
  let m := max (max M M') (max (max A B) C)
  have both : ∀ {n : ℕ} (w : Fin n → Fin p → Fin (m + 1)) (H : Fin N.n → Iv) (Z : Fin P.n → Iv) (h : N.Mem) (z : P.Mem), n ≤ k → (∀ i, Close (H i) (h i) η) → (∀ i, Close (Z i) (z i) η') →
      (gapB T N P m H Z (word w)).2 - (gapB T N P m H Z (word w)).1 ≤ τ := by
    intro n w H Z h z hn hh hz
    have wd : List.Forall₂ (fun S (x : In p) => ∀ j, Close (S j) (x j : ℝ) (min η η')) (word w) (List.ofFn fun i => low (w i)) :=
      List.forall₂_iff_get.2 ⟨by simp [word], fun i _ _ j => by simpa [word, low] using cell_low_close (by simpa using hC m (by simp [m])) _⟩
    have a := f m (by simp [m]) H h _ _ hh (wd.imp fun _ _ c j => (c j).mono (min_le_left _ _)) (by simpa [word] using hn)
    have b := g m (by simp [m]) Z z _ _ hz (wd.imp fun _ _ c j => (c j).mono (min_le_right _ _)) (by simpa [word] using hn)
    simp only [Close, abs_le] at a b
    have : (((gapB T N P m H Z (word w)).2 - (gapB T N P m H Z (word w)).1 : ℚ) : ℝ) ≤ τ := by
      simp only [gapB]; push_cast
      linarith [a.1.1, a.2.2, b.1.1, b.2.2]
    exact_mod_cast this
  refine ⟨m, ?_⟩
  rintro (⟨a, b, w⟩ | ⟨j, w⟩)
  · exact both w _ _ (fun i => ⟨_, cell_low N.R m (a i)⟩) (fun i => ⟨_, cell_low P.R m (b i)⟩) le_rfl (fun i => cell_low_close (hA m (by simp [m])) _) fun i => cell_low_close (hB m (by simp [m])) _
  · refine both w _ _ N.h0 P.h0 j.2.le (fun i => ?_) fun i => ?_
    · simp [Close, Mach.startB, Mach.clip_cast, Mach.h0, h1.le]
    · simp [Close, Mach.startB, Mach.clip_cast, Mach.h0, h2.le]

/-- **The verdict.** Cells as small as needed, and then every case is looked at. It is a function that ends, for every network, program and promise. -/
def verdict (k : ℕ) (ε ε₂ : ℚ) (h : ε < ε₂) : Bool :=
  let m := Nat.find (fine_enough T N P k (sub_pos.2 h))
  decide (∀ c : Case N P k m, -ε₂ ≤ (look T N P c).1 ∧ (look T N P c).2 ≤ ε₂)

/-- Yes is a proof. -/
theorem verdict_yes {k : ℕ} {ε ε₂ : ℚ} (h : ε < ε₂) (y : verdict T N P k ε ε₂ h = true) : Good T N P k ε₂ :=
  all_cases T N P (of_decide_eq_true y)

/-- No is a proof too. -/
theorem verdict_no {k : ℕ} {ε ε₂ : ℚ} (h : ε < ε₂) (y : verdict T N P k ε ε₂ h = false) : ¬ Good T N P k ε := by
  intro good
  have small := Nat.find_spec (fine_enough T N P k (sub_pos.2 h))
  refine of_decide_eq_false y fun c => ?_
  obtain ⟨g, z, v, has, kind⟩ := case_point T N P c
  have ok : |gap T N P g z v| ≤ ε := by
    rcases kind with l | ⟨rfl, rfl⟩
    · exact good.2 g z v l
    · exact good.1 v
  have s := small c
  have ok := abs_le.1 ok
  have a : ((look T N P c).1 : ℝ) ≤ ε := has.1.trans ok.2
  have b : ((-ε : ℚ) : ℝ) ≤ (look T N P c).2 := by push_cast; exact ok.1.trans has.2
  have a : (look T N P c).1 ≤ ε := by exact_mod_cast a
  have b : -ε ≤ (look T N P c).2 := by exact_mod_cast b
  constructor <;> linarith

/-! ## The extractor -/

/-- A list of candidates: programs, each with its promise `k`. The order is the reader's: the easiest to read first. -/
abbrev Order (K : Type) (p : ℕ) := ℕ → Mach K p × ℕ

/-- Goes along the list and stops at the first yes. -/
def extract (e : Order K p) (ε ε₂ : ℚ) (h : ε < ε₂) (ends : ∃ i, verdict T N (e i).1 (e i).2 ε ε₂ h = true) : Mach K p × ℕ := e (Nat.find ends)

/-- **What the extractor returns is right, and nothing before it in the list was.** So with the programs in order of length, no program within `ε` is
shorter than the one returned. -/
theorem extract_right (e : Order K p) {ε ε₂ : ℚ} (h : ε < ε₂) (ends : ∃ i, verdict T N (e i).1 (e i).2 ε ε₂ h = true) :
    Good T N (extract T N e ε ε₂ h ends).1 (extract T N e ε ε₂ h ends).2 ε₂ ∧ ∀ j < Nat.find ends, ¬ Good T N (e j).1 (e j).2 ε :=
  ⟨verdict_yes T N _ h (Nat.find_spec ends), fun _ hj => verdict_no T N _ h (by simpa using Nat.find_min ends hj)⟩

/-- **When it ends: for every tolerance, if and only if the inputs of the past decide the answers of the network.** -/
theorem extract_ends (e : Order K p) (all : Function.Surjective e) :
    (∀ ε ε₂ : ℚ, 0 < ε → ∀ h : ε < ε₂, ∃ i, verdict T N (e i).1 (e i).2 ε ε₂ h = true) ↔ Decided (N.step T) (N.ans T) := by
  constructor
  · intro ends s a b ha hb x
    refine eq_of_abs_sub_le_all fun θ hθ => ?_
    obtain ⟨q, q0, q1⟩ := exists_rat_btwn (half_pos hθ)
    have q0' : 0 < q := by exact_mod_cast q0
    obtain ⟨i, hi⟩ := ends (q / 2) q (by linarith) (by linarith)
    have good := (verdict_yes T N _ _ hi).2
    generalize (e i).1 = P at good
    generalize (e i).2 = k at good
    have p1 := good (a k) P.h0 (x :: (List.range k).map s) (by simp)
    have p2 := good (b k) P.h0 (x :: (List.range k).map s) (by simp)
    have ea : run (N.step T) (a k) (x :: (List.range k).map s) = N.step T (a 0) x := by rw [back ha k]; rfl
    have eb : run (N.step T) (b k) (x :: (List.range k).map s) = N.step T (b 0) x := by rw [back hb k]; rfl
    simp only [gap, ea] at p1
    simp only [gap, eb] at p2
    rw [abs_le] at *
    constructor <;> linarith [p1.1, p1.2, p2.1, p2.2]
  · intro dec ε ε₂ h0 h
    have e0 : (0 : ℝ) < ε := by exact_mod_cast h0
    obtain ⟨k, win⟩ := dec.window (N.step_cont T) (N.ans_cont T) e0
    obtain ⟨i, hi⟩ := all (N, k + 1)
    refine ⟨i, ?_⟩
    by_contra no
    refine verdict_no T N _ h (by simpa using no) ?_
    rw [hi]
    refine ⟨fun v => by simp [gap, e0.le], fun g z v hv => ?_⟩
    match v, hv with
    | x :: v, hv =>
      have l : (v.take k).length = k := by simpa using hv
      have w := win (v.take k) (run (N.step T) g (v.drop k)) (run (N.step T) z (v.drop k)) x l
      rw [← run_append, ← run_append, List.take_append_drop] at w
      exact w.le

end Decompile.Extract

#print axioms Decompile.Extract.extract_right
#print axioms Decompile.Extract.extract_ends

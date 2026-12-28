import Theory.Extract
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp

/-!
# The shortest program of every network

`Extract.lean` goes along any list of candidates. Here the list is written: all the programs, by length. So nothing is given from outside: a network
goes in, and a program comes out.

* `shortest`: a computable function. `shortest_right`: its program is within `ε₂` of the network for every stream, and after any change of the memories,
  and **no shorter program is within `ε`**. `shortest_ends`: it ends for every tolerance if and only if the inputs of the past decide the answers.
* `Kind`: ReLU, `exp`, `1/x`, square root. With `+` and `*` they make `tanh` (`tanh_is`), sigmoid, the gates of an LSTM, soft maximum, attention over a
  window and layer normalization.
-/

open Set

namespace Decompile.Extract

/-! ## Functions that can be computed as near as one wants -/

def relu : Fn where
  lo _ q := max 0 q
  hi _ q := max 0 q
  graph := fun x y => max 0 x = y
  ok := by
    refine ⟨fun x => max 0 x, ?_, rfl⟩
    exact {
      mono := fun _ _ h => max_le_max le_rfl h
      cont := by fun_prop
      lo_le _ q := by push_cast; exact le_rfl
      le_hi _ q := by push_cast; exact le_rfl
      fine _ δ h := ⟨0, fun m _ q _ => by simpa using h.le⟩ }

/-- `-1 / x` from 1 on. -/
def inv : Fn where
  lo _ q := -(max 1 q)⁻¹
  hi _ q := -(max 1 q)⁻¹
  graph := fun x y => -(max 1 x)⁻¹ = y
  ok := by
    refine ⟨fun x => -(max 1 x)⁻¹, ?_, rfl⟩
    exact {
      mono := fun a b h => neg_le_neg (inv_anti₀ (lt_max_of_lt_left one_pos) (max_le_max le_rfl h))
      cont := (Continuous.inv₀ (by fun_prop) fun x => (lt_max_of_lt_left one_pos).ne').neg
      lo_le _ q := by push_cast; exact le_rfl
      le_hi _ q := by push_cast; exact le_rfl
      fine _ δ h := ⟨0, fun m _ q _ => by simpa using h.le⟩ }

def big (m : ℕ) (q : ℚ) : ℕ := m + ⌈|q|⌉₊ + 1

theorem big_gt (m : ℕ) (q : ℚ) : |(q : ℝ)| < big m q := by
  have : |q| ≤ ⌈|q|⌉₊ := Nat.le_ceil _
  have : |(q : ℝ)| ≤ ⌈|q|⌉₊ := by exact_mod_cast this
  have : (0 : ℝ) ≤ m := Nat.cast_nonneg _
  simp only [big]; push_cast; linarith

noncomputable def expLo (n : ℕ) (q : ℝ) : ℝ := (1 + q / n) ^ n
noncomputable def expHi (n : ℕ) (q : ℝ) : ℝ := ((1 - q / n) ^ n)⁻¹

theorem exp_bounds {n : ℕ} {q : ℝ} (h : |q| < n) : 0 < 1 - q / n ∧ expLo n q ≤ Real.exp q ∧ Real.exp q ≤ expHi n q := by
  have n0 : (0 : ℝ) < n := (abs_nonneg _).trans_lt h
  have h' := abs_lt.1 h
  have pos : 0 < 1 - q / n := by rw [sub_pos, div_lt_one n0]; exact h'.2
  refine ⟨pos, ?_, ?_⟩
  · have := Real.one_sub_div_pow_le_exp_neg (n := n) (t := -q) (by linarith [h'.1])
    simpa [expLo, neg_div, sub_neg_eq_add] using this
  · have := Real.one_sub_div_pow_le_exp_neg (n := n) (t := q) h'.2.le
    rw [expHi, ← inv_inv (Real.exp q), ← Real.exp_neg]
    exact inv_anti₀ (pow_pos pos n) this

theorem exp_fine {n : ℕ} {q A : ℝ} (h : |q| < n) (hA : |q| ≤ A) (hn : 2 * A ^ 2 ≤ n) : expHi n q - expLo n q ≤ 2 * Real.exp A * A ^ 2 / n := by
  have n0 : (0 : ℝ) < n := (abs_nonneg _).trans_lt h
  obtain ⟨pos, l, r⟩ := exp_bounds h
  have q2 : q ^ 2 ≤ A ^ 2 := by rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) hA 2
  have hi0 : 0 < expHi n q := inv_pos.2 (pow_pos pos n)
  have e : expLo n q = expHi n q * (1 + -(q ^ 2 / n ^ 2)) ^ n := by
    have : 1 + -(q ^ 2 / (n : ℝ) ^ 2) = (1 - q / n) * (1 + q / n) := by field_simp; ring
    rw [this, mul_pow, expHi, expLo, inv_mul_cancel_left₀ (pow_pos pos n).ne']
  have small : q ^ 2 / (n : ℝ) ^ 2 ≤ 1 := by
    rw [div_le_one (by positivity), ← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) h.le 2
  have ber := one_add_mul_le_pow (a := -(q ^ 2 / (n : ℝ) ^ 2)) (by linarith) n
  have s : (n : ℝ) * -(q ^ 2 / n ^ 2) = -(q ^ 2 / n) := by field_simp
  rw [s] at ber
  have c : q ^ 2 / n ≤ A ^ 2 / n := by gcongr
  have half : A ^ 2 / n ≤ 1 / 2 := by rw [div_le_iff₀ n0]; linarith
  have eA : Real.exp q ≤ Real.exp A := Real.exp_le_exp.2 ((le_abs_self _).trans hA)
  have up : expHi n q ≤ 2 * Real.exp A := by
    have := mul_le_mul_of_nonneg_left ber hi0.le
    rw [← e] at this
    nlinarith
  calc expHi n q - expLo n q ≤ expHi n q * (q ^ 2 / n) := by
        have := mul_le_mul_of_nonneg_left ber hi0.le
        rw [← e] at this; linarith
    _ ≤ 2 * Real.exp A * (A ^ 2 / n) := mul_le_mul up c (by positivity) (by positivity)
    _ = _ := by ring

def expo : Fn where
  lo m q := (1 + q / big m q) ^ big m q
  hi m q := ((1 - q / big m q) ^ big m q)⁻¹
  graph := fun x y => Real.exp x = y
  ok := by
    refine ⟨fun x => Real.exp x, ?_, rfl⟩
    exact {
      mono := Real.exp_monotone
      cont := Real.continuous_exp
      lo_le m q := by push_cast; exact (exp_bounds (big_gt m q)).2.1
      le_hi m q := by push_cast; exact (exp_bounds (big_gt m q)).2.2
      fine A δ h := by
        obtain ⟨M, hM⟩ := exists_nat_ge (max (2 * A ^ 2) (2 * Real.exp A * A ^ 2 / δ))
        refine ⟨M, fun m hm q hq => ?_⟩
        have b : (M : ℝ) ≤ big m q := by
          have : M ≤ big m q := by unfold big; omega
          exact_mod_cast this
        have n0 : (0 : ℝ) < big m q := (abs_nonneg _).trans_lt (big_gt m q)
        have := exp_fine (big_gt m q) hq ((le_max_left _ _).trans (hM.trans b))
        push_cast
        refine this.trans ?_
        have t := (le_max_right _ _).trans (hM.trans b)
        rw [div_le_iff₀ h] at t
        rw [div_le_iff₀ n0]; linarith }

theorem sqrt_next (t : ℕ) : t + 1 ≤ (Nat.sqrt t + 1) ^ 2 := by rw [pow_two]; exact Nat.lt_succ_sqrt t

def root : Fn where
  lo m q := (Nat.sqrt ⌊q * (m + 1) ^ 2⌋₊ : ℚ) / (m + 1)
  hi m q := ((Nat.sqrt ⌊q * (m + 1) ^ 2⌋₊ : ℚ) + 1) / (m + 1)
  graph := fun x y => Real.sqrt x = y
  ok := by
    refine ⟨fun x => Real.sqrt x, ?_, rfl⟩
    exact {
      mono := fun _ _ h => Real.sqrt_le_sqrt h
      cont := Real.continuous_sqrt
      lo_le m q := by
        have m0 : (0 : ℝ) < m + 1 := by positivity
        push_cast
        rcases le_total 0 q with h | h
        · refine Real.le_sqrt_of_sq_le ?_
          rw [div_pow, div_le_iff₀ (by positivity)]
          have a : ((Nat.sqrt ⌊q * (m + 1) ^ 2⌋₊ ^ 2 : ℕ) : ℚ) ≤ q * (m + 1) ^ 2 := (Nat.cast_le.2 (Nat.sqrt_le' _)).trans (Nat.floor_le (by positivity))
          exact_mod_cast a
        · have : ⌊q * ((m : ℚ) + 1) ^ 2⌋₊ = 0 := Nat.floor_of_nonpos (mul_nonpos_of_nonpos_of_nonneg h (by positivity))
          rw [this]; simp
      le_hi m q := by
        have m0 : (0 : ℝ) < m + 1 := by positivity
        push_cast
        refine Real.sqrt_le_iff.2 ⟨by positivity, ?_⟩
        rw [div_pow, le_div_iff₀ (by positivity)]
        have a : q * (m + 1) ^ 2 < ⌊q * ((m : ℚ) + 1) ^ 2⌋₊ + 1 := Nat.lt_floor_add_one _
        have b : ⌊q * ((m : ℚ) + 1) ^ 2⌋₊ + 1 ≤ (Nat.sqrt ⌊q * ((m : ℚ) + 1) ^ 2⌋₊ + 1) ^ 2 := sqrt_next _
        have b : ((⌊q * ((m : ℚ) + 1) ^ 2⌋₊ : ℚ) + 1) ≤ ((Nat.sqrt ⌊q * ((m : ℚ) + 1) ^ 2⌋₊ : ℚ) + 1) ^ 2 := by exact_mod_cast b
        exact_mod_cast a.le.trans b
      fine A δ h := by
        obtain ⟨M, hM⟩ := exists_nat_ge (1 / δ)
        refine ⟨M, fun m hm q _ => ?_⟩
        have : (M : ℝ) ≤ m := by exact_mod_cast hm
        push_cast
        rw [← sub_div, add_sub_cancel_left, div_le_iff₀ (by positivity)]
        rw [div_le_iff₀ h] at hM
        nlinarith }

inductive Kind | relu | inv | exp | root
  deriving DecidableEq, Repr

def Kind.fn : Kind → Fn
  | .relu => Extract.relu | .inv => Extract.inv | .exp => Extract.expo | .root => Extract.root
def Kind.all : List Kind := [.relu, .inv, .exp, .root]

/-- `tanh` with them. -/
def Expr.tanh {V : Type} (a : Expr Kind V) : Expr Kind V := .add (.const 1) (.mul (.const 2) (.fn .inv (.add (.const 1) (.fn .exp (.mul (.const 2) a)))))

theorem tanh_is {V : Type} (a : Expr Kind V) (s : V → ℝ) : a.tanh.eval Kind.fn s = Real.tanh (a.eval Kind.fn s) := by
  have e1 : Extract.inv.f = fun x => -(max 1 x)⁻¹ := Fn.f_eq _ rfl
  have e2 : expo.f = Real.exp := Fn.f_eq _ rfl
  simp only [Expr.tanh, Expr.eval, Kind.fn, e1, e2]
  generalize a.eval Kind.fn s = x
  have p := Real.exp_pos x
  have p2 := Real.exp_pos (2 * x)
  push_cast
  rw [max_eq_right (by linarith), Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq, Real.exp_neg, show 2 * x = x + x by ring, Real.exp_add]
  field_simp
  ring

/-! ## All the programs, by length -/

variable {K V : Type}

def ratSize (q : ℚ) : ℕ := q.num.natAbs + q.den
def Expr.size : Expr K V → ℕ
  | .var _ => 1
  | .const q => 1 + ratSize q
  | .add a b => 1 + a.size + b.size
  | .mul a b => 1 + a.size + b.size
  | .fn _ a => 1 + a.size

def rats (s : ℕ) : List ℚ := (List.range (s + 1)).flatMap fun (a : ℕ) => (List.range (s + 1)).flatMap fun (b : ℕ) => [mkRat (a : ℤ) b, mkRat (-(a : ℤ)) b]

theorem mem_rats {s : ℕ} {q : ℚ} (h : ratSize q ≤ s) : q ∈ rats s := by
  have h : q.num.natAbs + q.den ≤ s := h
  simp only [rats, List.mem_flatMap, List.mem_range]
  refine ⟨q.num.natAbs, Nat.lt_succ_of_le ((Nat.le_add_right _ _).trans h), q.den, Nat.lt_succ_of_le ((Nat.le_add_left _ _).trans h), ?_⟩
  rcases Int.natAbs_eq q.num with e | e
  · exact List.mem_cons.2 (.inl (by rw [← e]; exact (Rat.mkRat_self q).symm))
  · exact List.mem_cons_of_mem _ (List.mem_cons.2 (.inl (by rw [← e]; exact (Rat.mkRat_self q).symm)))

def exprs (ks : List K) (vs : List V) : ℕ → List (Expr K V)
  | 0 => []
  | s + 1 => vs.map .var ++ (rats s).map .const ++ (exprs ks vs s).flatMap (fun a => (exprs ks vs s).flatMap fun b => [.add a b, .mul a b]) ++
      ks.flatMap fun k => (exprs ks vs s).map (.fn k)

theorem mem_exprs {ks : List K} {vs : List V} (hk : ∀ k, k ∈ ks) (hv : ∀ v, v ∈ vs) {s : ℕ} (e : Expr K V) (h : e.size ≤ s) : e ∈ exprs ks vs s := by
  induction s generalizing e with
  | zero => cases e <;> simp [Expr.size] at h
  | succ s ih =>
    simp only [exprs, List.mem_append, List.mem_map, List.mem_flatMap]
    cases e with
    | var v => exact .inl (.inl (.inl ⟨v, hv v, rfl⟩))
    | const q => exact .inl (.inl (.inr ⟨q, mem_rats (by simp only [Expr.size] at h; omega), rfl⟩))
    | add a b => simp only [Expr.size] at h; exact .inl (.inr ⟨a, ih a (by omega), b, ih b (by omega), by simp⟩)
    | mul a b => simp only [Expr.size] at h; exact .inl (.inr ⟨a, ih a (by omega), b, ih b (by omega), by simp⟩)
    | fn k a => simp only [Expr.size] at h; exact .inr ⟨k, hk k, a, ih a (by omega), rfl⟩

def funs {α : Type} (l : List α) : (n : ℕ) → List (Fin n → α)
  | 0 => [Fin.elim0]
  | n + 1 => l.flatMap fun a => (funs l n).map (Fin.cons a)

theorem mem_funs {α : Type} {l : List α} {n : ℕ} (f : Fin n → α) (h : ∀ i, f i ∈ l) : f ∈ funs l n := by
  induction n with
  | zero => simp only [funs, List.mem_singleton]; exact funext fun i => i.elim0
  | succ n ih =>
    simp only [funs, List.mem_flatMap, List.mem_map]
    exact ⟨f 0, h 0, Fin.tail f, ih _ fun i => h _, Fin.cons_self_tail f⟩

variable {p : ℕ}

/-- The length of a program with its promise: numbers of memory, range, formulas, start and `k`. -/
def length (q : Mach K p × ℕ) : ℕ := q.1.n + q.1.R + (∑ i, (q.1.next i).size) + q.1.out.size + (∑ i, ratSize (q.1.start i)) + q.2

/-- All the programs of length `s` or less. -/
def upto (ks : List K) (s : ℕ) : List (Mach K p × ℕ) :=
  ((List.range (s + 1)).flatMap fun n => (List.range (s + 1)).flatMap fun R =>
    (funs (exprs ks ((List.finRange n).map .inl ++ (List.finRange p).map .inr) s) n).flatMap fun next =>
      (exprs ks (List.finRange n) s).flatMap fun out => (funs (rats s) n).flatMap fun start =>
        (List.range (s + 1)).map fun k => (⟨n, R, next, out, start⟩, k)).filter fun q => length q ≤ s

theorem mem_upto {ks : List K} (hk : ∀ k, k ∈ ks) {s : ℕ} {q : Mach K p × ℕ} : q ∈ upto ks s ↔ length q ≤ s := by
  simp only [upto, List.mem_filter, decide_eq_true_eq, and_iff_right_iff_imp]
  obtain ⟨⟨n, R, next, out, start⟩, k⟩ := q
  intro h
  simp only [length] at h
  have a : ∀ i, (next i).size ≤ ∑ i, (next i).size := fun i => Finset.single_le_sum (f := fun i => (next i).size) (fun _ _ => Nat.zero_le _) (Finset.mem_univ i)
  have b : ∀ i, ratSize (start i) ≤ ∑ i, ratSize (start i) := fun i => Finset.single_le_sum (f := fun i => ratSize (start i)) (fun _ _ => Nat.zero_le _) (Finset.mem_univ i)
  simp only [List.mem_flatMap, List.mem_map, List.mem_range]
  refine ⟨n, by omega, R, by omega, next, mem_funs _ fun i => mem_exprs hk ?_ _ (by have := a i; omega), out, mem_exprs hk (List.mem_finRange) _ (by omega),
    start, mem_funs _ fun i => mem_rats (by have := b i; omega), k, by omega, rfl⟩
  rintro (i | j) <;> simp

variable (T : K → Fn) (N : Mach K p) (ks : List K)

/-- Is there a yes among the programs of length `s` or less? -/
def Found (ε ε₂ : ℚ) (h : ε < ε₂) (s : ℕ) : Prop := ((upto ks s).find? fun q => verdict T N q.1 q.2 ε ε₂ h).isSome = true
instance (ε ε₂ : ℚ) (h : ε < ε₂) : DecidablePred (Found T N ks ε ε₂ h) := fun _ => inferInstanceAs (Decidable (_ = true))

/-- **The extractor.** A network goes in, a program comes out. -/
def shortest (ε ε₂ : ℚ) (h : ε < ε₂) (ends : ∃ s, Found T N ks ε ε₂ h s) : Mach K p × ℕ := Option.get _ (Nat.find_spec ends)

/-- **Right for every stream of every length and after every change of the memories, and no shorter program is within `ε`.** -/
theorem shortest_right (hk : ∀ k, k ∈ ks) {ε ε₂ : ℚ} (h : ε < ε₂) (ends : ∃ s, Found T N ks ε ε₂ h s) :
    Good T N (shortest T N ks ε ε₂ h ends).1 (shortest T N ks ε ε₂ h ends).2 ε₂ ∧
      ∀ q : Mach K p × ℕ, length q < length (shortest T N ks ε ε₂ h ends) → ¬ Good T N q.1 q.2 ε := by
  have e : (upto ks (Nat.find ends)).find? (fun q => verdict T N q.1 q.2 ε ε₂ h) = some (shortest T N ks ε ε₂ h ends) := (Option.some_get _).symm
  refine ⟨verdict_yes T N _ h (by simpa using List.find?_some e), fun q hq => ?_⟩
  have l := (mem_upto hk).1 (List.mem_of_find?_eq_some e)
  have no := Nat.find_min ends (hq.trans_le l)
  simp only [Found, List.find?_isSome, not_exists, not_and] at no
  exact verdict_no T N _ h (by simpa using no q ((mem_upto hk).2 le_rfl))

/-- **It ends for every tolerance if and only if the inputs of the past decide the answers.** -/
theorem shortest_ends (hk : ∀ k, k ∈ ks) : (∀ ε ε₂ : ℚ, 0 < ε → ∀ h : ε < ε₂, ∃ s, Found T N ks ε ε₂ h s) ↔ Decided (N.step T) (N.ans T) := by
  have c : Nonempty (Mach K p × ℕ) := ⟨N, 0⟩
  have : Countable (Mach K p × ℕ) := by
    have : (Set.univ : Set (Mach K p × ℕ)) = ⋃ s, {q | q ∈ upto ks s} := by ext q; simpa using ⟨_, (mem_upto hk).2 le_rfl⟩
    exact Set.countable_univ_iff.1 (this ▸ Set.countable_iUnion fun s => (List.finite_toSet (upto ks s)).countable)
  obtain ⟨e, all⟩ := exists_surjective_nat (Mach K p × ℕ)
  rw [← extract_ends T N e all]
  refine forall_congr' fun ε => forall_congr' fun ε₂ => forall_congr' fun _ => forall_congr' fun h => ?_
  simp only [Found, List.find?_isSome]
  constructor
  · rintro ⟨s, q, _, y⟩; obtain ⟨i, rfl⟩ := all q; exact ⟨i, y⟩
  · rintro ⟨i, y⟩; exact ⟨_, _, (mem_upto hk).2 le_rfl, y⟩

/-- **The answer to the question of the project, for every network** made with `+`, `*`, ReLU, `exp`, `1/x` and square roots, of any size.
If what it answers is decided by the inputs of the past, the extractor ends for every tolerance and gives a program that is right for every stream
and after every change of the memories, with a proof, and no shorter one would do. If it is not, there is a tolerance that no program reaches. -/
theorem every_network (N : Mach Kind p) :
    (Decided (N.step Kind.fn) (N.ans Kind.fn) → ∀ ε ε₂ : ℚ, 0 < ε → ∀ h : ε < ε₂, ∃ ends : ∃ s, Found Kind.fn N Kind.all ε ε₂ h s,
      Good Kind.fn N (shortest Kind.fn N Kind.all ε ε₂ h ends).1 (shortest Kind.fn N Kind.all ε ε₂ h ends).2 ε₂ ∧
        ∀ q : Mach Kind p × ℕ, length q < length (shortest Kind.fn N Kind.all ε ε₂ h ends) → ¬ Good Kind.fn N q.1 q.2 ε) ∧
    (¬ Decided (N.step Kind.fn) (N.ans Kind.fn) → ∃ ε : ℚ, 0 < ε ∧ ∀ (P : Mach Kind p) (k : ℕ), ¬ Good Kind.fn N P k ε) := by
  have hk : ∀ k, k ∈ Kind.all := by rintro (_ | _ | _ | _) <;> decide
  refine ⟨fun dec ε ε₂ h0 h => ?_, fun no => ?_⟩
  · have ends := (shortest_ends Kind.fn N Kind.all hk).2 dec ε ε₂ h0 h
    exact ⟨ends, shortest_right Kind.fn N Kind.all hk h ends⟩
  · by_contra! all
    refine no ((shortest_ends Kind.fn N Kind.all hk).1 fun ε ε₂ h0 h => ?_)
    obtain ⟨P, k, good⟩ := all ε h0
    refine ⟨length (P, k), ?_⟩
    simp only [Found, List.find?_isSome]
    refine ⟨(P, k), (mem_upto hk).2 le_rfl, ?_⟩
    by_contra bad
    exact verdict_no Kind.fn N P h (by simpa using bad) good

/-! ## It runs

Small cases, run by the compiler each time that this file is built. The search over all the programs (`shortest`) is only of use in theory: the list
is too large already for programs of a few symbols. -/

namespace Small

def v0 : Expr Kind (Fin 1 ⊕ Fin 1) := .var (.inl 0)
def x0 : Expr Kind (Fin 1 ⊕ Fin 1) := .var (.inr 0)
/-- A network with a bend: `h' = max (h / 4 + x / 2) 0`, answer `h`. -/
def net : Mach Kind 1 := ⟨1, 1, fun _ => (.fn .relu <| .add (.mul (.const (1/4)) v0) (.mul (.const (1/2)) x0)), .var 0, fun _ => 0⟩
/-- A line: `z' = 1 / 8 + x / 4`. -/
def line : Mach Kind 1 := ⟨1, 1, fun _ => .add (.const (1/8)) (.mul (.const (1/4)) x0), .var 0, fun _ => 0⟩
/-- The same with another sign. -/
def bad : Mach Kind 1 := ⟨1, 1, fun _ => .add (.mul (.const (1/4)) v0) (.mul (.const (-9/20)) x0), .var 0, fun _ => 0⟩
def flat : Mach Kind 1 := ⟨0, 0, Fin.elim0, .const 0, Fin.elim0⟩
#guard verdict Kind.fn net line 1 (1/3) (1/2) (by norm_num)
#guard !verdict Kind.fn net bad 1 (1/3) (1/2) (by norm_num)
#guard verdict Kind.fn net flat 1 (1/2) (4/5) (by norm_num)
#guard !verdict Kind.fn net flat 1 (1/5) (2/5) (by norm_num)

end Small

end Decompile.Extract

#print axioms Decompile.Extract.tanh_is
#print axioms Decompile.Extract.every_network

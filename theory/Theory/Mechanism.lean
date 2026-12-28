import Mathlib.Basic.Real.Basic
import Mathlib.Data.Matrix.Mul
import Mathlib.Algebra.Module.Submodule.Basic
import Mathlib.Algebra.Module.LinearMap.Defs
import Mathlib.Algebra.Module.Prod
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Abel

/-!
# What behaviour, and what changing the memory, can say about the mechanism

A machine has a memory `H`, a `step` and an answer `out`. `ans h w` is its answer after reading the list `w` from the memory `h`.
The text is in `theory/MECHANISM.md`.
-/

namespace Mechanism

variable {X Y : Type*}

section Behaviour

variable {A B : Type*}

/-- The memory after some inputs. -/
def run (step : A → X → A) (h : A) (w : List X) : A := w.foldl step h

/-- The answer after some inputs, from the memory `h`. -/
def ans (step : A → X → A) (out : A → Y) (h : A) (w : List X) : Y := out (run step h w)

theorem run_append (step : A → X → A) (h : A) (p w : List X) :
    run step h (p ++ w) = run step (run step h p) w := List.foldl_append

variable {sA : A → X → A} {oA : A → Y} {a₀ : A} {sB : B → X → B} {oB : B → Y} {b₀ : B}

/-- Two machines with the same behaviour. To put in one of them the WHOLE memory that it has after another past `q`
gives what the other one gives: no experiment of this kind can tell them apart. -/
theorem whole_swap_says_nothing (same : ∀ w, ans sA oA a₀ w = ans sB oB b₀ w) (q w : List X) :
    ans sA oA (run sA a₀ q) w = ans sB oB (run sB b₀ q) w := by
  simpa [ans, run_append] using same (q ++ w)

/-- And they join and separate the same pasts: what is reached and used is the same in both, up to names. -/
theorem same_pasts_joined (same : ∀ w, ans sA oA a₀ w = ans sB oB b₀ w) (p q : List X) :
    (∀ w, ans sA oA (run sA a₀ p) w = ans sA oA (run sA a₀ q) w) ↔
      (∀ w, ans sB oB (run sB b₀ p) w = ans sB oB (run sB b₀ q) w) := by
  simp only [whole_swap_says_nothing same]

/-- With a tolerance: if the behaviours are within `ε`, so are the answers after a whole exchange. -/
theorem whole_swap_near {oA : A → ℝ} {oB : B → ℝ} {ε : ℝ} (near : ∀ w, |ans sA oA a₀ w - ans sB oB b₀ w| ≤ ε)
    (q w : List X) : |ans sA oA (run sA a₀ q) w - ans sB oB (run sB b₀ q) w| ≤ ε := by
  simpa [ans, run_append] using near (q ++ w)

/-- And how far apart two pasts are, seen by any future, differs by `2 ε` at most from one machine to the other.
So this part of the mechanism is stable, and what is told apart by less than `2 ε` may be there or not. -/
theorem distance_of_pasts_near {oA : A → ℝ} {oB : B → ℝ} {ε : ℝ} (near : ∀ w, |ans sA oA a₀ w - ans sB oB b₀ w| ≤ ε)
    (p q w : List X) :
    |(ans sA oA (run sA a₀ p) w - ans sA oA (run sA a₀ q) w) - (ans sB oB (run sB b₀ p) w - ans sB oB (run sB b₀ q) w)|
      ≤ 2 * ε := by
  have hp := abs_le.1 (whole_swap_near near p w)
  have hq := abs_le.1 (whole_swap_near near q w)
  exact abs_le.2 ⟨by linarith [hp.1, hq.2], by linarith [hp.2, hq.1]⟩

/-- What a machine would answer from a memory that it never has is free: for any answer `y` there is a machine with the same
behaviour that gives it. -/
theorem never_reached_is_free (h : A) (never : ∀ w, run sA a₀ w ≠ h) (y : Y) :
    ∃ o : A → Y, (∀ w, ans sA o a₀ w = ans sA oA a₀ w) ∧ ans sA o h [] = y := by
  classical
  exact ⟨Function.update oA h y, fun w => by simp [ans, never w], by simp [ans, run]⟩

end Behaviour

section Swap

variable {H : Type*} [AddCommGroup H] [Module ℝ H] (step : H → X → H) (out : H → Y)

/-- `v` is never used: to add it to any memory changes no answer, now or later. -/
def Unused (v : H) : Prop := ∀ h w, ans step out (h + v) w = ans step out h w

/-- The unused changes are a group. -/
def unused : AddSubgroup H where
  carrier := {v | Unused step out v}
  zero_mem' := fun h w => by simp
  add_mem' := fun {a b} ha hb h w => by rw [← add_assoc, hb, ha]
  neg_mem' := fun {a} ha h w => by have := ha (h + -a) w; simpa using this.symm

/-- The exchange test, with `P = U V` (read with `V`, write with `U`). From the memory `p`, only what `P` sees is changed to that
of `q`, and it answers as `q`. And if all but that is changed, it answers as `p`. -/
def Passes (P : H →ₗ[ℝ] H) (p q : H) : Prop :=
  (∀ w, ans step out (p + P (q - p)) w = ans step out q w) ∧ (∀ w, ans step out (q - P (q - p)) w = ans step out p w)

variable {step out}

/-- For any machine: the test passes when what `P` leaves out of the difference is unused. Nothing is asked of what `P` reads
nor of where it writes. -/
theorem passes_of_rest_unused {P : H →ₗ[ℝ] H} {p q : H} (h : q - p - P (q - p) ∈ unused step out) :
    Passes step out P p q := by
  constructor <;> intro w
  · have := h (p + P (q - p)) w
    rw [← this]; congr 1; abel
  · have := h p w
    rw [← this]; congr 1; abel

/-- When every answer is a straight function of the memory, the first half of the test says exactly that the rest is unused,
and so the second half (change all the rest) passes by itself: it adds nothing. -/
theorem straight_first_half_iff {step : H → X → H} {out : H → ℝ} {P : H →ₗ[ℝ] H} {p q : H}
    (straight : ∀ w, ∃ (L : H →ₗ[ℝ] ℝ) (c : ℝ), ∀ h, ans step out h w = L h + c) :
    (∀ w, ans step out (p + P (q - p)) w = ans step out q w) ↔ q - p - P (q - p) ∈ unused step out := by
  refine ⟨fun h g w => ?_, fun h => (passes_of_rest_unused h).1⟩
  obtain ⟨L, c, e⟩ := straight w
  have := h w
  simp only [e, map_add, map_sub] at this ⊢
  linarith

/-- If two exchanges are right on the differences that the machine reaches (`D`) and read nothing unused, then in everything
made of reached and unused parts they do the same, but for something unused. -/
theorem one_read {P Q : H →ₗ[ℝ] H} {D : Set H} (hP : ∀ d ∈ D, d - P d ∈ unused step out)
    (hQ : ∀ d ∈ D, d - Q d ∈ unused step out) (kP : ∀ n ∈ unused step out, P n = 0) (kQ : ∀ n ∈ unused step out, Q n = 0)
    {d n : H} (hd : d ∈ D) (hn : n ∈ unused step out) : P (d + n) - Q (d + n) ∈ unused step out := by
  have := (unused step out).sub_mem (hQ d hd) (hP d hd)
  simpa [kP n hn, kQ n hn] using this

/-- If they also write only where the machine goes, and nothing unused is reached, they are one and the same exchange. -/
theorem one_exchange {P Q : H →ₗ[ℝ] H} {D : Submodule ℝ H} (hP : ∀ d ∈ D, d - P d ∈ unused step out)
    (hQ : ∀ d ∈ D, d - Q d ∈ unused step out) (kP : ∀ n ∈ unused step out, P n = 0) (kQ : ∀ n ∈ unused step out, Q n = 0)
    (wP : ∀ h, P h ∈ D) (wQ : ∀ h, Q h ∈ D) (none : ∀ v ∈ D, v ∈ unused step out → v = 0)
    {d n : H} (hd : d ∈ D) (hn : n ∈ unused step out) : P (d + n) = Q (d + n) :=
  sub_eq_zero.1 (none _ (D.sub_mem (wP _) (wQ _)) (one_read (D := D) hP hQ kP kQ hd hn))

end Swap

/-! ## A machine where the test passes and reads a number that nobody uses

Memory `(a, b, c)`. The answer and the next step use only `a + c`. `b` is a copy that nobody reads. `c` is 0 always. -/

namespace Decoy

/-- The number `z = a + c` follows `z' = k z + x`; it is written in `a` and copied in `b`. -/
def step (k : ℝ) (h : ℝ × ℝ × ℝ) (x : ℝ) : ℝ × ℝ × ℝ := (k * (h.1 + h.2.2) + x, k * (h.1 + h.2.2) + x, 0)

def out (h : ℝ × ℝ × ℝ) : ℝ := h.1 + h.2.2

/-- Read ONLY the copy `b`; write in the copy and in `c`. -/
def P : (ℝ × ℝ × ℝ) →ₗ[ℝ] (ℝ × ℝ × ℝ) where
  toFun h := (0, h.2.1, h.2.1)
  map_add' _ _ := by simp
  map_smul' _ _ := by simp

/-- The same answers from two memories with the same `a + c`. -/
theorem ans_eq (k : ℝ) {h g : ℝ × ℝ × ℝ} (e : h.1 + h.2.2 = g.1 + g.2.2) (w : List ℝ) :
    ans (step k) out h w = ans (step k) out g w := by
  cases w with
  | nil => simpa [ans, run, out] using e
  | cons x w => simp [ans, run, step, e]

/-- Every memory that the machine has, has the copy equal to `a` and nothing in `c`. -/
theorem reached (k : ℝ) (w : List ℝ) : ∃ z, run (step k) (0, 0, 0) w = (z, z, 0) := by
  induction w using List.reverseRecOn with
  | nil => exact ⟨0, rfl⟩
  | append_singleton w x _ => exact ⟨_, by rw [run_append]; rfl⟩

/-- What the exchange reads is used by nobody, in any memory. -/
theorem copy_unused (k b : ℝ) : (0, b, 0) ∈ unused (step k) out :=
  fun h w => ans_eq k (by simp) w

/-- And both halves of the test pass, exactly, for every pair of pasts and every future. -/
theorem passes (k : ℝ) (p q : List ℝ) :
    Passes (step k) out P (run (step k) (0, 0, 0) p) (run (step k) (0, 0, 0) q) := by
  obtain ⟨a, ha⟩ := reached k p
  obtain ⟨b, hb⟩ := reached k q
  rw [ha, hb]
  exact ⟨fun w => ans_eq k (by simp [P]) w, fun w => ans_eq k (by simp [P]) w⟩

/-- `P` breaks the condition of `one_read`: it reads something unused. -/
theorem reads_unused : P (0, 1, 0) ≠ 0 := by simp [P]

end Decoy

/-! ## Directions that need no program and meet both conditions

`S` is how the memories move (covariance) and `G` how much later answers feel each direction (mean of the squares of the slopes). -/

section Balanced

open Matrix

variable {n : Type*} [Fintype n] (S G : Matrix n n ℝ) {l : ℝ}

/-- A left eigenvector of `S G` reads nothing that `G` does not feel. -/
theorem balanced_read {v u : n → ℝ} (hl : l ≠ 0) (hv : v ᵥ* (S * G) = l • v) (hu : G *ᵥ u = 0) : v ⬝ᵥ u = 0 := by
  have h : l * (v ⬝ᵥ u) = 0 := by
    rw [← smul_eq_mul, ← smul_dotProduct, ← hv, ← dotProduct_mulVec, ← mulVec_mulVec, hu, mulVec_zero, dotProduct_zero]
  exact (mul_eq_zero.1 h).resolve_left hl

/-- A right eigenvector of `S G` writes only where the memories move. -/
theorem balanced_write {u : n → ℝ} (hl : l ≠ 0) (hu : (S * G) *ᵥ u = l • u) : ∃ m, S *ᵥ m = u :=
  ⟨l⁻¹ • (G *ᵥ u), by rw [mulVec_smul, mulVec_mulVec, hu, smul_smul, inv_mul_cancel₀ hl, one_smul]⟩

end Balanced

end Mechanism

#print axioms Mechanism.whole_swap_says_nothing
#print axioms Mechanism.same_pasts_joined
#print axioms Mechanism.distance_of_pasts_near
#print axioms Mechanism.never_reached_is_free
#print axioms Mechanism.passes_of_rest_unused
#print axioms Mechanism.straight_first_half_iff
#print axioms Mechanism.one_read
#print axioms Mechanism.one_exchange
#print axioms Mechanism.Decoy.passes
#print axioms Mechanism.Decoy.copy_unused
#print axioms Mechanism.balanced_read
#print axioms Mechanism.balanced_write

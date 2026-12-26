import Mathlib.Tactic.Linarith
import Theory.Certificates

/-!
# The proof of a wide network by the last inputs

theory/WIDE_NIGHT.md. `begin_then_rounds` is the induction: the first `j` inputs take the start into the relation, and from there it is kept every `k` steps.
The other lemmas are the two places where the bounds of one combination of cells are not plain sums: a ReLU and a product of two inputs.
-/

namespace Certificates

variable {S X : Type*} {step : S → X → S} {err : S → ℝ} {ε : ℝ} {s₀ : S}

/-- If the first `j` inputs are safe and end in a relation that comes back every `k` steps, every length is safe. -/
theorem begin_then_rounds {R : Set S} {j k : ℕ} (hk : 0 < k)
    (first : ∀ xs : List X, xs.length ≤ j → err (run step s₀ xs) ≤ ε)
    (enter : ∀ xs : List X, xs.length = j → run step s₀ xs ∈ R)
    (kept : ∀ s ∈ R, ∀ xs : List X, xs.length = k → run step s xs ∈ R)
    (near : ∀ s ∈ R, ∀ xs : List X, xs.length ≤ k → err (run step s xs) ≤ ε) :
    Safe step err ε s₀ := by
  intro xs
  by_cases h : xs.length ≤ j
  · exact first xs h
  · push Not at h
    have cut : run step s₀ xs = run step (run step s₀ (xs.take j)) (xs.drop j) := by
      simp only [run, ← List.foldl_append, List.take_append_drop]
    rw [cut]
    exact rounds_safe hk kept near (enter _ (by rw [List.length_take]; omega)) _

/-- The checker looks at the outputs only after a step. The states of the relation where the error is small are enough. -/
theorem near_after_steps {R : Set S} {j k : ℕ} (hk : 0 < k) (hj : 0 < j) (zero : err s₀ ≤ ε)
    (first : ∀ xs : List X, xs ≠ [] → xs.length ≤ j → err (run step s₀ xs) ≤ ε)
    (enter : ∀ xs : List X, xs.length = j → run step s₀ xs ∈ R)
    (kept : ∀ s ∈ R, ∀ xs : List X, xs.length = k → run step s xs ∈ R)
    (near : ∀ s ∈ R, ∀ xs : List X, xs ≠ [] → xs.length ≤ k → err (run step s xs) ≤ ε) :
    Safe step err ε s₀ := by
  have nonempty : ∀ {n : ℕ} {xs : List X}, 0 < n → xs.length = n → xs ≠ [] := by
    rintro n xs hn hx rfl
    simp at hx
    omega
  refine begin_then_rounds (R := {s | s ∈ R ∧ err s ≤ ε}) (j := j) hk ?_ ?_ ?_ ?_
  · intro xs hx
    by_cases h : xs = []
    · subst h; exact zero
    · exact first xs h hx
  · exact fun xs hx => ⟨enter xs hx, first xs (nonempty hj hx) hx.le⟩
  · exact fun s hs xs hx => ⟨kept s hs.1 xs hx, near s hs.1 xs (nonempty hk hx) hx.le⟩
  · intro s hs xs hx
    by_cases h : xs = []
    · subst h; exact hs.2
    · exact near s hs.1 xs h hx

/-- A ReLU is a line of any slope `g` in [0, 1] plus something between 0 and its value at one of the two ends. -/
theorem relu_band {g l u v : ℝ} (hg : 0 ≤ g) (hg1 : g ≤ 1) (hl : l ≤ v) (hu : v ≤ u) :
    0 ≤ max v 0 - g * v ∧ max v 0 - g * v ≤ max (-(g * l)) ((1 - g) * u) := by
  rcases le_total v 0 with h | h
  · rw [max_eq_right h]
    exact ⟨by nlinarith, le_max_of_le_left (by nlinarith)⟩
  · rw [max_eq_left h]
    exact ⟨by nlinarith, le_max_of_le_right (by nlinarith)⟩

/-- Two inputs in their cells: their product is a straight function of the two places, but for (half width)². -/
theorem product_in_cell {p q w e f : ℝ} (hw : 0 ≤ w) (he : |e| ≤ 1) (hf : |f| ≤ 1) :
    |(p + w * e) * (q + w * f) - (p * q + w * q * e + w * p * f)| ≤ w * w := by
  have : (p + w * e) * (q + w * f) - (p * q + w * q * e + w * p * f) = w * w * (e * f) := by ring
  rw [this, abs_mul, abs_of_nonneg (mul_nonneg hw hw), abs_mul]
  exact mul_le_of_le_one_right (mul_nonneg hw hw) (by nlinarith [abs_nonneg e, abs_nonneg f])

end Certificates

#print axioms Certificates.begin_then_rounds
#print axioms Certificates.near_after_steps
#print axioms Certificates.relu_band
#print axioms Certificates.product_in_cell

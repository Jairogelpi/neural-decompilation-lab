import Mathlib.Basic.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic

/-!
# Which part of a network can be read

To read a unit is to put a formula of few terms in its place. `short_iff` says exactly when it can be done, over a box of inputs, for a formula in the same inputs: what is left out has to weigh `e` or
less. It is a condition and not only a bound: if the sum is over `e`, **no** formula of `k` terms works, whatever its numbers are. So a unit that spreads its weight cannot be read in its own inputs, and it is
not a fault of the method. It can still be readable in other inputs (`other_words`), or only in the inputs that do happen: that is not said here.

That the short formulas and the copied units give a right program all together is `Any.sound`: a formula of few terms is a sum with zeros.
-/

open Finset

namespace Short

variable {n : ℕ}

/-- **A unit has a formula of `k` terms within `e` on the whole box if and only if, without `k` of its terms, what is left weighs `e` or less.** -/
theorem short_iff (a B : Fin n → ℝ) (b : ℝ) (hB : ∀ i, 0 ≤ B i) (k : ℕ) (e : ℝ) :
    (∃ (a' : Fin n → ℝ) (b' : ℝ), #{i | a' i ≠ 0} ≤ k ∧ ∀ x : Fin n → ℝ, (∀ i, |x i| ≤ B i) → |(∑ i, a i * x i + b) - (∑ i, a' i * x i + b')| ≤ e) ↔
      ∃ S : Finset (Fin n), #S ≤ k ∧ ∑ i ∈ Sᶜ, |a i| * B i ≤ e := by
  constructor
  · rintro ⟨a', b', hk, h⟩
    refine ⟨({i | a' i ≠ 0} : Finset (Fin n)), hk, ?_⟩
    -- the worst corner of the box, and the contrary corner
    let x : Fin n → ℝ := fun i => if 0 ≤ a i - a' i then B i else -B i
    have hx : ∀ i, |x i| ≤ B i := fun i => by dsimp only [x]; split_ifs <;> simp [abs_of_nonneg (hB i)]
    have hx' : ∀ i, |(-x) i| ≤ B i := fun i => by rw [Pi.neg_apply, abs_neg]; exact hx i
    have v : ∑ i, (a i - a' i) * x i = ∑ i, |a i - a' i| * B i := sum_congr rfl fun i _ => by
      dsimp only [x]; split_ifs with c
      · rw [abs_of_nonneg c]
      · rw [abs_of_neg (not_le.1 c)]; ring
    have e1 : (∑ i, a i * x i + b) - (∑ i, a' i * x i + b') = ∑ i, (a i - a' i) * x i + (b - b') := by simp only [sub_mul, sum_sub_distrib]; ring
    have e2 : (∑ i, a i * (-x) i + b) - (∑ i, a' i * (-x) i + b') = -(∑ i, (a i - a' i) * x i) + (b - b') := by
      simp only [sub_mul, sum_sub_distrib, Pi.neg_apply, mul_neg, sum_neg_distrib]; ring
    have h1 := (abs_le.1 (h x hx)).2
    have h2 := (abs_le.1 (h (-x) hx')).1
    rw [e1, v] at h1
    rw [e2, v] at h2
    calc _ = ∑ i ∈ ({i | a' i ≠ 0} : Finset (Fin n))ᶜ, |a i - a' i| * B i := sum_congr rfl fun i hi => by
            have : a' i = 0 := by simpa using hi
            rw [this, sub_zero]
      _ ≤ ∑ i, |a i - a' i| * B i := sum_le_sum_of_subset_of_nonneg (subset_univ _) fun i _ _ => mul_nonneg (abs_nonneg _) (hB i)
      _ ≤ e := by linarith
  · rintro ⟨S, hk, h⟩
    refine ⟨fun i => if i ∈ S then a i else 0, b, (card_le_card fun i hi => ?_).trans hk, fun x hx => ?_⟩
    · by_contra c; simp [c] at hi
    · have : (∑ i, a i * x i + b) - (∑ i, (if i ∈ S then a i else 0) * x i + b) = ∑ i ∈ Sᶜ, a i * x i := by
        rw [add_sub_add_right_eq_sub, ← sum_sub_distrib, ← sum_add_sum_compl S, sum_eq_zero (s := S) fun i hi => by simp [hi], zero_add]
        exact sum_congr rfl fun i hi => by simp [mem_compl.1 hi]
      rw [this]
      refine ((abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => ?_)).trans h
      rw [abs_mul]; exact mul_le_mul_of_nonneg_left (hx i) (abs_nonneg _)

/-- With `n` terms of the same weight `w`, a formula of `k` terms fails by `(n - k) w` at least: spread units are not readable in their own inputs. -/
theorem spread (w : ℝ) (hw : 0 ≤ w) (b : ℝ) (k : ℕ) {e : ℝ} (he : e < (n - k) * w) :
    ¬ ∃ (a' : Fin n → ℝ) (b' : ℝ), #{i | a' i ≠ 0} ≤ k ∧ ∀ x : Fin n → ℝ, (∀ i, |x i| ≤ 1) → |(∑ i, w * x i + b) - (∑ i, a' i * x i + b')| ≤ e := by
  intro h
  obtain ⟨S, hS, h⟩ := (short_iff (fun _ => w) (fun _ => 1) b (fun _ => zero_le_one) k e).1 h
  simp only [abs_of_nonneg hw, mul_one, sum_const, card_compl, Fintype.card_fin, nsmul_eq_mul] at h
  have : (n : ℝ) - k ≤ ((n - #S : ℕ) : ℝ) := by
    have h1 : #S ≤ n := by simpa using card_le_univ S
    rw [Nat.cast_sub h1]; have : (#S : ℝ) ≤ k := by exact_mod_cast hS
    linarith
  nlinarith

/-- And the same unit is ONE term with the right word: the sum itself. What can be read depends on the words, and not only on the network. -/
theorem other_words (w b : ℝ) (x : Fin n → ℝ) : ∑ i, w * x i + b = w * (∑ i, x i) + b := by rw [mul_sum]

end Short

#print axioms Short.short_iff
#print axioms Short.spread

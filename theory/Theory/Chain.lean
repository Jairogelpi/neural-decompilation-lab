import Mathlib.Tactic.Linarith
import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Data.Real.Basic

/-!
A program near a network for ever, with a chain of norms (`linked` in research/INV-03/lens.py).

`e t` is the distance between the memory and the lens after `t` inputs. Norm `j` of the next distance is at most
`m j` (what one step misses) and `β j` times norm `j + 1` of this one; the last norm shrinks by `s`.
What one step misses may itself depend on how large the distance is: the step is asked only while all the norms are in their sizes.
-/

namespace Certificates

/-- Sizes that hold themselves up are never passed, after any number of steps. -/
theorem chain_holds {E : Type*} (N : ℕ → E → ℝ) (e : ℕ → E) (k : ℕ) (m β S : ℕ → ℝ) (s : ℝ)
    (hβ : ∀ j, 0 ≤ β j) (hs : 0 ≤ s)
    (first : ∀ j ≤ k, N j (e 0) ≤ S j)
    (step : ∀ t, (∀ j ≤ k, N j (e t) ≤ S j) → ∀ j < k, N j (e (t + 1)) ≤ m j + β j * N (j + 1) (e t))
    (last : ∀ t, (∀ j ≤ k, N j (e t) ≤ S j) → N k (e (t + 1)) ≤ m k + s * N k (e t))
    (up : ∀ j < k, m j + β j * S (j + 1) ≤ S j) (top : m k + s * S k ≤ S k) :
    ∀ t, ∀ j ≤ k, N j (e t) ≤ S j := by
  intro t
  induction t with
  | zero => exact first
  | succ t ih =>
    intro j hj
    rcases Nat.lt_or_eq_of_le hj with h | h
    · have := mul_le_mul_of_nonneg_left (ih (j + 1) h) (hβ j)
      linarith [step t ih j h, up j h]
    · subst h
      have := mul_le_mul_of_nonneg_left (ih j le_rfl) hs
      linarith [last t ih, top]

/-- The size of the last norm: what is missed over what does not shrink. -/
theorem last_size {m s : ℝ} (hs : s < 1) : m + s * (m / (1 - s)) ≤ m / (1 - s) := by
  have h : 0 < 1 - s := by linarith
  have : m / (1 - s) * (1 - s) = m := div_mul_cancel₀ m h.ne'
  nlinarith

/-- One norm is the chain of length 0, so a chain never proves less than the best norm alone. -/
theorem one_norm {E : Type*} (N : E → ℝ) (e : ℕ → E) (m s r : ℝ) (hs : 0 ≤ s) (first : N (e 0) ≤ r)
    (step : ∀ t, N (e t) ≤ r → N (e (t + 1)) ≤ m + s * N (e t)) (top : m + s * r ≤ r) :
    ∀ t, N (e t) ≤ r := fun t =>
  chain_holds (fun _ => N) e 0 (fun _ => m) (fun _ => 0) (fun _ => r) s (fun _ => le_rfl) hs
    (fun _ _ => first) (fun _ _ j h => absurd h (Nat.not_lt_zero j)) (fun t h => step t (h 0 le_rfl))
    (fun j h => absurd h (Nat.not_lt_zero j)) top t 0 le_rfl

end Certificates

import Theory.Noise
import Theory.Wall

/-!
# The last inputs are enough for every stream

theory/COMMON.md, section 16. A machine: a state, a step, a real start. Here the state is that of the network and that of
the program together, and `apart` says how far their answers are at the next input. `after step s₀ l` runs the machine from
its start with the inputs `l`, the last one at the head. Three facts about lists of at most `k + s + 1` inputs:

* `near`: from any state at most `t` from `after step s₀ l`, with `l` of length `k`, `s` more inputs leave a distance of `A t` at most.
* `far`: to put `j ≤ s` inputs before `k` inputs moves the state at most `t`, and at most `(1 - A) t` when `j = s`.
* `answers`: in the states at most `t` from `after step s₀ l` the answers are within `ε`; and from the start with fewer inputs.

Then the answers are within `ε` for every list of inputs, of any length. Nothing is asked of the states that the machine does
not come near, and it is not asked to forget there.
-/

namespace Recent

open Noise

variable {S X : Type*} [PseudoMetricSpace S] {step : S → X → S} {s₀ : S} {k s : ℕ} {A t : ℝ}

/-- The real state is always near the one that the last `k` inputs give from the start. -/
theorem stays (hs : 0 < s)
    (near : ∀ l b : List X, l.length = k → b.length = s → ∀ d, dist d (after step s₀ l) ≤ t →
      dist (after step d b) (after step (after step s₀ l) b) ≤ A * t)
    (far : ∀ l p : List X, l.length = k → p.length ≤ s → dist (after step s₀ (l ++ p)) (after step s₀ l) ≤ t)
    (last : ∀ l p : List X, l.length = k → p.length = s → dist (after step s₀ (l ++ p)) (after step s₀ l) ≤ (1 - A) * t) :
    ∀ n, ∀ L : List X, L.length = n → k ≤ n → dist (after step s₀ L) (after step s₀ (L.take k)) ≤ t := by
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    intro L hL hk
    by_cases small : n ≤ k + s
    · have := far (L.take k) (L.drop k) (by simp; omega) (by simp; omega)
      rwa [List.take_append_drop] at this
    · push Not at small
      let b := L.take s
      let L' := L.drop s
      have e : L = b ++ L' := (List.take_append_drop s L).symm
      have hb : b.length = s := by simp [b]; omega
      have hL' : L'.length = n - s := by simp [L', hL]
      have old := ih (n - s) (by omega) L' hL' (by omega)
      have hl : (L'.take k).length = k := by simp; omega
      have one := near (L'.take k) b hl hb _ old
      rw [← Wall.after_append, ← Wall.after_append, ← e] at one
      let M := b ++ L'.take k
      have hM : M.length = k + s := by simp [M, hb]; omega
      have two := last (M.take k) (M.drop k) (by simp; omega) (by simp; omega)
      rw [List.take_append_drop] at two
      have same : M.take k = L.take k := by
        rw [e]
        simp only [M, List.take_append, List.take_take]
        congr 2
        omega
      rw [same] at two
      calc _ ≤ _ := dist_triangle _ (after step s₀ M) _
        _ ≤ A * t + (1 - A) * t := add_le_add one two
        _ = t := by ring

/-- **Every stream, from lists of at most `k + s + 1` inputs.** -/
theorem every_length {apart : S → X → ℝ} {ε : ℝ} (hs : 0 < s)
    (near : ∀ l b : List X, l.length = k → b.length = s → ∀ d, dist d (after step s₀ l) ≤ t →
      dist (after step d b) (after step (after step s₀ l) b) ≤ A * t)
    (far : ∀ l p : List X, l.length = k → p.length ≤ s → dist (after step s₀ (l ++ p)) (after step s₀ l) ≤ t)
    (last : ∀ l p : List X, l.length = k → p.length = s → dist (after step s₀ (l ++ p)) (after step s₀ l) ≤ (1 - A) * t)
    (short : ∀ l : List X, l.length < k → ∀ x, apart (after step s₀ l) x ≤ ε)
    (answers : ∀ l : List X, l.length = k → ∀ d, dist d (after step s₀ l) ≤ t → ∀ x, apart d x ≤ ε) :
    ∀ (L : List X) x, apart (after step s₀ L) x ≤ ε := by
  intro L x
  by_cases h : L.length < k
  · exact short L h x
  · exact answers (L.take k) (by simp; omega) _ (stays hs near far last _ L rfl (by omega)) x

end Recent

#print axioms Recent.stays
#print axioms Recent.every_length

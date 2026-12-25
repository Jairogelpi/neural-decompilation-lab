import Mathlib.Basic.ENNReal.Basic

/-!
# What a certificate of a program can be

`S` is a pair (memory of the network, state of the program) and `err s` is how far apart their outputs are.
Nothing is assumed of the network or of the program. `run s xs` is the state after the inputs `xs`.
-/

namespace Certificates

variable {S X : Type*}

/-- The state after some inputs. -/
def run (step : S → X → S) (s : S) (xs : List X) : S := xs.foldl step s

/-- From `s`, no sequence of inputs, of any length, takes the outputs further apart than `ε`. -/
def Safe (step : S → X → S) (err : S → ℝ) (ε : ℝ) (s : S) : Prop :=
  ∀ xs : List X, err (run step s xs) ≤ ε

/-- A relation that proves the program: it holds at the start, it is kept, and inside it the outputs are near. -/
structure Invariant (step : S → X → S) (err : S → ℝ) (ε : ℝ) (s₀ : S) (R : Set S) : Prop where
  start : s₀ ∈ R
  kept : ∀ s ∈ R, ∀ x, step s x ∈ R
  near : ∀ s ∈ R, err s ≤ ε

/-- A function that bounds the error of the output and whose level `ε` is kept (the proposed `V(h, z)`). -/
structure Discrepancy (step : S → X → S) (err : S → ℝ) (ε : ℝ) (s₀ : S) (V : S → ℝ) : Prop where
  bounds : ∀ s, err s ≤ V s
  kept : ∀ s x, V s ≤ ε → V (step s x) ≤ ε
  start : V s₀ ≤ ε

variable {step : S → X → S} {err : S → ℝ} {ε : ℝ} {s₀ : S}

theorem Invariant.safe {R : Set S} (h : Invariant step err ε s₀ R) {s : S} (hs : s ∈ R) :
    Safe step err ε s := by
  intro xs
  induction xs generalizing s with
  | nil => exact h.near s hs
  | cons x xs ih => exact ih (h.kept s hs x)

/-- The largest relation: all the safe states. -/
theorem safe_invariant (h : Safe step err ε s₀) : Invariant step err ε s₀ {s | Safe step err ε s} where
  start := h
  kept := fun _ hs x xs => hs (x :: xs)
  near := fun _ hs => hs []

/-- A relation that proves the program exists exactly when the program is right. -/
theorem exists_invariant_iff : (∃ R, Invariant step err ε s₀ R) ↔ Safe step err ε s₀ :=
  ⟨fun ⟨_, h⟩ => h.safe h.start, fun h => ⟨_, safe_invariant h⟩⟩

/-- The function `V` proves exactly the same programs as a relation: it is another way to write it, not a stronger proof. -/
theorem exists_discrepancy_iff : (∃ V, Discrepancy step err ε s₀ V) ↔ Safe step err ε s₀ := by
  classical
  constructor
  · rintro ⟨V, h⟩
    have : Invariant step err ε s₀ {s | V s ≤ ε} :=
      ⟨h.start, fun s hs x => h.kept s x hs, fun s hs => (h.bounds s).trans hs⟩
    exact this.safe this.start
  · intro h
    refine ⟨fun s => if Safe step err ε s then ε else max (err s) (ε + 1), ?_, ?_, ?_⟩
    · intro s
      by_cases hs : Safe step err ε s
      · simp only [hs, ite_true]
        exact hs []
      · simp [hs]
    · intro s x hV
      by_cases hs : Safe step err ε s
      · have : Safe step err ε (step s x) := fun xs => hs (x :: xs)
        simp [this]
      · simp only [hs, ite_false] at hV
        linarith [le_max_right (err s) (ε + 1)]
    · simp [h]

/-- The proofs of SHARP: only every `k` steps must the state be back in the relation. Its states are safe all the same.
So one future that goes out of the limit, from one state, refutes the whole relation, whatever its shape. -/
theorem rounds_safe {R : Set S} {k : ℕ} (hk : 0 < k)
    (kept : ∀ s ∈ R, ∀ xs : List X, xs.length = k → run step s xs ∈ R)
    (near : ∀ s ∈ R, ∀ xs : List X, xs.length ≤ k → err (run step s xs) ≤ ε)
    {s : S} (hs : s ∈ R) : Safe step err ε s := by
  intro xs
  induction hn : xs.length using Nat.strong_induction_on generalizing s xs with
  | _ n ih =>
    subst hn
    by_cases hx : xs.length ≤ k
    · exact near s hs xs hx
    · push Not at hx
      have cut : run step s xs = run step (run step s (xs.take k)) (xs.drop k) := by
        simp only [run, ← List.foldl_append, List.take_append_drop]
      rw [cut]
      exact ih (xs.drop k).length (by rw [List.length_drop]; omega)
        (kept s hs _ (by rw [List.length_take]; omega)) _ rfl

/-- One shape for all the states of the program: if it holds two real states, it holds the first state of the program with the rest of the second. -/
theorem mixed_state {H Z : Type*} [AddCommGroup H] (E : Z → H) (A : Set Z) (K : Set H)
    {R : Set (H × Z)} (hR : R = {p | p.2 ∈ A ∧ p.1 - E p.2 ∈ K})
    {p q : H × Z} (hp : p ∈ R) (hq : q ∈ R) : (E p.2 + (q.1 - E q.2), p.2) ∈ R := by
  subst hR
  exact ⟨hp.1, by simpa using hq.2⟩

section Best
open scoped ENNReal

/-- The largest error of any future. -/
noncomputable def worst (step : S → X → S) (e : S → ℝ≥0∞) (s : S) : ℝ≥0∞ :=
  ⨆ xs : List X, e (run step s xs)

/-- It bounds the error and never grows. -/
theorem worst_step (e : S → ℝ≥0∞) (s : S) (x : X) : worst step e (step s x) ≤ worst step e s :=
  iSup_le fun xs => le_iSup (fun ys : List X => e (run step s ys)) (x :: xs)

/-- And it is the smallest function that does both: every other certificate of this kind is above it. -/
theorem worst_least (e V : S → ℝ≥0∞) (bounds : ∀ s, e s ≤ V s) (kept : ∀ s x, V (step s x) ≤ V s) (s : S) :
    worst step e s ≤ V s := by
  refine iSup_le fun xs => ?_
  induction xs generalizing s with
  | nil => exact bounds s
  | cons x xs ih => exact (ih (step s x)).trans (kept s x)

end Best

end Certificates

#print axioms Certificates.exists_invariant_iff
#print axioms Certificates.exists_discrepancy_iff
#print axioms Certificates.rounds_safe
#print axioms Certificates.mixed_state
#print axioms Certificates.worst_least

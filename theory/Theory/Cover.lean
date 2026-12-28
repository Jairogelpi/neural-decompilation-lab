import Theory.Recent
import Mathlib.Analysis.Normed.Group.Basic

/-!
# Balls around states instead of lists of inputs

theory/COMMON.md, section 16. The network and the program are one machine. Some balls, each with its radius: the real start is
in one of them, one more input takes each ball inside a ball, and in each ball the two answers are within `ε`. Then the answers are
within `ε` for every stream of any length (`every_stream`). The balls need not be about states that the machine really reaches.

How many balls: never fewer than the points of the reached states that are more than `2 t` from each other, whoever chooses
the balls (`at_least`); and if a centre is added only when it is more than `q` from the others, never more than the balls of radius
`q / 2` that cover the place where they are (`at_most`). So the price follows the size of the set of states, not the number of
lists of inputs, that grows without end, nor the number of numbers of the memory.
-/

namespace Cover

open Noise

variable {S X ι : Type*} [PseudoMetricSpace S] {step : S → X → S} {s₀ : S} {c : ι → S} {r : ι → ℝ}

/-- The machine never leaves the balls. -/
theorem stays (start : ∃ i, dist s₀ (c i) ≤ r i) (goes : ∀ i s, dist s (c i) ≤ r i → ∀ x, ∃ j, dist (step s x) (c j) ≤ r j) :
    ∀ L : List X, ∃ i, dist (after step s₀ L) (c i) ≤ r i
  | [] => start
  | x :: L => by
      obtain ⟨i, h⟩ := stays start goes L
      exact goes i _ h x

/-- **Every stream, of any length, from one look at each ball.** -/
theorem every_stream {apart : S → X → ℝ} {ε : ℝ} (start : ∃ i, dist s₀ (c i) ≤ r i)
    (goes : ∀ i s, dist s (c i) ≤ r i → ∀ x, ∃ j, dist (step s x) (c j) ≤ r j)
    (answers : ∀ i s, dist s (c i) ≤ r i → ∀ x, apart s x ≤ ε) (L : List X) (x : X) : apart (after step s₀ L) x ≤ ε := by
  obtain ⟨i, h⟩ := stays start goes L
  exact answers i _ h x

/-- What is really looked at: where the centre goes, for the middle of a piece of the input, and how far the rest of the ball and of
the piece can be from there. -/
theorem goes_of_centres {need : ι → X → ℝ} {mid : ι → X → X}
    (near : ∀ i s, dist s (c i) ≤ r i → ∀ x, dist (step s x) (step (c i) (mid i x)) ≤ need i x)
    (room : ∀ i x, ∃ j, dist (step (c i) (mid i x)) (c j) ≤ r j - need i x) :
    ∀ i s, dist s (c i) ≤ r i → ∀ x, ∃ j, dist (step s x) (c j) ≤ r j := by
  intro i s h x
  obtain ⟨j, hj⟩ := room i x
  exact ⟨j, by linarith [dist_triangle (step s x) (step (c i) (mid i x)) (c j), near i s h x]⟩

/-- The same when each ball has its own ruler `A i` (a linear map: the ball is where `‖A i (s - c i)‖ ≤ r i`). What is really looked
at, with the ruler `B` of the place where the centre goes; and `k`, how many times longer a distance can be with the ruler of the
other ball. -/
theorem every_stream_with_rulers {V W : Type*} [AddCommGroup V] [SeminormedAddCommGroup W]
    {step : V → X → V} {s₀ : V} {c : ι → V} {A : ι → V →+ W} {y : ι → X → V} {B : ι → X → V →+ W} {need : ι → X → ℝ}
    {apart : V → X → ℝ} {ε : ℝ} (start : ∃ i, norm (A i (s₀ - c i)) ≤ r i)
    (near : ∀ i s, norm (A i (s - c i)) ≤ r i → ∀ x, norm (B i x (step s x - y i x)) ≤ need i x)
    (room : ∀ i x, ∃ j k, 0 ≤ k ∧ (∀ v, norm (A j v) ≤ k * norm (B i x v)) ∧ norm (A j (y i x - c j)) + k * need i x ≤ r j)
    (answers : ∀ i s, norm (A i (s - c i)) ≤ r i → ∀ x, apart s x ≤ ε) (L : List X) (x : X) : apart (after step s₀ L) x ≤ ε := by
  have stay : ∀ L : List X, ∃ i, norm (A i (after step s₀ L - c i)) ≤ r i := by
    intro L
    induction L with
    | nil => exact start
    | cons x L ih =>
      obtain ⟨i, h⟩ := ih
      obtain ⟨j, k, hk, longer, fits⟩ := room i x
      refine ⟨j, ?_⟩
      have split : A j (after step s₀ (x :: L) - c j) = A j (step (after step s₀ L) x - y i x) + A j (y i x - c j) := by
        rw [← map_add, sub_add_sub_cancel]; rfl
      rw [split]
      have := mul_le_mul_of_nonneg_left (near i _ h x) hk
      linarith [norm_add_le (A j (step (after step s₀ L) x - y i x)) (A j (y i x - c j)), longer (step (after step s₀ L) x - y i x)]
  obtain ⟨i, h⟩ := stay L
  exact answers i _ h x

/-- Nobody can do it with fewer balls of radius `t` or less than reached states that are far from each other. -/
theorem at_least [Fintype ι] {t : ℝ} (small : ∀ i, r i ≤ t) (start : ∃ i, dist s₀ (c i) ≤ r i) (goes : ∀ i s, dist s (c i) ≤ r i → ∀ x, ∃ j, dist (step s x) (c j) ≤ r j)
    (Ls : Finset (List X)) (far : ∀ L ∈ Ls, ∀ M ∈ Ls, L ≠ M → 2 * t < dist (after step s₀ L) (after step s₀ M)) :
    Ls.card ≤ Fintype.card ι := by
  choose f hf using stays start goes
  refine Finset.card_le_card_of_injOn f (fun _ _ => Finset.mem_univ _) ?_
  intro L hL M hM e
  by_contra ne
  have a := hf L
  have b := hf M
  rw [e] at a
  linarith [far L hL M hM ne, small (f M), dist_triangle_right (after step s₀ L) (after step s₀ M) (c (f M))]

/-- Centres more than `q` from each other are at most as many as the balls of radius `q / 2` that cover the place where they are. -/
theorem at_most {κ : Type*} [Fintype κ] {q : ℝ} (C : Finset S) (p : κ → S) (covered : ∀ s ∈ C, ∃ k, dist s (p k) ≤ q / 2)
    (far : ∀ a ∈ C, ∀ b ∈ C, a ≠ b → q < dist a b) : C.card ≤ Fintype.card κ := by
  classical
  rcases C.eq_empty_or_nonempty with rfl | ⟨s, hs⟩
  · simp
  have : Nonempty κ := ⟨(covered s hs).choose⟩
  choose! f hf using covered
  refine Finset.card_le_card_of_injOn f (fun _ _ => Finset.mem_univ _) ?_
  intro a ha b hb e
  by_contra ne
  have x := hf a ha
  have y := hf b hb
  rw [e] at x
  linarith [far a ha b hb ne, dist_triangle_right a b (p (f b))]

end Cover

#print axioms Cover.every_stream
#print axioms Cover.goes_of_centres
#print axioms Cover.every_stream_with_rulers
#print axioms Cover.at_least
#print axioms Cover.at_most

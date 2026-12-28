import Mathlib.Data.Set.Card
import Theory.Noise

/-!
# Two answers, and no third one

theory/COMMON.md, section 12. No method decides every exact network. But ask it with a noise `δ`, as small as wanted, and a finite search always ends in one of two:

* a finite program with a proof for every length, with room, or
* a list of inputs, not longer than the number of pairs of places, and a noise of at most `δ` in each step, that moves the answer.

`two_answers` is for any memory and inputs with finite lists of places; `two_answers_everywhere` says that in a closed box they always exist.
-/

namespace Noise

universe u v

variable {S X Y : Type*} [PseudoMetricSpace S] [PseudoMetricSpace Y] {step : S → X → S} {out : S → Y} {s₀ : S}
variable {Q C : Type*} (place : Q → S) (round : S → Q) (middle : C → X)

/-- The machine on places and cells. -/
def go (step : S → X → S) (p : Q) (c : C) : Q := round (step (place p) (middle c))

/-- The pairs (a place where the network can be, the state of the machine) after some cells of inputs, when the network may be wrong by `r`. This is a finite search. -/
inductive Search (step : S → X → S) (q₀ : Q) (r : ℝ) : List C → Q → Q → Prop
  | start : Search step q₀ r [] q₀ q₀
  | next {past : List C} {q p : Q} (c : C) (q' : Q) : Search step q₀ r past q p → dist (place q') (step (place q) (middle c)) ≤ r →
      Search step q₀ r (c :: past) q' (go place round middle step p c)

variable {place round middle} {q₀ : Q} {r a δ : ℝ}

/-- Both places of a pair are memories that the network can have after the same inputs, with noise. -/
theorem Search.noisy (hq : place q₀ = s₀) (hr : r ≤ δ) (ha : ∀ s, dist (place (round s)) s ≤ a) (hδ : a ≤ δ) {past : List C} {q p : Q}
    (h : Search place round middle step q₀ r past q p) :
    Noisy step s₀ δ (past.map middle) (place q) ∧ Noisy step s₀ δ (past.map middle) (place p) := by
  induction h with
  | start => rw [hq]; exact ⟨.start, .start⟩
  | next c q' _ hd ih => exact ⟨.next _ ih.1 (hd.trans hr), .next _ ih.2 ((ha _).trans hδ)⟩

/-- **What can be found is found soon.** In a finite search, whatever is reached is reached with no more steps than there are pairs. -/
theorem Search.soon [Finite Q] {past : List C} {q p : Q} (h : Search place round middle step q₀ r past q p) :
    ∃ short : List C, short.length ≤ Nat.card (Q × Q) ∧ Search place round middle step q₀ r short q p := by
  classical
  let R : ℕ → Set (Q × Q) := fun n => {t | ∃ l : List C, l.length ≤ n ∧ Search place round middle step q₀ r l t.1 t.2}
  have up : ∀ n, R n ⊆ R (n + 1) := fun n t ⟨l, hl, h⟩ => ⟨l, by omega, h⟩
  have grow : ∀ n, R n = R (n + 1) → R (n + 1) = R (n + 2) := by
    intro n e
    refine Set.Subset.antisymm (up _) ?_
    rintro ⟨q', p'⟩ ⟨l, hl, h⟩
    cases h with
    | start => exact ⟨[], by simp, .start⟩
    | @next past q p c _ h' hd =>
      have : (q, p) ∈ R n := by rw [e]; exact ⟨past, by simp at hl; omega, h'⟩
      obtain ⟨l', hl', h''⟩ := this
      exact ⟨c :: l', by simp; omega, .next c _ h'' hd⟩
  have stable : ∀ n, R n = R (n + 1) → ∀ k, R n = R (n + k) := by
    intro n e k
    have all : ∀ j, R (n + j) = R (n + j + 1) := by
      intro j
      induction j with
      | zero => exact e
      | succ j ih => exact grow _ ih
    induction k with
    | zero => rfl
    | succ k ih => exact ih.trans (all k)
  have many : ∀ n, (∃ m ≤ n, R m = R (m + 1)) ∨ n < (R n).ncard := by
    intro n
    induction n with
    | zero =>
      right
      exact (Set.ncard_pos (Set.toFinite _)).2 ⟨(q₀, q₀), [], by simp, .start⟩
    | succ n ih =>
      rcases ih with ⟨m, hm, e⟩ | ih
      · exact .inl ⟨m, by omega, e⟩
      · by_cases e : R n = R (n + 1)
        · exact .inl ⟨n, by omega, e⟩
        · right
          have := Set.ncard_lt_ncard ((up n).ssubset_of_ne e) (Set.toFinite _)
          omega
  have total : (R (Nat.card (Q × Q))).ncard ≤ Nat.card (Q × Q) := by
    rw [← Set.ncard_univ]
    exact Set.ncard_le_ncard (Set.subset_univ _) (Set.toFinite _)
  rcases many (Nat.card (Q × Q)) with ⟨m, hm, e⟩ | hlt
  · have here : (q, p) ∈ R (m + (past.length + Nat.card (Q × Q))) := ⟨past, by omega, h⟩
    rw [← stable m e] at here
    obtain ⟨l, hl, h'⟩ := here
    exact ⟨l, hl.trans hm, h'⟩
  · omega

/-- **Two answers.** `E`: the distance asked in the finite search. Either no pair is farther than `E`, and the search is a proof of the machine for every length;
or one is, and a noise of at most `δ` moves the answer of the network by more than `E / 2` after no more inputs than there are pairs. -/
theorem two_answers [Finite Q] (cell : X → C) {w v E : ℝ} (hq : place q₀ = s₀) (ha0 : 0 ≤ a) (ha : ∀ s, dist (place (round s)) s ≤ a)
    (hw : ∀ s q x, dist s (place q) ≤ a → dist (step s x) (step (place q) (middle (cell x))) ≤ w)
    (hv : ∀ s q, dist s (place q) ≤ a → dist (out s) (out (place q)) ≤ v)
    {room : ℝ} (hδ : a + w + room ≤ δ) (hw0 : 0 ≤ w) (hroom : 0 ≤ room) :
    Nonempty (Proof step out s₀ (fun p x => go place round middle step p (cell x)) (fun p => out (place p)) q₀ room (E + v)) ∨
    ∃ past s, past.length ≤ Nat.card (Q × Q) ∧ Noisy step s₀ δ past s ∧ E / 2 < dist (out s) (out (after step s₀ past)) := by
  by_cases h : ∀ past q p, Search place round middle step q₀ (a + w + room) past q p → dist (out (place q)) (out (place p)) ≤ E
  · left
    refine ⟨list_is_a_proof (P := Q) (go := go place round middle step) (round := round) (answer := fun p => out (place p)) (p₀ := q₀) (q₀ := q₀) (δ := room) (ε := E)
      ⟨{t | ∃ past, Search place round middle step q₀ (a + w + room) past t.1 t.2}, ⟨[], .start⟩, ?_, ?_⟩ hq ha ha0 hw hv⟩
    · rintro q p ⟨past, hs⟩ c q' hq'
      exact ⟨c :: past, .next c q' hs hq'⟩
    · rintro q p ⟨past, hs⟩
      exact h past q p hs
  · right
    push Not at h
    obtain ⟨past, q, p, hs, far⟩ := h
    obtain ⟨short, hl, hs'⟩ := hs.soon
    obtain ⟨h1, h2⟩ := hs'.noisy hq hδ ha (by linarith)
    have t := dist_triangle_right (out (place q)) (out (place p)) (out (after step s₀ (short.map middle)))
    by_cases big : E / 2 < dist (out (place q)) (out (after step s₀ (short.map middle)))
    · exact ⟨short.map middle, place q, by simpa using hl, h1, big⟩
    · exact ⟨short.map middle, place p, by simpa using hl, h2, by push Not at big; linarith⟩

/-- **For every network** with continuous step and answer in a closed box, every noise `δ > 0` and every distance `E > 0`: there are finite lists of places and cells for which one of the two answers holds. -/
theorem two_answers_everywhere {S : Type u} {X : Type v} [PseudoMetricSpace S] [PseudoMetricSpace X] [CompactSpace S] [CompactSpace X]
    {step : S → X → S} {out : S → Y} (s₀ : S) (hstep : Continuous fun p : S × X => step p.1 p.2) (hout : Continuous out)
    (hδ : 0 < δ) (E : ℝ) {κ : ℝ} (hκ : 0 < κ) :
    ∃ (Q : Type u) (C : Type v) (_ : Finite Q) (_ : Finite C) (go : Q → C → Q) (answer : Q → Y) (q₀ : Q) (cell : X → C),
      Nonempty (Proof step out s₀ (fun q x => go q (cell x)) answer q₀ (δ / 4) (E + κ)) ∨
      ∃ past s, past.length ≤ Nat.card (Q × Q) ∧ Noisy step s₀ δ past s ∧ E / 2 < dist (out s) (out (after step s₀ past)) := by
  obtain ⟨η, hη, small⟩ := Metric.uniformContinuous_iff.1 (CompactSpace.uniformContinuous_of_continuous hstep) (δ / 4) (by linarith)
  obtain ⟨θ, hθ, still⟩ := Metric.uniformContinuous_iff.1 (CompactSpace.uniformContinuous_of_continuous hout) κ hκ
  have ha : 0 < min (min (η / 2) (θ / 2)) (δ / 4) := by positivity
  set a := min (min (η / 2) (θ / 2)) (δ / 4) with ha'
  have a1 : a ≤ η / 2 := (min_le_left _ _).trans (min_le_left _ _)
  have a2 : a ≤ θ / 2 := (min_le_left _ _).trans (min_le_right _ _)
  have a3 : a ≤ δ / 4 := min_le_right _ _
  obtain ⟨A, hA, f, hf, -⟩ := places (T := S) ha
  obtain ⟨B, hB, g, hg, -⟩ := places (T := X) hη
  have := hA.to_subtype
  have := hB.to_subtype
  refine ⟨Option A, B, inferInstance, inferInstance, _, fun q => out (q.elim s₀ (fun c => (c : S))), none, g,
    two_answers (place := fun q : Option A => q.elim s₀ (fun c => (c : S))) (round := fun s => some (f s)) (middle := fun c : B => (c : X)) (q₀ := none)
      (a := a) (w := δ / 4) (v := κ) g rfl ha.le (fun s => (hf s).le) ?_ ?_ (by linarith) (by linarith) (by linarith)⟩
  · intro s q x hs
    refine (small (a := (s, x)) (b := (_, ((g x : B) : X))) ?_).le
    rw [Prod.dist_eq]
    exact max_lt (lt_of_le_of_lt hs (by linarith)) (by dsimp only; rw [dist_comm]; exact hg x)
  · intro s q hs
    exact (still (lt_of_le_of_lt hs (by linarith))).le

end Noise

#print axioms Noise.two_answers
#print axioms Noise.two_answers_everywhere

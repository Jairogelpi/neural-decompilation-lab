import Mathlib.Topology.MetricSpace.Pseudo.Defs
import Mathlib.Topology.MetricSpace.ProperSpace
import Mathlib.Topology.UniformSpace.HeineCantor
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith

/-!
# A network has a program with a finite proof exactly when it stands a little noise

theory/COMMON.md, section 12. A network is a memory `S`, inputs `X`, a step and an answer. Nothing is said about its kind,
and it does not have to forget: what has to die is the error, not the memory.

* `Noisy δ`: the memories that the network can have when each step may be wrong by `δ`.
* `Stands δ ε`: no such noise, ever, moves the answer more than `ε`.
* `machine_is_near`: then a finite machine is within `ε` of it, for every length.
* `list_exists`, `list_is_a_proof`: and a finite list of pairs, looked at in finitely many points, proves it.
* `stands_of_a_proof`: a proof with some room, of any program, finite or not, is only possible if the network stands noise.
* `finite_proof_iff`: the two together, in a closed box.
-/

namespace Noise

universe u v

variable {S X Y : Type*} [PseudoMetricSpace S] [PseudoMetricSpace Y] {step : S → X → S} {out : S → Y} {s₀ : S}

/-- The memories after some inputs, when each step may be wrong by `δ`. The last input is the head of the list. -/
inductive Noisy (step : S → X → S) (s₀ : S) (δ : ℝ) : List X → S → Prop
  | start : Noisy step s₀ δ [] s₀
  | next {past : List X} {s s' : S} (x : X) : Noisy step s₀ δ past s → dist s' (step s x) ≤ δ → Noisy step s₀ δ (x :: past) s'

/-- What a machine has after some inputs, the last one at the head. -/
def after {P : Type*} (next : P → X → P) (p₀ : P) : List X → P
  | [] => p₀
  | x :: past => next (after next p₀ past) x

theorem noisy_self {δ : ℝ} (hδ : 0 ≤ δ) (past : List X) : Noisy step s₀ δ past (after step s₀ past) := by
  induction past with
  | nil => exact .start
  | cons x past ih => exact .next x ih (by simpa [after] using hδ)

/-- The network stands noise `δ`: no answer ever moves more than `ε`. -/
def Stands (step : S → X → S) (out : S → Y) (s₀ : S) (δ ε : ℝ) : Prop :=
  ∀ past s, Noisy step s₀ δ past s → dist (out s) (out (after step s₀ past)) ≤ ε

/-- A proof with room `δ`: pairs of a memory and a state of the program, that stay pairs even if the network is wrong by `δ`. -/
structure Proof {P : Type*} (step : S → X → S) (out : S → Y) (s₀ : S) (next : P → X → P) (answer : P → Y) (p₀ : P) (δ ε : ℝ) where
  pair : S → P → Prop
  start : pair s₀ p₀
  stay : ∀ s p, pair s p → ∀ x s', dist s' (step s x) ≤ δ → pair s' (next p x)
  near : ∀ s p, pair s p → dist (out s) (answer p) ≤ ε

variable {P : Type*} {next : P → X → P} {answer : P → Y} {p₀ : P} {δ ε : ℝ}

theorem Proof.holds (h : Proof step out s₀ next answer p₀ δ ε) {past : List X} {s : S} (hs : Noisy step s₀ δ past s) :
    h.pair s (after next p₀ past) := by
  induction hs with
  | start => exact h.start
  | next x _ hd ih => exact h.stay _ _ ih x _ hd

/-- What a proof says: the program is near the network for every length. -/
theorem Proof.right (h : Proof step out s₀ next answer p₀ δ ε) (hδ : 0 ≤ δ) (past : List X) :
    dist (out (after step s₀ past)) (answer (after next p₀ past)) ≤ ε :=
  h.near _ _ (h.holds (noisy_self hδ past))

/-- **Only if.** Whatever the program is, a proof with room `δ` says that the network stands noise `δ`. -/
theorem stands_of_a_proof (h : Proof step out s₀ next answer p₀ δ ε) (hδ : 0 ≤ δ) : Stands step out s₀ δ (2 * ε) := by
  intro past s hs
  have a := h.near _ _ (h.holds hs)
  have b := h.right hδ past
  have := dist_triangle_right (out s) (out (after step s₀ past)) (answer (after next p₀ past))
  linarith

section Finite

variable {Q C : Type*} (place : Q → S) (round : S → Q) (cell : X → C) (middle : C → X)

/-- The machine: it keeps one of the memories of a list, and reads only the cell of the input. -/
def machine (step : S → X → S) (q : Q) (x : X) : Q := round (step (place q) (middle (cell x)))

variable {place round cell middle} {a b w : ℝ} {q₀ : Q}

theorem machine_is_noise (hq : place q₀ = s₀) (ha : ∀ s, dist (place (round s)) s ≤ a)
    (hb : ∀ q x, dist (step (place q) (middle (cell x))) (step (place q) x) ≤ b) (hδ : a + b ≤ δ) (past : List X) :
    Noisy step s₀ δ past (place (after (machine place round cell middle step) q₀ past)) := by
  induction past with
  | nil => rw [after, hq]; exact .start
  | cons x past ih =>
    refine .next x ih ?_
    have := dist_triangle (place (round (step (place (after (machine place round cell middle step) q₀ past)) (middle (cell x)))))
      (step (place (after (machine place round cell middle step) q₀ past)) (middle (cell x))) (step (place (after (machine place round cell middle step) q₀ past)) x)
    have h1 := ha (step (place (after (machine place round cell middle step) q₀ past)) (middle (cell x)))
    have h2 := hb (after (machine place round cell middle step) q₀ past) x
    exact (this.trans (add_le_add h1 h2)).trans hδ

/-- **If, the program.** A network that stands noise is a finite machine, for every length, also if it never forgets. -/
theorem machine_is_near (h : Stands step out s₀ δ ε) (hq : place q₀ = s₀) (ha : ∀ s, dist (place (round s)) s ≤ a)
    (hb : ∀ q x, dist (step (place q) (middle (cell x))) (step (place q) x) ≤ b) (hδ : a + b ≤ δ) (past : List X) :
    dist (out (place (after (machine place round cell middle step) q₀ past))) (out (after step s₀ past)) ≤ ε :=
  h _ _ (machine_is_noise hq ha hb hδ past)

/-- A list of pairs (a memory of the list, a state of the program), that is only looked at in the memories of the list and the middles of the cells. -/
structure Pairs (place : Q → S) (middle : C → X) (step : S → X → S) (out : S → Y) (q₀ : Q) (go : P → C → P) (answer : P → Y) (p₀ : P) (room ε : ℝ) where
  pairs : Set (Q × P)
  start : (q₀, p₀) ∈ pairs
  stay : ∀ q p, (q, p) ∈ pairs → ∀ c q', dist (place q') (step (place q) (middle c)) ≤ room → (q', go p c) ∈ pairs
  near : ∀ q p, (q, p) ∈ pairs → dist (out (place q)) (answer p) ≤ ε

/-- **The list is a proof**, for the real network and every length. `w`: how far one step takes two memories that are at `a` or less, and the inputs of one cell. -/
def list_is_a_proof {go : P → C → P} (T : Pairs place middle step out q₀ go answer p₀ (a + w + δ) ε) (hq : place q₀ = s₀)
    (ha : ∀ s, dist (place (round s)) s ≤ a) (ha0 : 0 ≤ a) {v : ℝ}
    (hw : ∀ s q x, dist s (place q) ≤ a → dist (step s x) (step (place q) (middle (cell x))) ≤ w)
    (hv : ∀ s q, dist s (place q) ≤ a → dist (out s) (out (place q)) ≤ v) :
    Proof step out s₀ (fun p x => go p (cell x)) answer p₀ δ (ε + v) where
  pair s p := ∃ q, dist s (place q) ≤ a ∧ (q, p) ∈ T.pairs
  start := ⟨q₀, by rw [hq, dist_self]; exact ha0, T.start⟩
  stay := by
    rintro s p ⟨q, hs, hT⟩ x s' hs'
    refine ⟨round s', by rw [dist_comm]; exact ha s', T.stay q p hT (cell x) _ ?_⟩
    have h1 := dist_triangle (place (round s')) s' (step (place q) (middle (cell x)))
    have h2 := dist_triangle s' (step s x) (step (place q) (middle (cell x)))
    linarith [ha s', hw s q x hs]
  near := by
    rintro s p ⟨q, hs, hT⟩
    have := dist_triangle (out s) (out (place q)) (answer p)
    linarith [hv s q hs, T.near q p hT]

/-- **If, the proof.** If the network stands noise `δ`, the list exists for the machine: the pairs that noise can reach. -/
theorem list_exists (h : Stands step out s₀ δ ε) (hq : place q₀ = s₀) (ha : ∀ s, dist (place (round s)) s ≤ a)
    (hb : ∀ q c x, cell x = c → dist (step (place q) (middle c)) (step (place q) x) ≤ b)
    (onto : ∀ c, cell (middle c) = c) {room : ℝ} (hδ : a + b ≤ δ) (hr : room ≤ δ) :
    Nonempty (Pairs place middle step out q₀ (fun q c => round (step (place q) (middle c))) (fun q => out (place q)) q₀ room (2 * ε)) := by
  refine ⟨⟨{t | ∃ past, Noisy step s₀ δ past (place t.1) ∧ t.2 = after (machine place round cell middle step) q₀ past}, ⟨[], ?_, rfl⟩, ?_, ?_⟩⟩
  · rw [hq]; exact .start
  · rintro q p ⟨past, hs, rfl⟩ c q' hq'
    refine ⟨middle c :: past, .next _ hs (hq'.trans hr), ?_⟩
    simp only [after, machine, onto]
  · rintro q p ⟨past, hs, rfl⟩
    have h1 := h _ _ hs
    have h2 := machine_is_near h hq ha (fun q x => hb q _ x rfl) hδ past
    have := dist_triangle_right (out (place q)) (out (place (after (machine place round cell middle step) q₀ past))) (out (after step s₀ past))
    simp only at h1 ⊢
    linarith

end Finite

/-- A finite list of places as near as wanted, that answers itself in its own places. -/
theorem places {T : Type*} [PseudoMetricSpace T] [CompactSpace T] {η : ℝ} (hη : 0 < η) :
    ∃ (A : Set T) (_ : A.Finite) (f : T → A), (∀ t, dist (f t : T) t < η) ∧ ∀ c : A, f c = c := by
  classical
  obtain ⟨A, hA, cover⟩ := Metric.totallyBounded_iff.1 (isCompact_univ (X := T)).totallyBounded η hη
  have near : ∀ t : T, ∃ c : A, dist (c : T) t < η := by
    intro t
    obtain ⟨y, hy, ht⟩ := Set.mem_iUnion₂.1 (cover (Set.mem_univ t))
    exact ⟨⟨y, hy⟩, by rw [dist_comm]; exact ht⟩
  choose g hg using near
  refine ⟨A, hA, fun t => if h : t ∈ A then ⟨t, h⟩ else g t, fun t => ?_, fun c => by simp⟩
  by_cases h : t ∈ A
  · simpa [h] using hη
  · simpa [h] using hg t

/-- **If.** In a closed box, a network with continuous step and answer that stands some noise has a finite machine near it
and a finite list that proves it (`list_is_a_proof`), with room. It does not have to forget. -/
theorem finite_proof_exists {S : Type u} {X : Type v} [PseudoMetricSpace S] [PseudoMetricSpace X] [CompactSpace S] [CompactSpace X]
    {step : S → X → S} {out : S → Y} {s₀ : S} (hstep : Continuous fun p : S × X => step p.1 p.2) (hout : Continuous out)
    (hδ : 0 < δ) (h : Stands step out s₀ δ ε) {κ : ℝ} (hκ : 0 < κ) :
    ∃ (Q : Type u) (C : Type v) (_ : Finite Q) (_ : Finite C) (go : Q → C → Q) (answer : Q → Y) (q₀ : Q) (cell : X → C) (room : ℝ),
      0 < room ∧ Nonempty (Proof step out s₀ (fun q x => go q (cell x)) answer q₀ room (2 * ε + κ)) := by
  obtain ⟨η, hη, small⟩ := Metric.uniformContinuous_iff.1 (CompactSpace.uniformContinuous_of_continuous hstep) (δ / 4) (by linarith)
  obtain ⟨θ, hθ, still⟩ := Metric.uniformContinuous_iff.1 (CompactSpace.uniformContinuous_of_continuous hout) κ hκ
  have ha : 0 < min (min (η / 2) (θ / 2)) (δ / 4) := by positivity
  set a := min (min (η / 2) (θ / 2)) (δ / 4) with ha'
  have a1 : a ≤ η / 2 := (min_le_left _ _).trans (min_le_left _ _)
  have a2 : a ≤ θ / 2 := (min_le_left _ _).trans (min_le_right _ _)
  have a3 : a ≤ δ / 4 := min_le_right _ _
  obtain ⟨A, hA, f, hf, -⟩ := places (T := S) ha
  obtain ⟨B, hB, g, hg, onto⟩ := places (T := X) hη
  have := hA.to_subtype
  have := hB.to_subtype
  let place : Option A → S := fun q => q.elim s₀ (fun c => (c : S))
  let round : S → Option A := fun s => some (f s)
  let middle : B → X := fun c => (c : X)
  have near : ∀ s, dist (place (round s)) s ≤ a := fun s => (hf s).le
  have moved : ∀ (s t : S) (x : X), dist s t ≤ a → dist (step s x) (step t (middle (g x))) ≤ δ / 4 := by
    intro s t x hs
    refine (small (a := (s, x)) (b := (t, middle (g x))) ?_).le
    rw [Prod.dist_eq]
    exact max_lt (by dsimp only; linarith) (by dsimp only; rw [dist_comm]; exact hg x)
  obtain ⟨T⟩ := list_exists (place := place) (round := round) (cell := g) (middle := middle) (q₀ := none) (b := δ / 4) (room := a + δ / 4 + δ / 4)
    h rfl near (by rintro q c x rfl; rw [dist_comm]; exact moved _ _ x (by rw [dist_self]; exact ha.le)) onto (by linarith) (by linarith)
  exact ⟨Option A, B, inferInstance, inferInstance, fun q c => round (step (place q) (middle c)), fun q => out (place q), none, g, δ / 4, by linarith,
    ⟨list_is_a_proof (s₀ := s₀) T rfl near ha.le (fun s q x hs => moved s _ x hs) (fun s q hs => (still (by linarith)).le)⟩⟩

/-- **Exactly when.** In a closed box, for continuous networks: to stand a little noise and to have a finite program with a proof with room are the same,
but for the size of the tolerance (twice, and as little more as wanted, in one direction; twice in the other). -/
theorem finite_proof_iff {S : Type u} {X : Type v} [PseudoMetricSpace S] [PseudoMetricSpace X] [CompactSpace S] [CompactSpace X]
    {step : S → X → S} {out : S → Y} {s₀ : S} (hstep : Continuous fun p : S × X => step p.1 p.2) (hout : Continuous out) :
    ((∃ δ > 0, Stands step out s₀ δ ε) → ∀ κ > 0, ∃ (Q : Type u) (C : Type v) (_ : Finite Q) (_ : Finite C) (go : Q → C → Q)
        (answer : Q → Y) (q₀ : Q) (cell : X → C) (room : ℝ), 0 < room ∧
        Nonempty (Proof step out s₀ (fun q x => go q (cell x)) answer q₀ room (2 * ε + κ))) ∧
    ((∃ (Q : Type u) (C : Type v) (_ : Finite Q) (_ : Finite C) (go : Q → C → Q)
        (answer : Q → Y) (q₀ : Q) (cell : X → C) (room : ℝ), 0 < room ∧
        Nonempty (Proof step out s₀ (fun q x => go q (cell x)) answer q₀ room ε)) → ∃ δ > 0, Stands step out s₀ δ (2 * ε)) :=
  ⟨fun ⟨_, hδ, h⟩ _ hκ => finite_proof_exists hstep hout hδ h hκ,
   fun ⟨_, _, _, _, _, _, _, _, room, hr, ⟨p⟩⟩ => ⟨room, hr, stands_of_a_proof p hr.le⟩⟩

end Noise

#print axioms Noise.stands_of_a_proof
#print axioms Noise.machine_is_near
#print axioms Noise.list_is_a_proof
#print axioms Noise.list_exists
#print axioms Noise.finite_proof_iff

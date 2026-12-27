import Mathlib.MeasureTheory.Constructions.Pi
import Mathlib.MeasureTheory.Measure.Typeclasses.Probability
import Mathlib.MeasureTheory.Constructions.BorelSpace.Order
import Mathlib.MeasureTheory.Constructions.BorelSpace.Real

/-!
# What a sample proves of a program and a network, of any kind and any size

theory/COMMON.md, section 15. `Ω` is the set of streams of inputs, with a law `μ`; `D ω` is the largest distance between
the program and the network along the stream `ω`. Nothing else is said of the network: it can have any kind of memory, also
one that grows, and it can be as large as wanted. `n` streams are drawn, and the largest distance seen is `t`.

* `rare`: something that happens in a part `p` of the streams is not missed by `n` of them, but with probability `(1 - p) ^ n`.
* `worst_seen`: with the same doubt, less than a part `p` of all the streams has a distance larger than the largest seen.
  The distance does not have to be chosen before.
* `every_stream`: and if streams that are neighbours have distances that differ by `η` at most, and each stream has at least a
  part `q` of neighbours, then **no** stream, of all, has a distance larger than the largest seen plus `η`, with doubt `(1 - q) ^ n`.
* `box_of_neighbours`: with independent inputs, that part is a product with one factor for each input. The inputs that have been
  forgotten give the factor 1, so what it costs follows what is remembered and not the length.
-/

open MeasureTheory
open scoped ENNReal

namespace Sampled

variable {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ] {p q : ℝ≥0∞}

/-- All of `n` independent streams fall in `A`. -/
theorem all_in (A : Set Ω) (n : ℕ) : Measure.pi (fun _ : Fin n => μ) {s | ∀ i, s i ∈ A} = μ A ^ n := by
  have : {s : Fin n → Ω | ∀ i, s i ∈ A} = Set.pi Set.univ fun _ => A := by ext s; simp
  rw [this, Measure.pi_pi]; simp

theorem rare {B : Set Ω} (hB : MeasurableSet B) (h : p ≤ μ B) (n : ℕ) :
    Measure.pi (fun _ : Fin n => μ) {s | ∀ i, s i ∉ B} ≤ (1 - p) ^ n := by
  have := all_in μ Bᶜ n
  simp only [Set.mem_compl_iff] at this
  rw [this, prob_compl_eq_one_sub hB]
  gcongr

/-- **The largest distance seen.** Only with probability `(1 - p) ^ n` there is a part `p` of streams that are worse than all that were seen. -/
theorem worst_seen {D : Ω → ℝ} (hD : Measurable D) (n : ℕ) :
    Measure.pi (fun _ : Fin n => μ) {s | ∃ t, (∀ i, D (s i) ≤ t) ∧ p ≤ μ {ω | t < D ω}} ≤ (1 - p) ^ n := by
  let T : Set ℝ := {t | p ≤ μ {ω | t < D ω}}
  have down : ∀ t ∈ T, ∀ r ≤ t, r ∈ T := fun t ht r hr => ht.trans (measure_mono fun ω h => lt_of_le_of_lt hr h)
  have one : ∀ t ∈ T, μ {ω | D ω ≤ t} ≤ 1 - p := by
    intro t ht
    have e : {ω | D ω ≤ t} = {ω | t < D ω}ᶜ := by ext ω; simp
    rw [e, prob_compl_eq_one_sub (measurableSet_lt measurable_const hD)]
    exact tsub_le_tsub_left ht 1
  have low : μ {ω | D ω ∈ T} ≤ 1 - p := by
    by_cases top : ∃ t ∈ T, ∀ r ∈ T, r ≤ t
    · obtain ⟨t, ht, up⟩ := top
      have sub : {ω | D ω ∈ T} ⊆ {ω | D ω ≤ t} := fun ω h => up _ h
      exact (measure_mono sub).trans (one t ht)
    · push Not at top
      have cover : {ω | D ω ∈ T} ⊆ ⋃ r : {r : ℚ // (r : ℝ) ∈ T}, {ω | D ω ≤ r.1} := by
        intro ω h
        obtain ⟨t, ht, more⟩ := top _ h
        obtain ⟨r, h1, h2⟩ := exists_rat_btwn more
        exact Set.mem_iUnion.2 ⟨⟨r, down t ht r h2.le⟩, h1.le⟩
      refine (measure_mono cover).trans ?_
      rw [Directed.measure_iUnion]
      · exact iSup_le fun r => one _ r.2
      · intro a b
        rcases le_total a.1 b.1 with h | h
        · have h' : (a.1 : ℝ) ≤ b.1 := by exact_mod_cast h
          exact ⟨b, fun ω (hω : D ω ≤ a.1) => (hω.trans h' : D ω ≤ b.1), subset_rfl⟩
        · have h' : (b.1 : ℝ) ≤ a.1 := by exact_mod_cast h
          exact ⟨a, subset_rfl, fun ω (hω : D ω ≤ b.1) => (hω.trans h' : D ω ≤ a.1)⟩
  have sub : {s : Fin n → Ω | ∃ t, (∀ i, D (s i) ≤ t) ∧ p ≤ μ {ω | t < D ω}} ⊆ {s | ∀ i, s i ∈ {ω | D ω ∈ T}} := by
    rintro s ⟨t, all, ht⟩ i
    exact down t ht _ (all i)
  refine (measure_mono sub).trans ?_
  rw [all_in μ {ω | D ω ∈ T} n]
  gcongr

/-- **From some streams to every stream.** A stream with a large distance does not come alone: its neighbours have it too. -/
theorem every_stream {D : Ω → ℝ} (hD : Measurable D) {η : ℝ} (near : Ω → Set Ω) (many : ∀ ω, q ≤ μ (near ω))
    (still : ∀ ω, ∀ ω' ∈ near ω, D ω ≤ D ω' + η) (n : ℕ) :
    Measure.pi (fun _ : Fin n => μ) {s | ∃ t, (∀ i, D (s i) ≤ t) ∧ ∃ ω, t + η < D ω} ≤ (1 - q) ^ n := by
  refine (measure_mono ?_).trans (worst_seen μ hD n (p := q))
  rintro s ⟨t, all, ω, hω⟩
  refine ⟨t, all, (many ω).trans (measure_mono fun ω' h => ?_)⟩
  have := still ω ω' h
  show t < D ω'
  linarith

end Sampled

/-- The part of neighbours, when the inputs are independent: a product, with the factor 1 for each input that does not matter any more. -/
theorem Sampled.box_of_neighbours {L : ℕ} {X : Type*} [MeasurableSpace X] (ν : Fin L → Measure X) [∀ i, IsProbabilityMeasure (ν i)]
    (near : Fin L → Set X) (kept : Finset (Fin L)) (forgotten : ∀ i ∉ kept, near i = Set.univ) :
    Measure.pi ν (Set.pi Set.univ near) = ∏ i ∈ kept, ν i (near i) := by
  rw [Measure.pi_pi]
  exact (Finset.prod_subset (Finset.subset_univ kept) fun i _ h => by rw [forgotten i h]; simp).symm

#print axioms Sampled.rare
#print axioms Sampled.worst_seen
#print axioms Sampled.every_stream
#print axioms Sampled.box_of_neighbours

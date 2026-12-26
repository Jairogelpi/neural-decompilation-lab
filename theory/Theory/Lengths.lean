import Mathlib.Topology.MetricSpace.Basic
import Mathlib.Topology.Compactness.Compact
import Theory.Certificates

/-!
# Every network, up to a length

theory/UNIVERSAL.md. Nothing is asked of the memory: it does not have to forget. The steps and the output are continuous, and the inputs live in a compact set (as [-1, 1]).
Then, for each length and each tolerance, a finite list of sequences and of the answers to them says all the other answers.
It says that the table exists. It does not say that it is small, and it says nothing of longer sequences.
-/

namespace Certificates

theorem run_continuous {S X : Type*} [TopologicalSpace S] [TopologicalSpace X] {step : S → X → S}
    (hs : Continuous fun p : S × X => step p.1 p.2) :
    ∀ n : ℕ, Continuous fun p : S × (Fin n → X) => run step p.1 (List.ofFn p.2)
  | 0 => by simpa [run] using continuous_fst
  | n + 1 => by
    have next : Continuous fun p : S × (Fin (n + 1) → X) => (step p.1 (p.2 0), fun i : Fin n => p.2 i.succ) := by
      refine Continuous.prodMk (hs.comp (continuous_fst.prodMk ((continuous_apply 0).comp continuous_snd))) ?_
      exact continuous_pi fun i => (continuous_apply i.succ).comp continuous_snd
    have := (run_continuous hs n).comp next
    simpa [run, Function.comp_def, List.ofFn_succ] using this

/-- Any network with continuous steps, any length `n`, any tolerance: a finite table is enough. -/
theorem every_network_to_a_length {S X Y : Type*} [TopologicalSpace S] [TopologicalSpace X] [CompactSpace X] [PseudoMetricSpace Y]
    {step : S → X → S} {out : S → Y} (hs : Continuous fun p : S × X => step p.1 p.2) (ho : Continuous out) (s₀ : S)
    (n : ℕ) {ε : ℝ} (hε : 0 < ε) :
    ∃ centres : Finset (Fin n → X), ∀ xs : Fin n → X, ∃ c ∈ centres,
      dist (out (run step s₀ (List.ofFn xs))) (out (run step s₀ (List.ofFn c))) < ε := by
  have hf : Continuous fun xs : Fin n → X => out (run step s₀ (List.ofFn xs)) :=
    ho.comp ((run_continuous hs n).comp (continuous_const.prodMk continuous_id))
  obtain ⟨t, -, ht⟩ := (isCompact_univ : IsCompact (Set.univ : Set (Fin n → X))).elim_nhds_subcover
    (fun c => {xs | dist (out (run step s₀ (List.ofFn xs))) (out (run step s₀ (List.ofFn c))) < ε})
    (fun c _ => (isOpen_lt (hf.dist continuous_const) continuous_const).mem_nhds (by simpa using hε))
  refine ⟨t, fun xs => ?_⟩
  obtain ⟨c, hc, h⟩ := Set.mem_iUnion₂.1 (ht (Set.mem_univ xs))
  exact ⟨c, hc, h⟩

end Certificates

#print axioms Certificates.every_network_to_a_length

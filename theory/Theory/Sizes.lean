import Mathlib.Topology.Order.OrderClosed
import Mathlib.Topology.Compactness.Compact
import Mathlib.Data.Real.Basic
import Mathlib.Topology.Instances.Real.Lemmas

/-!
# A program of this size, or a few sequences that kill all of them

theory/UNIVERSAL.md. `P` is all the programs of one form, given by their numbers, that live in a compact set (as [-10, 10]). `far p xs` is the distance between the program `p` and the network after the inputs `xs`.
The network can be any: nothing is asked of its steps or of its memory, and `xs` can have any length.
It is about what exists. To find which of the two is true can still be impossible: the first one needs a proof for infinitely many sequences.
-/

namespace Certificates

/-- For any network and any form of program: one of them is right for every sequence, or finitely many sequences are enough to show that none is. -/
theorem a_program_or_few_sequences {P X : Type*} [TopologicalSpace P] [CompactSpace P] {far : P → List X → ℝ}
    (hf : ∀ xs, Continuous fun p => far p xs) (ε : ℝ) :
    (∃ p, ∀ xs, far p xs ≤ ε) ∨ ∃ few : Finset (List X), ∀ p, ∃ xs ∈ few, ε < far p xs := by
  by_cases h : ∃ p, ∀ xs, far p xs ≤ ε
  · exact Or.inl h
  · push Not at h
    obtain ⟨few, hfew⟩ := (isCompact_univ : IsCompact (Set.univ : Set P)).elim_finite_subcover
      (fun xs => {p | ε < far p xs}) (fun xs => isOpen_lt continuous_const (hf xs))
      (fun p _ => Set.mem_iUnion.2 (h p))
    refine Or.inr ⟨few, fun p => ?_⟩
    obtain ⟨xs, hx, hp⟩ := Set.mem_iUnion₂.1 (hfew (Set.mem_univ p))
    exact ⟨xs, hx, hp⟩

end Certificates

#print axioms Certificates.a_program_or_few_sequences

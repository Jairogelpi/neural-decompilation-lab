import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.LinearAlgebra.Dual.Lemmas
import Mathlib.Tactic

/-!
# The operations inside a ReLU step can be seen

A unit leaves a fold where it turns on. Two layers that calculate the same function have the same folds, so they have the same units,
up to order, scale and units that fold in the same place. What cannot be seen is only what never turns on or off where one can look.
Known for ReLU and other activations with other words (Albertini and Sontag 1993; Phuong and Lampert 2020; Rolnick and Kording 2020).
-/

namespace Decompile

variable {ι κ E G : Type*} [Fintype ι] [Fintype κ] [AddCommGroup E] [Module ℝ E] [AddCommGroup G] [Module ℝ G]

/-- One ReLU step, seen as a function of memory and input together: unit `j` turns on where `ℓ j y + b j > 0` and writes `a j`. -/
def layer (a : ι → G) (l : ι → E →ₗ[ℝ] ℝ) (b : ι → ℝ) (c : G) (y : E) : G := c + ∑ j, max 0 (l j y + b j) • a j

/-- One unit, on a small line: no fold unless the point is at its edge. -/
theorem fold_one (u v : ℝ) : ∃ r > 0, ∀ e : ℝ, 0 ≤ e → e ≤ r →
    max 0 (u + e * v) + max 0 (u - e * v) - 2 * max 0 u = e * (if u = 0 then |v| else 0) := by
  by_cases h : u = 0
  · refine ⟨1, one_pos, fun e e0 _ => ?_⟩
    subst h
    rcases le_total 0 v with hv | hv
    · have := mul_nonneg e0 hv
      simp [abs_of_nonneg hv, this]
    · have := mul_nonpos_of_nonneg_of_nonpos e0 hv
      simp [abs_of_nonpos hv, this]
  · refine ⟨|u| / (|v| + 1), by positivity, fun e e0 er => ?_⟩
    have k : |e * v| ≤ |u| := by
      rw [abs_mul, abs_of_nonneg e0]
      rw [le_div_iff₀ (by positivity)] at er
      nlinarith [abs_nonneg v]
    rw [ite_eq_right h, mul_zero]
    have k' := abs_le.1 k
    rcases lt_or_gt_of_ne h with hu | hu
    · rw [abs_of_neg hu] at k'
      rw [max_eq_left (by linarith [k'.2]), max_eq_left (by linarith [k'.1]), max_eq_left hu.le]; ring
    · rw [abs_of_pos hu] at k'
      rw [max_eq_right (by linarith [k'.1]), max_eq_right (by linarith [k'.2]), max_eq_right hu.le]; ring

/-- **The fold of a step at a point, along any direction, is the sum of the units that are at their edge there, and of nothing else.** -/
theorem fold (a : ι → G) (l : ι → E →ₗ[ℝ] ℝ) (b : ι → ℝ) (c : G) (y d : E) : ∃ r : ℝ, r > 0 ∧ ∀ e : ℝ, 0 ≤ e → e ≤ r →
    layer a l b c (y + e • d) + layer a l b c (y - e • d) - (2 : ℝ) • layer a l b c y
      = e • ∑ j, (if l j y + b j = 0 then |l j d| else 0) • a j := by
  choose r r0 hr using fun j => fold_one (l j y + b j) (l j d)
  obtain ⟨s, s0, hs⟩ : ∃ s : ℝ, s > 0 ∧ ∀ j, s ≤ r j := by
    rcases isEmpty_or_nonempty ι with h | h
    · exact ⟨1, one_pos, fun j => (h.false j).elim⟩
    · exact ⟨Finset.univ.inf' Finset.univ_nonempty r, (Finset.lt_inf'_iff _).2 fun j _ => r0 j, fun j => Finset.inf'_le _ (Finset.mem_univ j)⟩
  refine ⟨s, s0, fun e e0 es => ?_⟩
  have t : ∀ j, max 0 (l j (y + e • d) + b j) • a j + max 0 (l j (y - e • d) + b j) • a j - (2 : ℝ) • max 0 (l j y + b j) • a j
      = e • (if l j y + b j = 0 then |l j d| else 0) • a j := by
    intro j
    have p : l j (y + e • d) + b j = l j y + b j + e * l j d := by simp only [map_add, map_smul, smul_eq_mul]; ring
    have q : l j (y - e • d) + b j = l j y + b j - e * l j d := by simp only [map_sub, map_smul, smul_eq_mul]; ring
    rw [p, q, smul_smul, smul_smul, ← hr j e e0 (es.trans (hs j)), sub_smul, add_smul]
  simp only [layer, Finset.smul_sum, ← t, Finset.sum_sub_distrib, Finset.sum_add_distrib, smul_add]
  rw [two_smul ℝ c]; abel

/-- Some conditions, each true somewhere: there is a point where all are true together. -/
theorem all_at_once {V : Type*} [AddCommGroup V] [Module ℝ V] {τ : Type*} (s : Finset τ) (f : τ → V →ₗ[ℝ] ℝ) (g : τ → ℝ)
    (h : ∀ i ∈ s, ∃ v, f i v + g i ≠ 0) : ∃ v, ∀ i ∈ s, f i v + g i ≠ 0 := by
  classical
  induction s using Finset.induction_on with
  | empty => exact ⟨0, by simp⟩
  | insert i s hi ih =>
    obtain ⟨p, hp⟩ := ih fun j hj => h j (Finset.mem_insert_of_mem hj)
    obtain ⟨q, hq⟩ := h i (Finset.mem_insert_self i s)
    -- on the line from p to q each condition fails at most once
    have bad : ∀ j ∈ insert i s, {t : ℝ | f j (p + t • (q - p)) + g j = 0}.Finite := by
      intro j hj
      refine Set.Subsingleton.finite fun t ht t' ht' => ?_
      simp only [Set.mem_ofPred_eq, map_add, map_smul, map_sub, smul_eq_mul] at ht ht'
      by_contra ne
      have z : (t - t') * (f j q - f j p) = 0 := by linarith
      have z' := (mul_eq_zero.1 z).resolve_left (sub_ne_zero.2 ne)
      rcases Finset.mem_insert.1 hj with e | e
      · subst e; exact hq (by rw [z'] at ht; linarith)
      · exact hp j e (by rw [z'] at ht; linarith)
    obtain ⟨t, ht⟩ := ((insert i s).finite_toSet.biUnion bad).exists_notMem
    refine ⟨p + t • (q - p), fun j hj hz => ht ?_⟩
    exact Set.mem_biUnion (Finset.mem_coe.2 hj) hz

/-- **The operations of a step are not free.** Two ReLU steps calculate the same. A unit of the first folds in a place of its own.
Then units of the second fold in exactly that place, and together they do exactly what that unit does, in every direction. -/
theorem operations_seen {a : ι → G} {l : ι → E →ₗ[ℝ] ℝ} {b : ι → ℝ} {c : G} {a' : κ → G} {l' : κ → E →ₗ[ℝ] ℝ} {b' : κ → ℝ} {c' : G}
    (same : ∀ y, layer a l b c y = layer a' l' b' c' y) (j : ι) (hj : l j ≠ 0)
    (own : ∀ i, i ≠ j → ∃ y, l j y + b j = 0 ∧ l i y + b i ≠ 0) (d : E) [DecidablePred fun k => ∀ y, l j y + b j = 0 → l' k y + b' k = 0] :
    |l j d| • a j = ∑ k with ∀ y, l j y + b j = 0 → l' k y + b' k = 0, |l' k d| • a' k := by
  classical
  obtain ⟨w, hw⟩ : ∃ w, l j w ≠ 0 := by by_contra h; push Not at h; exact hj (LinearMap.ext h)
  obtain ⟨y0, h0⟩ : ∃ y0, l j y0 + b j = 0 := ⟨(-b j / l j w) • w, by simp [hw]⟩
  let V := LinearMap.ker (l j)
  -- a point of the edge of `j` that is not on any other edge, except those that hold all of it
  let f : ι ⊕ κ → V →ₗ[ℝ] ℝ := Sum.elim (fun i => (l i).comp V.subtype) (fun k => (l' k).comp V.subtype)
  let g : ι ⊕ κ → ℝ := Sum.elim (fun i => l i y0 + b i) (fun k => l' k y0 + b' k)
  have mem : ∀ y, l j y + b j = 0 → y - y0 ∈ V := fun y hy => by simp only [V, LinearMap.mem_ker, map_sub]; linarith
  obtain ⟨v, hv⟩ := all_at_once (Finset.univ.filter fun i => ∃ v, f i v + g i ≠ 0) f g fun i hi => (Finset.mem_filter.1 hi).2
  have edge : l j (y0 + v) + b j = 0 := by have := v.2; simp only [V, LinearMap.mem_ker] at this; rw [map_add, this]; linarith
  have A : ∀ i, l i (y0 + v) + b i = 0 ↔ i = j := by
    refine fun i => ⟨fun h => ?_, fun h => h ▸ edge⟩
    by_contra ne
    obtain ⟨y, hy, hy'⟩ := own i ne
    refine hv (.inl i) (Finset.mem_filter.2 ⟨Finset.mem_univ _, ⟨y - y0, mem y hy⟩, ?_⟩) ?_
    · simp only [f, g, Sum.elim_inl, LinearMap.comp_apply, Submodule.subtype_apply, map_sub]; intro z; exact hy' (by linarith)
    · simp only [f, g, Sum.elim_inl, LinearMap.comp_apply, Submodule.subtype_apply]; rw [map_add] at h; linarith
  have B : ∀ k, l' k (y0 + v) + b' k = 0 ↔ ∀ y, l j y + b j = 0 → l' k y + b' k = 0 := by
    refine fun k => ⟨fun h y hy => ?_, fun h => h _ edge⟩
    by_contra hy'
    refine hv (.inr k) (Finset.mem_filter.2 ⟨Finset.mem_univ _, ⟨y - y0, mem y hy⟩, ?_⟩) ?_
    · simp only [f, g, Sum.elim_inr, LinearMap.comp_apply, Submodule.subtype_apply, map_sub]; intro z; exact hy' (by linarith)
    · simp only [f, g, Sum.elim_inr, LinearMap.comp_apply, Submodule.subtype_apply]; rw [map_add] at h; linarith
  obtain ⟨r, r0, hr⟩ := fold a l b c (y0 + v) d
  obtain ⟨r', r0', hr'⟩ := fold a' l' b' c' (y0 + v) d
  have m0 : 0 < min r r' := lt_min r0 r0'
  have key := (hr _ m0.le (min_le_left _ _)).symm.trans ((by simp only [same]) : _ = _) |>.trans (hr' _ m0.le (min_le_right _ _))
  have key' := smul_right_injective G m0.ne' key
  simp only [A, B, ite_smul, zero_smul, Finset.sum_ite_eq', Finset.mem_univ, ite_true] at key'
  rw [key', Finset.sum_filter]

end Decompile

#print axioms Decompile.fold
#print axioms Decompile.operations_seen

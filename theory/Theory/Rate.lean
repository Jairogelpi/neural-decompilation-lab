import Theory.General
import Mathlib.Probability.Moments.SubGaussian

/-!
# How often a program says the same as its network

`Decompile.tests` is for tests that all come out right. A short program does not always say the same as the network, so the question is how often. `rate` is the inequality of Hoeffding (1963), known, for this case:
`N` cases drawn by chance and one by one. If the program is wrong in a part `q` of all the cases, the part that is seen is under `q - ε` with probability `exp (-2 N ε²)` at most. The size of the network does not appear.
It is about cases drawn in the same way, and not about every case.
-/

open MeasureTheory ProbabilityTheory Real

namespace Decompile

variable {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]

theorem rate {bad : Set Ω} (hb : MeasurableSet bad) {ε : ℝ} (hε : 0 ≤ ε) (N : ℕ) :
    (Measure.pi fun _ : Fin N => μ).real {t | ∑ i, bad.indicator (fun _ => (1 : ℝ)) (t i) ≤ N * (μ.real bad - ε)} ≤ exp (-2 * N * ε ^ 2) := by
  set f : Ω → ℝ := fun x => μ.real bad - bad.indicator (fun _ => (1 : ℝ)) x with hf
  have mi : Measurable (bad.indicator (fun _ => (1 : ℝ))) := measurable_const.indicator hb
  have mf : Measurable f := measurable_const.sub mi
  have zero : ∫ x, f x ∂μ = 0 := by
    have int : Integrable (bad.indicator (fun _ => (1 : ℝ))) μ := (integrable_const 1).indicator hb
    simp only [hf]
    rw [integral_sub (integrable_const _) int, integral_indicator hb]
    simp [Measure.real]
  have range : ∀ x, f x ∈ Set.Icc (μ.real bad - 1) (μ.real bad) := fun x => by
    simp only [hf, Set.indicator]; split_ifs <;> constructor <;> norm_num
  have ind : iIndepFun (fun (i : Fin N) (t : Fin N → Ω) => f (t i)) (Measure.pi fun _ : Fin N => μ) := iIndepFun_pi fun _ => mf.aemeasurable
  have sub : ∀ i ∈ (Finset.univ : Finset (Fin N)), HasSubgaussianMGF (fun t : Fin N → Ω => f (t i)) ((‖μ.real bad - (μ.real bad - 1)‖₊ / 2) ^ 2) (Measure.pi fun _ : Fin N => μ) := fun i _ =>
    hasSubgaussianMGF_of_mem_Icc_of_integral_eq_zero (mf.comp (measurable_pi_apply i)).aemeasurable (Filter.Eventually.of_forall fun t => range (t i))
      (by rw [← zero]; exact integral_comp_eval (μ := fun _ : Fin N => μ) (i := i) mf.aestronglyMeasurable)
  have h := HasSubgaussianMGF.measure_sum_ge_le_of_iIndepFun ind sub (ε := N * ε) (by positivity)
  have same : {t : Fin N → Ω | ∑ i, bad.indicator (fun _ => (1 : ℝ)) (t i) ≤ N * (μ.real bad - ε)} = {t | N * ε ≤ ∑ i, f (t i)} := by
    ext t
    simp only [Set.mem_setOf_eq, hf, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    constructor <;> intro h <;> linarith
  rw [same]
  refine h.trans (exp_le_exp.2 ?_)
  rw [show μ.real bad - (μ.real bad - 1) = 1 by ring]
  rcases Nat.eq_zero_or_pos N with c | c
  · subst c; simp
  · have n0 : (0 : ℝ) < N := by exact_mod_cast c
    simp only [nnnorm_one, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, NNReal.coe_mul, NNReal.coe_natCast, NNReal.coe_pow, NNReal.coe_div, NNReal.coe_one, NNReal.coe_ofNat]
    rw [show -(N * ε) ^ 2 / (2 * (N * (1 / 2) ^ 2)) = -2 * N * ε ^ 2 by field_simp]

end Decompile

#print axioms Decompile.rate

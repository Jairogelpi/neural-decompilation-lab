import Mathlib.Topology.MetricSpace.Basic
import Mathlib.Topology.UniformSpace.HeineCantor
import Mathlib.MeasureTheory.Constructions.Pi
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Data.List.GetD
import Mathlib.Data.Set.Finite.List
import Mathlib.MeasureTheory.Measure.Real
import Mathlib.MeasureTheory.Measure.Typeclasses.Probability
import Mathlib.MeasureTheory.Order.Lattice
import Mathlib.Tactic

/-!
# Which machines can be turned into a program, in general

Any machine with a continuous step and a bounded closed memory: a recurrent network, a transformer with a window, of any size.
`Forgets`: the memory now is decided by the inputs of the past. It is the echo state property (Jaeger 2001).
That networks with small weights are near machines with a finite window is known (Hammer and Tino 2003).
-/

open Set Filter Topology MeasureTheory

namespace Decompile

section Forget

universe v

variable {H : Type*} {X : Type v}

/-- Two histories with the same inputs, without beginning, end in the same memory. `s 0` is the last input, `a 0` the memory now. -/
def Forgets (F : H → X → H) : Prop :=
  ∀ (s : ℕ → X) (a b : ℕ → H), (∀ n, a n = F (a (n + 1)) (s n)) → (∀ n, b n = F (b (n + 1)) (s n)) → a 0 = b 0

/-- The memory after some inputs, the last one first. -/
def run (F : H → X → H) (h : H) (v : List X) : H := v.foldr (fun x h => F h x) h

theorem foldl_eq_run (F : H → X → H) (h : H) (w : List X) : w.foldl F h = run F h w.reverse := by
  simp [run, List.foldr_reverse]

theorem run_append (F : H → X → H) (h : H) (u v : List X) : run F h (u ++ v) = run F (run F h v) u := by
  simp [run, List.foldr_append]

variable [MetricSpace H] [CompactSpace H] [MetricSpace X] [CompactSpace X] {F : H → X → H}

/-- Who forgets, forgets at the same pace for every memory and every input: `k` inputs are enough. -/
theorem Forgets.window (hF : Continuous fun p : H × X => F p.1 p.2) (forgets : Forgets F) {δ : ℝ} (hδ : 0 < δ) :
    ∃ k, ∀ (v : List X) (h h' : H), v.length = k → dist (run F h v) (run F h' v) < δ := by
  by_contra! no
  -- histories of two memories with the same inputs, right in the last `k` steps, and still far
  let C : ℕ → Set ((ℕ → H) × (ℕ → H) × (ℕ → X)) := fun k =>
    {p | (∀ n < k, p.1 n = F (p.1 (n + 1)) (p.2.2 n)) ∧ (∀ n < k, p.2.1 n = F (p.2.1 (n + 1)) (p.2.2 n)) ∧ δ ≤ dist (p.1 0) (p.2.1 0)}
  have closed : ∀ k, IsClosed (C k) := by
    intro k
    have e : C k = (⋂ n, ⋂ (_ : n < k), {p | p.1 n = F (p.1 (n + 1)) (p.2.2 n)}) ∩
        ((⋂ n, ⋂ (_ : n < k), {p | p.2.1 n = F (p.2.1 (n + 1)) (p.2.2 n)}) ∩ {p | δ ≤ dist (p.1 0) (p.2.1 0)}) := by
      ext p; simp [C]
    rw [e]
    refine IsClosed.inter ?_ (IsClosed.inter ?_ (isClosed_le continuous_const (by fun_prop)))
    · exact isClosed_iInter fun n => isClosed_iInter fun _ => isClosed_eq (by fun_prop)
        (hF.comp (f := fun p : (ℕ → H) × (ℕ → H) × (ℕ → X) => (p.1 (n + 1), p.2.2 n)) (by fun_prop))
    · exact isClosed_iInter fun n => isClosed_iInter fun _ => isClosed_eq (by fun_prop)
        (hF.comp (f := fun p : (ℕ → H) × (ℕ → H) × (ℕ → X) => (p.2.1 (n + 1), p.2.2 n)) (by fun_prop))
  have some : ∀ k, (C k).Nonempty := by
    intro k
    obtain ⟨v, h, h', hv, far⟩ := no k
    obtain ⟨x0⟩ : Nonempty X := by
      rcases isEmpty_or_nonempty X with e | e
      · obtain ⟨v, h, h', hv, -⟩ := no 1
        match v, hv with
        | x :: _, _ => exact ⟨x⟩
      · exact e
    have hist : ∀ (g : H), ∀ n < k, run F g (v.drop n) = F (run F g (v.drop (n + 1))) (v.getD n x0) := by
      intro g n hn
      have hn' : n < v.length := by omega
      rw [List.drop_eq_getElem_cons hn', List.getD_eq_getElem _ _ hn']; rfl
    exact ⟨(fun n => run F h (v.drop n), fun n => run F h' (v.drop n), fun n => v.getD n x0), hist h, hist h', by simpa using far⟩
  obtain ⟨⟨a, b, s⟩, hp⟩ := IsCompact.nonempty_iInter_of_sequence_nonempty_isCompact_isClosed C
    (fun k p hp => ⟨fun n hn => hp.1 n (by omega), fun n hn => hp.2.1 n (by omega), hp.2.2⟩) some (closed 0).isCompact closed
  have hp := fun k => mem_iInter.1 hp k
  have := forgets s a b (fun n => (hp (n + 1)).1 n (by omega)) (fun n => (hp (n + 1)).2.1 n (by omega))
  have far := (hp 0).2.2
  simp only [this, dist_self] at far
  linarith

/-- Inputs a little moved, up to `k` of them: the memory is a little moved. -/
theorem near_inputs (hF : Continuous fun p : H × X => F p.1 p.2) (k : ℕ) {δ : ℝ} (hδ : 0 < δ) :
    ∃ η > 0, ∀ (r : X → X), (∀ x, dist x (r x) < η) → ∀ (v : List X) (h : H), v.length ≤ k → dist (run F h v) (run F h (v.map r)) < δ := by
  induction k generalizing δ with
  | zero => exact ⟨1, one_pos, fun r _ v h hv => by simpa [List.length_eq_zero_iff.1 (Nat.le_zero.1 hv), run] using hδ⟩
  | succ k ih =>
    obtain ⟨δ', h', u⟩ := Metric.uniformContinuous_iff.1 (CompactSpace.uniformContinuous_of_continuous hF) δ hδ
    obtain ⟨η, h1, n⟩ := ih h'
    refine ⟨min η δ', lt_min h1 h', fun r hr v h hv => ?_⟩
    match v with
    | [] => simpa [run] using hδ
    | x :: v =>
      refine u (a := (run F h v, x)) (b := (run F h (v.map r), r x)) ?_
      rw [Prod.dist_eq]
      exact max_lt (n r (fun x => (hr x).trans_le (min_le_left _ _)) v h (by simpa using hv)) ((hr x).trans_le (min_le_right _ _))

/-- **Every machine that forgets has a finite program, as near as one wants, right for every stream.** `r` reads an input into one of
some letters, `f` and `g` are finite tables: nothing of the network is needed to run them. And if the memory of the network, or the state
of the program, is changed for ANY other, both agree again after `k` inputs. The size of the network does not appear. -/
theorem every_machine_that_forgets (hF : Continuous fun p : H × X => F p.1 p.2) (forgets : Forgets F) {o : H → ℝ} (ho : Continuous o)
    (h0 : H) {ε : ℝ} (hε : 0 < ε) :
    ∃ (A Z : Type v) (_ : Finite A) (_ : Finite Z) (r : X → A) (f : Z → A → Z) (g : Z → A → ℝ) (z0 : Z) (k : ℕ),
      (∀ (w : List X) (x : X), |o (F (w.foldl F h0) x) - g (w.foldl (fun z x => f z (r x)) z0) (r x)| ≤ ε) ∧
      ∀ (h : H) (z : Z) (w : List X) (x : X), k ≤ w.length → |o (F (w.foldl F h) x) - g (w.foldl (fun z x => f z (r x)) z) (r x)| ≤ ε := by
  obtain ⟨δ, hδ, near⟩ := Metric.uniformContinuous_iff.1 (CompactSpace.uniformContinuous_of_continuous (ho.comp hF)) ε hε
  obtain ⟨k, win⟩ := forgets.window hF (half_pos hδ)
  obtain ⟨η, hη, mv⟩ := near_inputs hF k (half_pos hδ)
  obtain ⟨t, -, ht, cover⟩ := finite_cover_balls_of_compact (isCompact_univ (X := X)) (lt_min hη hδ)
  have : ∀ x : X, ∃ y : t, dist x y < min η δ := fun x => by simpa using cover (mem_univ x)
  choose r hr using this
  have rη : ∀ x, dist x ((r x : t) : X) < η := fun x => (hr x).trans_le (min_le_left _ _)
  have : Finite t := ht
  let Z := {l : List t // l.length ≤ k}
  have : Finite Z := (List.finite_length_le t k).to_subtype
  let f : Z → t → Z := fun z y => ⟨(y :: z.1).take k, by simp⟩
  let E : List t → H := fun l => run F h0 (l.map Subtype.val)
  -- the state of the program is the window of the last `k` letters
  have state : ∀ (w : List X) (z : Z), (w.foldl (fun z x => f z (r x)) z).1 = (w.reverse.map r ++ z.1).take k := by
    intro w; induction w with
    | nil => intro z; simp [List.take_of_length_le z.2]
    | cons x w ih =>
      intro z
      simp only [List.foldl_cons, ih, List.reverse_cons, List.map_append, List.map_cons, List.map_nil, List.append_assoc, List.singleton_append, f]
      rw [List.take_append, List.take_append (l₁ := List.map r w.reverse), List.take_take]
      congr 2
      omega
  have full : ∀ (h : H) (v : List X) (rest : List t), k ≤ v.length → dist (run F h v) (E ((v.map r ++ rest).take k)) < δ := by
    intro h v rest hv
    have e : (v.map r ++ rest).take k = (v.take k).map r := by
      rw [List.take_append_of_le_length (by simpa using hv), List.map_take]
    have l : (v.take k).length = k := by simpa using hv
    have a := win (v.take k) (run F h (v.drop k)) h0 l
    have b := mv (fun x => r x) rη (v.take k) h0 l.le
    rw [← run_append, List.take_append_drop] at a
    calc _ ≤ _ := dist_triangle _ (run F h0 (v.take k)) _
      _ < δ / 2 + δ / 2 := by rw [e]; simpa only [E, List.map_map, List.map_take, Function.comp_def] using add_lt_add a b
      _ = δ := add_halves δ
  have last : ∀ (h h' : H) (x : X), dist h h' < δ → |o (F h x) - o (F h' (r x))| ≤ ε := by
    intro h h' x d
    have := near (a := (h, x)) (b := (h', (r x : X))) (by rw [Prod.dist_eq]; exact max_lt d ((hr x).trans_le (min_le_right _ _)))
    exact (by simpa [Real.dist_eq] using this : _ < ε).le
  refine ⟨t, Z, ht, this, r, f, fun z y => o (F (E z.1) y), ⟨[], by simp⟩, k, fun w x => ?_, fun h z w x hw => ?_⟩
  · refine last _ _ x ?_
    rw [foldl_eq_run, state]
    rcases le_total k w.reverse.length with c | c
    · exact full h0 _ _ c
    · rw [List.append_nil, List.take_of_length_le (by simpa using c)]
      simpa only [E, List.map_map, Function.comp_def] using (mv (fun x => r x) rη w.reverse h0 c).trans (half_lt_self hδ)
  · refine last _ _ x ?_
    rw [foldl_eq_run, state]
    exact full h _ _ (by simpa using hw)

omit [MetricSpace H] [CompactSpace H] [MetricSpace X] [CompactSpace X] in
/-- **And only those.** If there are such programs for every `ε` (even with infinitely many states), two memories with the same inputs in
the past cannot be told apart by any future. So the condition is exact, up to what no answer shows. -/
theorem only_those {o : H → ℝ}
    (programs : ∀ ε > 0, ∃ (Z : Type) (f : Z → X → Z) (g : Z → X → ℝ) (z : Z) (k : ℕ), ∀ (h : H) (w : List X) (x : X), k ≤ w.length → |o (F (w.foldl F h) x) - g (w.foldl f z) x| ≤ ε)
    (s : ℕ → X) (a b : ℕ → H) (ha : ∀ n, a n = F (a (n + 1)) (s n)) (hb : ∀ n, b n = F (b (n + 1)) (s n)) (w : List X) (x : X) :
    o (F (w.foldl F (a 0)) x) = o (F (w.foldl F (b 0)) x) := by
  have back : ∀ (a : ℕ → H), (∀ n, a n = F (a (n + 1)) (s n)) → ∀ k, a 0 = ((List.range k).map s).reverse.foldl F (a k) := by
    intro a ha k; induction k with
    | zero => simp
    | succ k ih => rw [ih, ha k, List.range_succ]; simp
  refine eq_of_abs_sub_le_all fun ε hε => ?_
  obtain ⟨Z, f, g, z, k, ok⟩ := programs (ε / 2) (half_pos hε)
  have p := ok (a k) (((List.range k).map s).reverse ++ w) x (by simp)
  have q := ok (b k) (((List.range k).map s).reverse ++ w) x (by simp)
  rw [List.foldl_append, ← back a ha] at p
  rw [List.foldl_append, ← back b hb] at q
  rw [abs_le] at *
  constructor <;> linarith [p.1, p.2, q.1, q.2]

end Forget

section Any

variable {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]

/-- **For a model of any size.** `Ω` is whatever is tested: inputs, and changes inside the model. If it fails in a part `p` or more of the
cases, `N` tests drawn by chance are all right with probability `exp (-p N)` at most. The size of the model does not appear.
Known (it is the rule behind exact binomial limits; for interventions in language models, Asiaee 2026). -/
theorem tests {bad : Set Ω} (hb : MeasurableSet bad) {p : ℝ} (hp : p ≤ μ.real bad) (N : ℕ) :
    (Measure.pi fun _ : Fin N => μ).real {t | ∀ i, t i ∉ bad} ≤ Real.exp (-p * N) := by
  have e : {t : Fin N → Ω | ∀ i, t i ∉ bad} = Set.univ.pi fun _ => badᶜ := by ext; simp
  rw [e, Measure.real, Measure.pi_pi, Finset.prod_const, Finset.card_univ, Fintype.card_fin, ENNReal.toReal_pow]
  change μ.real badᶜ ^ N ≤ _
  rw [probReal_compl_eq_one_sub hb, neg_mul, mul_comm, ← mul_neg, Real.exp_natCast_mul]
  refine pow_le_pow_left₀ (sub_nonneg.2 measureReal_le_one) ?_ N
  linarith [Real.add_one_le_exp (-p)]

/-- **From a proved network to the original one.** `small` was moved until its program could be proved: always within `ε`.
If the program is more than `ε + τ` from the ORIGINAL in a part `p` or more of the cases, then `N` tests that only compare the two
networks all come out within `τ` with probability `exp (-p N)` at most. -/
theorem original_network {original small program : Ω → ℝ} {ε τ p : ℝ} (proved : ∀ c, |small c - program c| ≤ ε)
    (m : Measurable original) (m'' : Measurable program)
    (hp : p ≤ μ.real {c | ε + τ < |original c - program c|}) (N : ℕ) :
    (Measure.pi fun _ : Fin N => μ).real {t | ∀ i, |original (t i) - small (t i)| ≤ τ} ≤ Real.exp (-p * N) := by
  have sub : {t : Fin N → Ω | ∀ i, |original (t i) - small (t i)| ≤ τ} ⊆ {t | ∀ i, t i ∉ {c | ε + τ < |original c - program c|}} := by
    intro t ht i hi
    have a := abs_sub_le (original (t i)) (small (t i)) (program (t i))
    have b : ε + τ < |original (t i) - program (t i)| := hi
    linarith [ht i, proved (t i)]
  exact (measureReal_mono sub).trans
    (tests μ (measurableSet_lt measurable_const (continuous_abs.measurable.comp (m.sub m''))) hp N)

end Any

end Decompile

#print axioms Decompile.every_machine_that_forgets
#print axioms Decompile.only_those
#print axioms Decompile.tests
#print axioms Decompile.original_network

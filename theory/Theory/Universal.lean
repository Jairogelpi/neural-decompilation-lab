import Mathlib.Topology.MetricSpace.Pseudo.Defs
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Theory.Certificates

/-!
# How far a universal answer can go

theory/UNIVERSAL.md. Nothing here is about one kind of network: a network is a state, a step and an output.

* `table_of_a_network_that_forgets`: every network that forgets is, for every length, a finite table, to any tolerance.
* `search_finds_iff`: a search over all programs and all sizes of cells ends exactly when some program can be proved.
* `few_sequences_kill`: a few real sequences refute all the programs of a form at once, whatever their numbers.
* `no_search_from_answers`: from answers to finitely many sequences nothing can be proved about every length.
-/

namespace Certificates

section Table

variable {S X Y C : Type*} [PseudoMetricSpace Y] {step : S → X → S} {out : S → Y} {s₀ : S}

/-- The last `j` things of a list. -/
def last {α : Type*} (j : ℕ) (xs : List α) : List α := xs.drop (xs.length - j)

theorem last_length_le {α : Type*} (j : ℕ) (xs : List α) : (last j xs).length ≤ j := by
  simp only [last, List.length_drop]; omega

/-- The table: it keeps the cells of the last `j` inputs and answers what the network says to their middles. -/
def table (step : S → X → S) (out : S → Y) (s₀ : S) (middle : C → X) (cs : List C) : Y :=
  out (run step s₀ (cs.map middle))

/-- **A network that forgets is a finite table**, for every length.
`forgets`: after the same `j` inputs, two memories that the network can have give answers at most `a` apart.
`smooth`: to move at most `j` inputs inside their cells changes the answer at most `b`. -/
theorem table_of_a_network_that_forgets (cell : X → C) (middle : C → X) {j : ℕ} {a b : ℝ} (ha : 0 ≤ a)
    (forgets : ∀ before xs : List X, xs.length = j →
      dist (out (run step (run step s₀ before) xs)) (out (run step s₀ xs)) ≤ a)
    (smooth : ∀ xs : List X, xs.length ≤ j →
      dist (out (run step s₀ xs)) (out (run step s₀ (xs.map (middle ∘ cell)))) ≤ b) (xs : List X) :
    dist (out (run step s₀ xs)) (table step out s₀ middle (last j (xs.map cell))) ≤ a + b := by
  have same : last j (xs.map cell) = (last j xs).map cell := by simp [last, List.map_drop]
  have second := smooth (last j xs) (last_length_le j xs)
  have first : dist (out (run step s₀ xs)) (out (run step s₀ (last j xs))) ≤ a := by
    by_cases h : j ≤ xs.length
    · have cut : run step s₀ xs = run step (run step s₀ (xs.take (xs.length - j))) (last j xs) := by
        simp only [run, last, ← List.foldl_append, List.take_append_drop]
      rw [cut]
      exact forgets _ _ (by simp only [last, List.length_drop]; omega)
    · have : last j xs = xs := by simp [last, Nat.sub_eq_zero_of_le (Nat.le_of_not_le h)]
      rw [this, dist_self]; exact ha
  rw [same, table, List.map_map]
  exact (dist_triangle _ _ _).trans (add_le_add first second)

end Table

section Search

/-- The tube, as `tube.py` uses it: `T` says which memories go with which past. It is entered after `j`, …, `j + k - 1` inputs, and kept every `k`. Then every past of `j` inputs or more is in it. -/
theorem tube_holds {S X : Type*} {step : S → X → S} {s₀ : S} {T : List X → Set S} {j k : ℕ} (hk : 0 < k)
    (enter : ∀ xs : List X, j ≤ xs.length → xs.length < j + k → run step s₀ xs ∈ T xs)
    (kept : ∀ xs : List X, ∀ s ∈ T xs, ∀ v : List X, v.length = k → run step s v ∈ T (xs ++ v)) :
    ∀ xs : List X, j ≤ xs.length → run step s₀ xs ∈ T xs := by
  suffices h : ∀ n, ∀ xs : List X, xs.length = n → j ≤ n → run step s₀ xs ∈ T xs from fun xs hx => h _ xs rfl hx
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    intro xs hx hj
    by_cases h : n < j + k
    · exact enter xs (by omega) (by omega)
    · have before := ih (n - k) (by omega) (xs.take (n - k)) (by rw [List.length_take]; omega) (by omega)
      have next := kept _ _ before (xs.drop (n - k)) (by rw [List.length_drop]; omega)
      rwa [List.take_append_drop, show run step (run step s₀ (xs.take (n - k))) (xs.drop (n - k)) = run step s₀ xs by
        simp only [run, ← List.foldl_append, List.take_append_drop]] at next

/-- Network, table, program: a tube near a table, and a table near a program, give a program near the network, for every length. Only the first distance needs the network. -/
theorem links {S X Y : Type*} [PseudoMetricSpace Y] {step : S → X → S} {out : S → Y} {s₀ : S} {T : List X → Set S} {j k : ℕ} {a b : ℝ} {tab : List X → Y} {prog : List X → Y} (hk : 0 < k)
    (enter : ∀ xs : List X, j ≤ xs.length → xs.length < j + k → run step s₀ xs ∈ T xs)
    (kept : ∀ xs : List X, ∀ s ∈ T xs, ∀ v : List X, v.length = k → run step s v ∈ T (xs ++ v))
    (first : ∀ xs : List X, ∀ s ∈ T xs, dist (out s) (tab (last j xs)) ≤ a)
    (second : ∀ xs : List X, j ≤ xs.length → dist (tab (last j xs)) (prog xs) ≤ b) :
    ∀ xs : List X, j ≤ xs.length → dist (out (run step s₀ xs)) (prog xs) ≤ a + b := fun xs hx =>
  (dist_triangle _ _ _).trans (add_le_add (first xs _ (tube_holds hk enter kept xs hx)) (second xs hx))

/-- **The search over everything.** `proves p m`: the check of program `p` with cells of level `m` says yes. If a yes is always right,
and every program with room gets a yes at some level, the search over all the pairs ends when there is a program with room, and what it gives is right. -/
theorem search_finds {proves : ℕ → ℕ → Prop} {right room : ℕ → Prop} [∀ p m, Decidable (proves p m)]
    (sound : ∀ p m, proves p m → right p) (complete : ∀ p, room p → ∃ m, proves p m) (some_room : ∃ p, room p) :
    ∃ n : ℕ, proves n.unpair.1 n.unpair.2 ∧ right n.unpair.1 ∧ ∀ k < n, ¬ proves k.unpair.1 k.unpair.2 := by
  have h : ∃ n : ℕ, proves n.unpair.1 n.unpair.2 := by
    obtain ⟨p, hp⟩ := some_room
    obtain ⟨m, hm⟩ := complete p hp
    exact ⟨Nat.pair p m, by simpa using hm⟩
  exact ⟨Nat.find h, Nat.find_spec h, sound _ _ (Nat.find_spec h), fun k hk => Nat.find_min h hk⟩

/-- It ends exactly when some program can be proved. -/
theorem search_finds_iff {proves : ℕ → ℕ → Prop} :
    (∃ n : ℕ, proves n.unpair.1 n.unpair.2) ↔ ∃ p m, proves p m :=
  ⟨fun ⟨n, h⟩ => ⟨_, _, h⟩, fun ⟨p, m, h⟩ => ⟨Nat.pair p m, by simpa using h⟩⟩

end Search

section Lower

/-- **A few real sequences refute a whole form of programs.** The answers of the network to the sequences `i` are `y i`, and a program of this form
answers `∑ c t * f t i`, with any numbers `c`. If weights `w` cancel every term and see the network by more than `ε * ∑ |w|`, no numbers are good. -/
theorem few_sequences_kill {I T : Type*} [Fintype I] [Fintype T] (f : T → I → ℝ) (y w : I → ℝ) {ε : ℝ}
    (cancel : ∀ t, ∑ i, w i * f t i = 0) (sees : ε * ∑ i, |w i| < ∑ i, w i * y i) (c : T → ℝ) :
    ∃ i, ε < |y i - ∑ t, c t * f t i| := by
  by_contra h
  push Not at h
  have zero : ∑ i, w i * ∑ t, c t * f t i = 0 := by
    simp_rw [Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_eq_zero fun t _ => ?_
    have : ∑ i, w i * (c t * f t i) = c t * ∑ i, w i * f t i := by
      rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring
    rw [this, cancel, mul_zero]
  have : ∑ i, w i * y i ≤ ε * ∑ i, |w i| := by
    calc ∑ i, w i * y i = ∑ i, w i * (y i - ∑ t, c t * f t i) := by
          simp_rw [mul_sub]; rw [Finset.sum_sub_distrib, zero, sub_zero]
      _ ≤ ∑ i, |w i| * ε := Finset.sum_le_sum fun i _ =>
          (le_abs_self _).trans (by rw [abs_mul]; exact mul_le_mul_of_nonneg_left (h i) (abs_nonneg _))
      _ = ε * ∑ i, |w i| := by rw [← Finset.sum_mul, mul_comm]
  linarith

end Lower

section Blind

/-- **Answers alone never prove.** For any finite set of sequences there are two systems that answer the same to all of them and not to a longer one. -/
theorem no_search_from_answers {X : Type*} [Inhabited X] (asked : Finset (List X)) (y : ℝ) :
    ∃ (g : List X → ℝ) (xs : List X), (∀ q ∈ asked, g q = 0) ∧ g xs = y := by
  classical
  obtain ⟨N, hN⟩ : ∃ N, ∀ q ∈ asked, q.length < N :=
    ⟨asked.sup List.length + 1, fun q hq => Nat.lt_succ_of_le (Finset.le_sup (f := List.length) hq)⟩
  refine ⟨fun q => if q.length < N then 0 else y, List.replicate N default, fun q hq => by simp [hN q hq], ?_⟩
  simp

end Blind

end Certificates

#print axioms Certificates.table_of_a_network_that_forgets
#print axioms Certificates.search_finds
#print axioms Certificates.few_sequences_kill
#print axioms Certificates.no_search_from_answers
#print axioms Certificates.tube_holds
#print axioms Certificates.links

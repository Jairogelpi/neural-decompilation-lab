import Theory.Glass
import Theory.Exact
import Mathlib.Topology.ContinuousMap.StoneWeierstrass

/-!
# Glass networks lose nothing

`loses_nothing`: take **any** continuous machine that reads one number at each step, has a closed bounded memory, and whose
past inputs decide its answers (`Exact.lean` says how wide that is). For every `ε` there is a glass network that gives its answers within `ε`, for every
stream of every length, once `k` inputs have come, whatever the memory of the machine was at the beginning. So to ask for this form costs size, not power.

The proof: units that keep the last inputs, units that multiply two others, and Stone-Weierstrass. It does not say that the network is small, nor that
training finds it.
-/

open Set

namespace Glass

def none : ℕ → ℕ → Option ℝ := fun _ _ => Option.none
/-- A network with these units, and no gates. -/
def plain (U : Array Piece) : Net := ⟨0, U, #[], 0⟩

theorem patch_none (t : ℕ) (z : ℕ → ℝ) : patch (none t) z = z := rfl

/-- The same units below `n` say the same below `n`. -/
theorem new_same {N M : Net} {n : ℕ} (r : N.ρ = M.ρ) (h : ∀ i < n, N.piece i = M.piece i) (x : ℝ) {old old' : ℕ → ℝ} (o : ∀ i < n, old i = old' i) :
    ∀ i < n, N.new x old i = M.new x old' i := by
  intro i
  induction i using Nat.strong_induction_on with
  | _ i before =>
    intro hi
    rw [Net.new_eq, Net.new_eq, h i hi, r, o i hi]
    congr 1; funext j; unfold Net.val; split_ifs with a b c
    · rfl
    · exact before _ b (by omega)
    · exact o _ (by omega)
    · rfl

theorem mem_same {N M : Net} {n : ℕ} (r : N.ρ = M.ρ) (h : ∀ i < n, N.piece i = M.piece i) (x : ℕ → ℝ) (t : ℕ) : ∀ i < n, N.mem x none t i = M.mem x none t i := by
  induction t with
  | zero => intro i _; rfl
  | succ t ih => exact new_same r h (x t) ih

/-- A unit without a gate says its second quadratic. -/
theorem next_plain (u : Piece) (val : ℕ → ℝ) (z : ℝ) : u.next 0 val z = clip (u.b.at (u.wp * val u.p) (u.wq * val u.q)) := by simp [Piece.next]

theorem clip_id {v : ℝ} (h : |v| ≤ 1) : clip v = v := by
  have := abs_le.1 h; simp [clip, this.1, this.2]

def Ext (U V : Array Piece) : Prop := U.size ≤ V.size ∧ ∀ i < U.size, V.getD i default = U.getD i default
theorem Ext.refl (U : Array Piece) : Ext U U := ⟨le_rfl, fun _ _ => rfl⟩
theorem Ext.trans {U V W : Array Piece} (a : Ext U V) (b : Ext V W) : Ext U W := ⟨a.1.trans b.1, fun i hi => (b.2 i (hi.trans_le a.1)).trans (a.2 i hi)⟩
theorem ext_push (U : Array Piece) (u : Piece) : Ext U (U.push u) := ⟨by simp, fun i hi => by
  have : i < U.size + 1 := by omega
  simp [Array.getD, hi, this, Array.getElem_push]⟩
theorem push_last (U : Array Piece) (u : Piece) : (U.push u).getD U.size default = u := by simp [Array.getD]
theorem Ext.mem {U V : Array Piece} (e : Ext U V) (x : ℕ → ℝ) (t i : ℕ) (hi : i < U.size) : (plain V).mem x none t i = (plain U).mem x none t i :=
  mem_same (N := plain V) (M := plain U) (n := U.size) rfl (fun j hj => e.2 j hj) x t i hi

variable {k : ℕ}

abbrev Win (k : ℕ) := Fin (k + 1) → Icc (-1 : ℝ) 1
/-- The last inputs, the newest first. -/
def win (x : ℕ → Icc (-1 : ℝ) 1) (t : ℕ) : Win k := fun j => x (t - j)
def real (x : ℕ → Icc (-1 : ℝ) 1) : ℕ → ℝ := fun t => x t

/-- Unit `i` says `f` of the last inputs. -/
def Says (U : Array Piece) (i : ℕ) (f : Win k → ℝ) : Prop := i < U.size ∧ ∀ x t, k ≤ t → (plain U).mem (real x) none (t + 1) i = f (win x t)

theorem Says.ext {U V : Array Piece} {i : ℕ} {f : Win k → ℝ} (s : Says U i f) (e : Ext U V) : Says V i f :=
  ⟨s.1.trans_le e.1, fun x t h => (e.mem _ _ _ s.1).trans (s.2 x t h)⟩

/-! ### Units that keep the last inputs -/

def zero6 : Quad := ⟨0, 0, 0, 0, 0, 0⟩
def delay (j : ℕ) : Piece := ⟨2 * j, 0, 1, 0, zero6, ⟨0, 1, 0, 0, 0, 0⟩⟩
def line (k : ℕ) : Array Piece := Array.ofFn fun j : Fin (k + 1) => delay j

theorem line_says (x : ℕ → Icc (-1 : ℝ) 1) (j : ℕ) (hj : j < k + 1) : ∀ t, j ≤ t → (plain (line k)).mem (real x) none (t + 1) j = x (t - j) := by
  have pc : ∀ j < k + 1, (plain (line k)).piece j = delay j := fun j hj => by simp [plain, Net.piece, line, Array.getD, hj]
  have step : ∀ j < k + 1, ∀ t, (plain (line k)).mem (real x) none (t + 1) j = clip ((plain (line k)).val (x t) ((plain (line k)).mem (real x) none t) j (2 * j)) := fun j hj t => by
    simp only [Net.mem, patch_none]
    rw [Net.new_eq, pc j hj]
    simp only [plain, next_plain, delay, Quad.at, real]; congr 1; push_cast; ring
  have ab : ∀ t : ℕ, |(x t : ℝ)| ≤ 1 := fun t => abs_le.2 (x t).2
  induction j with
  | zero => intro t _; rw [step 0 hj]; simp [Net.val, clip_id (ab t)]
  | succ j ih =>
    intro t ht
    obtain ⟨t, rfl⟩ : ∃ s, t = s + 1 := ⟨t - 1, by omega⟩
    rw [step (j + 1) hj]
    have v : (plain (line k)).val (x (t + 1)) ((plain (line k)).mem (real x) none (t + 1)) (j + 1) (2 * (j + 1)) = x (t - j) := by
      have e1 : (2 * (j + 1) - 1) / 2 = j := by omega
      have e2 : ¬ (2 * (j + 1)) % 2 = 1 := by omega
      have e3 : ¬ 2 * (j + 1) = 0 := by omega
      simp only [Net.val, e1, e2, e3, ite_false, Nat.lt_succ_self, ite_true]
      exact ih (by omega) t (by omega)
    rw [v, clip_id (ab _)]; congr 2; omega

/-! ### Products -/

def one : Piece := ⟨0, 0, 0, 0, zero6, ⟨1, 0, 0, 0, 0, 0⟩⟩
def times (i j : ℕ) : Piece := ⟨2 * i + 1, 2 * j + 1, 1, 1, zero6, ⟨0, 0, 0, 1, 0, 0⟩⟩

theorem push_step (U : Array Piece) (u : Piece) (x : ℕ → ℝ) (t : ℕ) : (plain (U.push u)).mem x none (t + 1) U.size
    = clip (u.b.at (u.wp * (plain (U.push u)).val (x t) ((plain (U.push u)).mem x none t) U.size u.p) (u.wq * (plain (U.push u)).val (x t) ((plain (U.push u)).mem x none t) U.size u.q)) := by
  have pc : (plain (U.push u)).piece U.size = u := push_last U u
  simp only [Net.mem, patch_none]
  rw [Net.new_eq, pc]; exact next_plain _ _ _

/-- What can be said by one unit, in some larger network. -/
def Unit1 (f : Win k → ℝ) : Prop := (∀ w, |f w| ≤ 1) ∧ ∀ U, Ext (line k) U → ∃ V i, Ext U V ∧ Says V i f

theorem unit_one : Unit1 (k := k) fun _ => 1 := by
  refine ⟨fun _ => by simp, fun U _ => ⟨U.push one, U.size, ext_push _ _, by simp, fun x t _ => ?_⟩⟩
  rw [push_step]; simp [one, Quad.at, clip]

theorem unit_input (j : Fin (k + 1)) : Unit1 (k := k) fun w => (w j : ℝ) := by
  refine ⟨fun w => abs_le.2 (w j).2, fun U e => ⟨U, j, Ext.refl U, ?_⟩⟩
  exact Says.ext (U := line k) ⟨by simp only [line, Array.size_ofFn]; exact j.2, fun x t h => line_says x j j.2 t (by omega)⟩ e

theorem unit_mul {f g : Win k → ℝ} (hf : Unit1 f) (hg : Unit1 g) : Unit1 fun w => f w * g w := by
  refine ⟨fun w => one_mul_le (hf.1 w) (hg.1 w), fun U e => ?_⟩
  obtain ⟨V, i, e1, s1⟩ := hf.2 U e
  obtain ⟨W, j, e2, s2⟩ := hg.2 V (e.trans e1)
  have s1 := s1.ext e2
  refine ⟨W.push (times i j), W.size, (e1.trans e2).trans (ext_push _ _), by simp, fun x t h => ?_⟩
  have rd : ∀ l < W.size, (plain (W.push (times i j))).val (real x t) ((plain (W.push (times i j))).mem (real x) none t) W.size (2 * l + 1) = (plain W).mem (real x) none (t + 1) l := fun l hl => by
    have a1 : (2 * l + 1 - 1) / 2 = l := by omega
    have a2 : (2 * l + 1) % 2 = 1 := by omega
    have a3 : ¬ 2 * l + 1 = 0 := by omega
    simp only [Net.val, a1, a2, a3, ite_false, ite_true, hl]
    exact (ext_push W (times i j)).mem (real x) (t + 1) l hl
  rw [push_step]
  simp only [times] at rd ⊢
  rw [rd i s1.1, rd j s2.1, s1.2 x t h, s2.2 x t h]
  have := clip_id (one_mul_le (hf.1 (win x t)) (hg.1 (win x t)))
  simpa [Quad.at] using this

/-! ### Sums -/

/-- What an answer can say, as near as one wants. -/
def Near1 (f : C(Win k, ℝ)) : Prop := ∀ U, Ext (line k) U → ∀ ε > 0, ∃ V, Ext U V ∧ ∃ c : ℕ → ℚ, ∀ x t, k ≤ t →
  |(∑ i ∈ Finset.range V.size, (c i : ℝ) * (plain V).mem (real x) none (t + 1) i) - f (win x t)| ≤ ε

theorem near_unit {f : C(Win k, ℝ)} (h : Unit1 (k := k) f) : Near1 f := by
  intro U e ε pos
  obtain ⟨V, i, e1, s⟩ := h.2 U e
  refine ⟨V, e1, fun j => if j = i then 1 else 0, fun x t ht => ?_⟩
  have : (∑ j ∈ Finset.range V.size, (((if j = i then 1 else 0 : ℚ)) : ℝ) * (plain V).mem (real x) none (t + 1) j) = f (win x t) := by
    rw [Finset.sum_eq_single i]
    · simp [s.2 x t ht]
    · intro j _ hj; simp [hj]
    · intro hi; exact absurd (Finset.mem_range.2 s.1) hi
  rw [this]; simpa using pos.le

theorem near_zero : Near1 (0 : C(Win k, ℝ)) := fun U _ ε pos => ⟨U, Ext.refl U, fun _ => 0, fun x t _ => by simpa using pos.le⟩

theorem near_add {f g : C(Win k, ℝ)} (hf : Near1 f) (hg : Near1 g) : Near1 (f + g) := by
  intro U e ε pos
  obtain ⟨V, e1, c, h1⟩ := hf U e (ε / 2) (by positivity)
  obtain ⟨W, e2, d, h2⟩ := hg V (e.trans e1) (ε / 2) (by positivity)
  refine ⟨W, e1.trans e2, fun i => (if i < V.size then c i else 0) + d i, fun x t ht => ?_⟩
  have s : (∑ i ∈ Finset.range W.size, (((if i < V.size then c i else 0 : ℚ)) : ℝ) * (plain W).mem (real x) none (t + 1) i)
      = ∑ i ∈ Finset.range V.size, (c i : ℝ) * (plain V).mem (real x) none (t + 1) i := by
    rw [← Finset.sum_subset (Finset.range_mono e2.1)]
    · refine Finset.sum_congr rfl fun i hi => ?_
      have hi := Finset.mem_range.1 hi
      rw [if_pos hi, e2.mem _ _ _ hi]
    · intro i _ hi; rw [if_neg (by simpa using hi)]; simp
  have a := h1 x t ht
  have b := h2 x t ht
  rw [← s] at a
  have e3 : (∑ i ∈ Finset.range W.size, (((if i < V.size then c i else 0) + d i : ℚ) : ℝ) * (plain W).mem (real x) none (t + 1) i) - (f + g) (win x t)
      = ((∑ i ∈ Finset.range W.size, (((if i < V.size then c i else 0 : ℚ)) : ℝ) * (plain W).mem (real x) none (t + 1) i) - f (win x t))
        + ((∑ i ∈ Finset.range W.size, (d i : ℝ) * (plain W).mem (real x) none (t + 1) i) - g (win x t)) := by
    have : ∀ i, (((if i < V.size then c i else 0) + d i : ℚ) : ℝ) * (plain W).mem (real x) none (t + 1) i
        = ((if i < V.size then c i else 0 : ℚ) : ℝ) * (plain W).mem (real x) none (t + 1) i + (d i : ℝ) * (plain W).mem (real x) none (t + 1) i := fun i => by
      rw [Rat.cast_add]; ring
    simp only [this, Finset.sum_add_distrib, ContinuousMap.add_apply]; ring
  rw [e3]; exact (abs_add_le _ _).trans (by linarith)

theorem near_smul (r : ℝ) {f : C(Win k, ℝ)} (hf : Near1 f) : Near1 (r • f) := by
  intro U e ε pos
  obtain ⟨q, q1, q2⟩ := exists_rat_btwn (show r < r + ε / (2 * (‖f‖ + 1)) by have := norm_nonneg f; linarith [show 0 < ε / (2 * (‖f‖ + 1)) by positivity])
  obtain ⟨V, e1, c, h⟩ := hf U e (ε / (2 * (|(q : ℝ)| + 1))) (by positivity)
  refine ⟨V, e1, fun i => q * c i, fun x t ht => ?_⟩
  have a := h x t ht
  have n := f.norm_coe_le_norm (win x t)
  rw [Real.norm_eq_abs] at n
  have e3 : (∑ i ∈ Finset.range V.size, ((q * c i : ℚ) : ℝ) * (plain V).mem (real x) none (t + 1) i) - (r • f) (win x t)
      = q * ((∑ i ∈ Finset.range V.size, (c i : ℝ) * (plain V).mem (real x) none (t + 1) i) - f (win x t)) + (q - r) * f (win x t) := by
    simp only [Rat.cast_mul, mul_assoc, ← Finset.mul_sum, ContinuousMap.smul_apply, smul_eq_mul]; ring
  have b1 : |(q : ℝ)| * (ε / (2 * (|(q : ℝ)| + 1))) ≤ ε / 2 := by
    rw [← mul_div_assoc, div_le_div_iff₀ (by positivity) (by positivity)]; nlinarith [abs_nonneg (q : ℝ)]
  have b2 : ε / (2 * (‖f‖ + 1)) * ‖f‖ ≤ ε / 2 := by
    rw [div_mul_eq_mul_div, div_le_div_iff₀ (by positivity) (by positivity)]; nlinarith [norm_nonneg f]
  rw [e3]
  refine (abs_add_le _ _).trans ?_
  rw [abs_mul, abs_mul, abs_of_pos (by linarith : (0 : ℝ) < q - r)]
  have c1 := mul_le_mul_of_nonneg_left a (abs_nonneg (q : ℝ))
  have c2 : (q - r) * |f (win x t)| ≤ ε / (2 * (‖f‖ + 1)) * ‖f‖ := mul_le_mul (by linarith) n (abs_nonneg _) (by positivity)
  linarith

/-! ### Every continuous function of the last inputs -/

def coord (j : Fin (k + 1)) : C(Win k, ℝ) := ⟨fun w => (w j : ℝ), by fun_prop⟩

theorem near_all (f : C(Win k, ℝ)) : Near1 f := by
  set A : Subalgebra ℝ C(Win k, ℝ) := Algebra.adjoin ℝ (Set.range coord) with hA
  have sep : A.SeparatesPoints := by
    intro v w ne
    obtain ⟨j, hj⟩ := Function.ne_iff.1 ne
    exact ⟨coord j, ⟨coord j, Algebra.subset_adjoin ⟨j, rfl⟩, rfl⟩, fun h => hj (Subtype.ext h)⟩
  have inA : ∀ g ∈ A, Near1 g := by
    intro g hg'
    have hg : g ∈ Submodule.span ℝ (Submonoid.closure (Set.range (coord (k := k))) : Set C(Win k, ℝ)) := by
      rw [← Algebra.adjoin_eq_span]; exact hg'
    clear * - hg
    induction hg using Submodule.span_induction with
    | mem m hm =>
      refine near_unit ?_
      induction hm using Submonoid.closure_induction with
      | mem c hc => obtain ⟨j, rfl⟩ := hc; exact unit_input j
      | one => exact unit_one
      | mul a b _ _ ha hb => exact unit_mul ha hb
    | zero => exact near_zero
    | add a b _ _ ha hb => exact near_add ha hb
    | smul r a _ ha => exact near_smul r ha
  intro U e ε pos
  obtain ⟨g, hg⟩ := ContinuousMap.exists_mem_subalgebra_near_continuousMap_of_separatesPoints A sep f (ε / 2) (by positivity)
  obtain ⟨V, e1, c, h⟩ := inA g g.2 U e (ε / 2) (by positivity)
  refine ⟨V, e1, c, fun x t ht => ?_⟩
  have a := h x t ht
  have b := ((g : C(Win k, ℝ)) - f).norm_coe_le_norm (win x t)
  rw [Real.norm_eq_abs, ContinuousMap.sub_apply] at b
  have := abs_sub_le (∑ i ∈ Finset.range V.size, (c i : ℝ) * (plain V).mem (real x) none (t + 1) i) ((g : C(Win k, ℝ)) (win x t)) (f (win x t))
  linarith

/-! ### Every machine whose past decides its answers -/

variable {H : Type*} [MetricSpace H] [CompactSpace H]

/-- The memory of any machine after `t` inputs. -/
def hist (F : H → Icc (-1 : ℝ) 1 → H) (h : H) (x : ℕ → Icc (-1 : ℝ) 1) : ℕ → H
  | 0 => h
  | t + 1 => F (hist F h x t) (x t)

omit [MetricSpace H] [CompactSpace H] in
theorem hist_run (F : H → Icc (-1 : ℝ) 1 → H) (h : H) (x : ℕ → Icc (-1 : ℝ) 1) (t k : ℕ) (hk : k ≤ t) :
    hist F h x t = Decompile.run F (hist F h x (t - k)) ((List.range k).map fun j => x (t - 1 - j)) := by
  induction k with
  | zero => simp [Decompile.run]
  | succ k ih =>
    rw [ih (by omega), List.range_succ, List.map_append, Decompile.run_append]
    congr 1
    have e : t - k = (t - (k + 1)) + 1 := by omega
    rw [e]; simp only [hist, Decompile.run, List.map_cons, List.map_nil, List.foldr_cons, List.foldr_nil]
    congr 2; omega

theorem run_cont {F : H → Icc (-1 : ℝ) 1 → H} (hF : Continuous fun p : H × Icc (-1 : ℝ) 1 => F p.1 p.2) (h : H) (l : List (Fin (k + 1))) :
    Continuous fun w : Win k => Decompile.run F h (l.map w) := by
  induction l with
  | nil => exact continuous_const
  | cons j l ih => exact hF.comp (ih.prodMk (continuous_apply j))

/-- **Every machine whose past inputs decide its answers has a glass network as near as one wants**, for every stream of every length, after `k` inputs, whatever
its memory was. -/
theorem loses_nothing {F : H → Icc (-1 : ℝ) 1 → H} (hF : Continuous fun p : H × Icc (-1 : ℝ) 1 => F p.1 p.2) {o : H → ℝ} (ho : Continuous o)
    (dec : Decompile.Decided F o) {ε : ℝ} (pos : 0 < ε) :
    ∃ (N : Net) (k : ℕ), ∀ (x : ℕ → Icc (-1 : ℝ) 1) (h : H) (t : ℕ), k ≤ t → |o (hist F h x (t + 1)) - N.answer (N.mem (fun t => x t) none (t + 1))| ≤ ε := by
  rcases isEmpty_or_nonempty H with no | ⟨⟨h1⟩⟩
  · exact ⟨plain #[], 0, fun _ h => (no.false h).elim⟩
  obtain ⟨k, hk⟩ := dec.window hF ho (half_pos pos)
  set l : List (Fin (k + 1)) := (List.finRange k).map Fin.succ with hl
  let f : C(Win k, ℝ) := ⟨fun w => o (F (Decompile.run F h1 (l.map w)) (w 0)), ho.comp (hF.comp ((run_cont hF h1 l).prodMk (continuous_apply 0)))⟩
  obtain ⟨V, _, c, hV⟩ := near_all f (line k) (Ext.refl _) (ε / 2) (by positivity)
  refine ⟨⟨0, V, Array.ofFn fun i : Fin V.size => c i, 0⟩, k, fun x h t ht => ?_⟩
  have a := hV x t ht
  have an : (⟨0, V, Array.ofFn fun i : Fin V.size => c i, 0⟩ : Net).answer ((⟨0, V, Array.ofFn fun i : Fin V.size => c i, 0⟩ : Net).mem (fun t => x t) none (t + 1))
      = ∑ i ∈ Finset.range V.size, (c i : ℝ) * (plain V).mem (real x) none (t + 1) i := by
    simp only [Net.answer, Rat.cast_zero, add_zero]
    refine Finset.sum_congr rfl fun i hi => ?_
    have hi := Finset.mem_range.1 hi
    have m := mem_same (N := ⟨0, V, Array.ofFn fun i : Fin V.size => c i, 0⟩) (M := plain V) (n := V.size) rfl (fun _ _ => rfl) (real x) (t + 1) i hi
    rw [show (fun t => (x t : ℝ)) = real x from rfl, m]
    simp [Array.getD, hi]
  have lw : l.map (win x t) = (List.range k).map fun j => x (t - 1 - j) := by
    rw [hl, List.map_map]
    refine List.ext_getElem (by simp) fun i h1 h2 => ?_
    simp only [List.getElem_map, List.getElem_finRange, List.getElem_range, Function.comp, win, Fin.val_succ]
    congr 1; simp; omega
  have b := hk (l.map (win x t)) (hist F h x (t - k)) h1 (x t) (by simp [hl])
  have hh : hist F h x (t + 1) = F (Decompile.run F (hist F h x (t - k)) (l.map (win x t))) (x t) := by
    rw [lw, ← hist_run F h x t k ht]; rfl
  have fe : f (win x t) = o (F (Decompile.run F h1 (l.map (win x t))) (x t)) := by simp [f, win]
  rw [an, hh]
  rw [fe] at a
  rw [abs_sub_comm] at a
  have := abs_sub_le (o (F (Decompile.run F (hist F h x (t - k)) (l.map (win x t))) (x t))) (o (F (Decompile.run F h1 (l.map (win x t))) (x t)))
    (∑ i ∈ Finset.range V.size, (c i : ℝ) * (plain V).mem (real x) none (t + 1) i)
  linarith

end Glass

#print axioms Glass.loses_nothing

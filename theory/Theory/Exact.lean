import Theory.General

/-!
# Exactly which machines

`General.lean` says: every machine that forgets has a finite program, and only those, up to what no answer shows. Here the gap is closed, in two ways.

* `exactly_those`: there is a finite program for every `ε`, right again after `k` inputs whatever the memory was, **if and only if** the inputs of the
  past decide the answers.
* `graph_iff_forgets`: the method of `Ball.lean` (a finite graph of classes of recent inputs, each with a small set of memories, that closes) can
  work as finely as one wants **if and only if** the inputs of the past decide the memory.

Any continuous machine with a closed bounded memory and closed bounded inputs: the size and the kind of the network do not appear.
-/

open Set Filter Topology

namespace Decompile

universe v

variable {H : Type*} {X : Type v}

/-- Two histories without beginning, with the same inputs, give the same answer to the next input. -/
def Decided (F : H → X → H) (o : H → ℝ) : Prop :=
  ∀ (s : ℕ → X) (a b : ℕ → H), (∀ n, a n = F (a (n + 1)) (s n)) → (∀ n, b n = F (b (n + 1)) (s n)) → ∀ x, o (F (a 0) x) = o (F (b 0) x)

/-- A finite program within `ε`: from its start for every stream, and from any state and any memory after `k` inputs. -/
def HasProgram (F : H → X → H) (o : H → ℝ) (h0 : H) (ε : ℝ) : Prop :=
  ∃ (A Z : Type v) (_ : Finite A) (_ : Finite Z) (r : X → A) (f : Z → A → Z) (g : Z → A → ℝ) (z0 : Z) (k : ℕ),
    (∀ (w : List X) (x : X), |o (F (w.foldl F h0) x) - g (w.foldl (fun z x => f z (r x)) z0) (r x)| ≤ ε) ∧
    ∀ (h : H) (z : Z) (w : List X) (x : X), k ≤ w.length → |o (F (w.foldl F h) x) - g (w.foldl (fun z x => f z (r x)) z) (r x)| ≤ ε

/-- The memory of a history, from the memory `k` inputs before. -/
theorem back {F : H → X → H} {s : ℕ → X} {a : ℕ → H} (ha : ∀ n, a n = F (a (n + 1)) (s n)) (k : ℕ) : a 0 = run F (a k) ((List.range k).map s) := by
  induction k with
  | zero => simp [run]
  | succ k ih => rw [ih, ha k, List.range_succ, List.map_append, run_append]; simp [run]

variable [MetricSpace H] [CompactSpace H] [MetricSpace X] [CompactSpace X] {F : H → X → H}

/-- If the past decides the answers, `k` inputs decide them within `δ`, for every memory and every input. -/
theorem Decided.window (hF : Continuous fun p : H × X => F p.1 p.2) {o : H → ℝ} (ho : Continuous o) (dec : Decided F o) {δ : ℝ} (hδ : 0 < δ) :
    ∃ k, ∀ (v : List X) (h h' : H) (x : X), v.length = k → |o (F (run F h v) x) - o (F (run F h' v) x)| < δ := by
  by_contra! no
  let C : ℕ → Set (((ℕ → H) × (ℕ → H)) × (ℕ → X) × X) := fun k =>
    {p | (∀ n < k, p.1.1 n = F (p.1.1 (n + 1)) (p.2.1 n)) ∧ (∀ n < k, p.1.2 n = F (p.1.2 (n + 1)) (p.2.1 n)) ∧ δ ≤ |o (F (p.1.1 0) p.2.2) - o (F (p.1.2 0) p.2.2)|}
  have c1 : Continuous fun p : ((ℕ → H) × (ℕ → H)) × (ℕ → X) × X => o (F (p.1.1 0) p.2.2) :=
    ho.comp (hF.comp (f := fun p : ((ℕ → H) × (ℕ → H)) × (ℕ → X) × X => (p.1.1 0, p.2.2)) (by fun_prop))
  have c2 : Continuous fun p : ((ℕ → H) × (ℕ → H)) × (ℕ → X) × X => o (F (p.1.2 0) p.2.2) :=
    ho.comp (hF.comp (f := fun p : ((ℕ → H) × (ℕ → H)) × (ℕ → X) × X => (p.1.2 0, p.2.2)) (by fun_prop))
  have closed : ∀ k, IsClosed (C k) := by
    intro k
    have e : C k = (⋂ n, ⋂ (_ : n < k), {p | p.1.1 n = F (p.1.1 (n + 1)) (p.2.1 n)}) ∩
        ((⋂ n, ⋂ (_ : n < k), {p | p.1.2 n = F (p.1.2 (n + 1)) (p.2.1 n)}) ∩ {p | δ ≤ |o (F (p.1.1 0) p.2.2) - o (F (p.1.2 0) p.2.2)|}) := by
      ext p; simp [C]
    rw [e]
    refine IsClosed.inter ?_ (IsClosed.inter ?_ (isClosed_le continuous_const (c1.sub c2).abs))
    · exact isClosed_iInter fun n => isClosed_iInter fun _ => isClosed_eq (by fun_prop)
        (hF.comp (f := fun p : ((ℕ → H) × (ℕ → H)) × (ℕ → X) × X => (p.1.1 (n + 1), p.2.1 n)) (by fun_prop))
    · exact isClosed_iInter fun n => isClosed_iInter fun _ => isClosed_eq (by fun_prop)
        (hF.comp (f := fun p : ((ℕ → H) × (ℕ → H)) × (ℕ → X) × X => (p.1.2 (n + 1), p.2.1 n)) (by fun_prop))
  have some : ∀ k, (C k).Nonempty := by
    intro k
    obtain ⟨v, h, h', x, hv, far⟩ := no k
    have hist : ∀ (g : H), ∀ n < k, run F g (v.drop n) = F (run F g (v.drop (n + 1))) (v.getD n x) := by
      intro g n hn
      have hn' : n < v.length := by omega
      rw [List.drop_eq_getElem_cons hn', List.getD_eq_getElem _ _ hn']; rfl
    exact ⟨((fun n => run F h (v.drop n), fun n => run F h' (v.drop n)), fun n => v.getD n x, x), hist h, hist h', by simpa using far⟩
  obtain ⟨⟨⟨a, b⟩, s, x⟩, hp⟩ := IsCompact.nonempty_iInter_of_sequence_nonempty_isCompact_isClosed C
    (fun k p hp => ⟨fun n hn => hp.1 n (by omega), fun n hn => hp.2.1 n (by omega), hp.2.2⟩) some (closed 0).isCompact closed
  have hp := fun k => mem_iInter.1 hp k
  have same := dec s a b (fun n => (hp (n + 1)).1 n (by omega)) (fun n => (hp (n + 1)).2.1 n (by omega)) x
  have far := (hp 0).2.2
  simp only [same, sub_self, abs_zero] at far
  linarith

/-- **Exactly those.** A machine has a finite program for every `ε`, right for every stream and right again after a change of its memory for any other,
if and only if the inputs of the past decide its answers. Nothing else is asked: not its size, not how it was trained, not that its memory is short. -/
theorem exactly_those (hF : Continuous fun p : H × X => F p.1 p.2) {o : H → ℝ} (ho : Continuous o) (h0 : H) :
    (∀ ε > 0, HasProgram F o h0 ε) ↔ Decided F o := by
  constructor
  · intro programs s a b ha hb x
    refine eq_of_abs_sub_le_all fun ε hε => ?_
    obtain ⟨A, Z, _, _, r, f, g, z0, k, _, ok⟩ := programs (ε / 2) (half_pos hε)
    have p := ok (a k) z0 ((List.range k).map s).reverse x (by simp)
    have q := ok (b k) z0 ((List.range k).map s).reverse x (by simp)
    rw [foldl_eq_run, List.reverse_reverse, ← back ha] at p
    rw [foldl_eq_run, List.reverse_reverse, ← back hb] at q
    rw [abs_le] at *
    constructor <;> linarith [p.1, p.2, q.1, q.2]
  · intro dec ε hε
    obtain ⟨δ, hδ, near⟩ := Metric.uniformContinuous_iff.1 (CompactSpace.uniformContinuous_of_continuous (ho.comp hF)) (ε / 2) (half_pos hε)
    obtain ⟨k, win⟩ := dec.window hF ho (half_pos hε)
    obtain ⟨η, hη, mv⟩ := near_inputs hF k hδ
    obtain ⟨t, -, ht, cover⟩ := finite_cover_balls_of_compact (isCompact_univ (X := X)) (lt_min hη hδ)
    have : ∀ x : X, ∃ y : t, dist x y < min η δ := fun x => by simpa using cover (mem_univ x)
    choose r hr using this
    have rη : ∀ x, dist x ((r x : t) : X) < η := fun x => (hr x).trans_le (min_le_left _ _)
    have : Finite t := ht
    let Z := {l : List t // l.length ≤ k}
    have : Finite Z := (List.finite_length_le t k).to_subtype
    let f : Z → t → Z := fun z y => ⟨(y :: z.1).take k, by simp⟩
    let E : List t → H := fun l => run F h0 (l.map Subtype.val)
    have state : ∀ (w : List X) (z : Z), (w.foldl (fun z x => f z (r x)) z).1 = (w.reverse.map r ++ z.1).take k := by
      intro w; induction w with
      | nil => intro z; simp [List.take_of_length_le z.2]
      | cons x w ih =>
        intro z
        simp only [List.foldl_cons, ih, List.reverse_cons, List.map_append, List.map_cons, List.map_nil, List.append_assoc, List.singleton_append, f]
        rw [List.take_append, List.take_append (l₁ := List.map r w.reverse), List.take_take]
        congr 2
        omega
    -- the same memory, with the letters in place of the inputs
    have last : ∀ (v : List X) (x : X), v.length ≤ k → |o (F (run F h0 v) x) - o (F (E (v.map r)) (r x))| < ε / 2 := by
      intro v x hv
      have := near (a := (run F h0 v, x)) (b := (E (v.map r), (r x : X))) (by
        rw [Prod.dist_eq]
        exact max_lt (by simpa only [E, List.map_map, Function.comp_def] using mv (fun x => r x) rη v h0 hv) ((hr x).trans_le (min_le_right _ _)))
      simpa [Real.dist_eq] using this
    have full : ∀ (h : H) (v : List X) (rest : List t) (x : X), k ≤ v.length → |o (F (run F h v) x) - o (F (E ((v.map r ++ rest).take k)) (r x))| ≤ ε := by
      intro h v rest x hv
      have e : (v.map r ++ rest).take k = (v.take k).map r := by rw [List.take_append_of_le_length (by simpa using hv), List.map_take]
      have l : (v.take k).length = k := by simpa using hv
      have a := win (v.take k) (run F h (v.drop k)) h0 x l
      rw [← run_append, List.take_append_drop] at a
      have b := last (v.take k) x l.le
      rw [e]
      have := abs_lt.1 a; have := abs_lt.1 b
      exact abs_le.2 ⟨by linarith, by linarith⟩
    refine ⟨t, Z, ht, this, r, f, fun z y => o (F (E z.1) y), ⟨[], by simp⟩, k, fun w x => ?_, fun h z w x hw => ?_⟩
    · show |o (F (w.foldl F h0) x) - o (F (E (w.foldl (fun z x => f z (r x)) _).1) (r x))| ≤ ε
      rw [foldl_eq_run, state]
      rcases le_total k w.reverse.length with c | c
      · exact full h0 _ _ x c
      · rw [List.append_nil, List.take_of_length_le (by simpa using c)]
        exact (last _ x c).le.trans (by linarith)
    · show |o (F (w.foldl F h) x) - o (F (E (w.foldl (fun z x => f z (r x)) z).1) (r x))| ≤ ε
      rw [foldl_eq_run, state]
      exact full h _ _ x (by simpa using hw)

/-- A finite graph of classes of recent inputs, with a set of memories in each: every memory is in some class, every input leads from a set into the
set of the next class, and after `k` inputs the class does not depend on where one began and its set is smaller than `δ`. It is what `Ball.lean` checks,
with ellipses. -/
def Closes (F : H → X → H) (δ : ℝ) : Prop :=
  ∃ (Z : Type v) (_ : Finite Z) (S : Z → Set H) (next : Z → X → Z) (k : ℕ), (∀ h, ∃ z, h ∈ S z) ∧ (∀ z, ∀ h ∈ S z, ∀ x, F h x ∈ S (next z x)) ∧
    ∀ (w : List X), k ≤ w.length → ∀ z z', w.foldl next z = w.foldl next z' ∧ ∀ h ∈ S (w.foldl next z), ∀ h' ∈ S (w.foldl next z), dist h h' < δ

/-- **When the method works.** The graph closes as finely as one wants if and only if the machine forgets. So if no graph closes it is not for lack of
a better search: two memories with the same past inputs stay apart. -/
theorem graph_iff_forgets (hF : Continuous fun p : H × X => F p.1 p.2) : (∀ δ > 0, Closes F δ) ↔ Forgets F := by
  constructor
  · intro closes s a b ha hb
    refine eq_of_forall_dist_le fun δ hδ => ?_
    obtain ⟨Z, _, S, next, k, cover, step, small⟩ := closes δ hδ
    have stay : ∀ (w : List X) (z : Z) (h : H), h ∈ S z → w.foldl F h ∈ S (w.foldl next z) := by
      intro w; induction w with
      | nil => intro z h hh; exact hh
      | cons x w ih => intro z h hh; exact ih _ _ (step z h hh x)
    obtain ⟨z, hz⟩ := cover (a k)
    obtain ⟨z', hz'⟩ := cover (b k)
    have p := stay ((List.range k).map s).reverse z _ hz
    have q := stay ((List.range k).map s).reverse z' _ hz'
    obtain ⟨e, sm⟩ := small ((List.range k).map s).reverse (by simp) z z'
    rw [← e] at q
    rw [foldl_eq_run F (a k), List.reverse_reverse, ← back ha] at p
    rw [foldl_eq_run F (b k), List.reverse_reverse, ← back hb] at q
    exact (sm _ p _ q).le
  · intro forgets δ hδ
    have d3 : 0 < δ / 3 := by linarith
    obtain ⟨k, win⟩ := forgets.window hF d3
    obtain ⟨η, hη, mv⟩ := near_inputs hF k d3
    obtain ⟨t, -, ht, cover⟩ := finite_cover_balls_of_compact (isCompact_univ (X := X)) hη
    have : ∀ x : X, ∃ y : t, dist x y < η := fun x => by simpa using cover (mem_univ x)
    choose r hr using this
    have : Finite t := ht
    let Z := {l : List t // l.length ≤ k}
    have : Finite Z := (List.finite_length_le t k).to_subtype
    let next : Z → X → Z := fun z x => ⟨(r x :: z.1).take k, by simp⟩
    let S : Z → Set H := fun z => {h | ∃ (g : H) (v : List X), v.map r = z.1 ∧ run F g v = h}
    have state : ∀ (w : List X) (z : Z), (w.foldl next z).1 = (w.reverse.map r ++ z.1).take k := by
      intro w; induction w with
      | nil => intro z; simp [List.take_of_length_le z.2]
      | cons x w ih =>
        intro z
        simp only [List.foldl_cons, ih, List.reverse_cons, List.map_append, List.map_cons, List.map_nil, List.append_assoc, List.singleton_append, next]
        rw [List.take_append, List.take_append (l₁ := List.map r w.reverse), List.take_take]
        congr 2
        omega
    have long : ∀ (w : List X) (z : Z), k ≤ w.length → (w.foldl next z).1 = (w.reverse.map r).take k := fun w z hw => by
      rw [state, List.take_append_of_le_length (by simpa using hw)]
    refine ⟨Z, this, S, next, k, fun h => ⟨⟨[], by simp⟩, h, [], rfl, rfl⟩, ?_, fun w hw z z' => ⟨Subtype.ext (by rw [long w z hw, long w z' hw]), ?_⟩⟩
    · rintro z h ⟨g, v, hv, rfl⟩ x
      refine ⟨run F g ((x :: v).drop k), (x :: v).take k, ?_, ?_⟩
      · show ((x :: v).take k).map r = (r x :: z.1).take k
        rw [List.map_take, List.map_cons, hv]
      · rw [← run_append, List.take_append_drop]; rfl
    · rintro h ⟨g, v, hv, rfl⟩ h' ⟨g', v', hv', rfl⟩
      have l : (w.foldl next z).1.length = k := by rw [long w z hw]; simpa using hw
      have lv : v.length = k := by rw [← l, ← hv]; simp
      have lv' : v'.length = k := by rw [← l, ← hv']; simp
      have same : v.map (fun x => (r x : X)) = v'.map fun x => (r x : X) := by
        have := congrArg (List.map Subtype.val) (hv.trans hv'.symm); simpa [List.map_map, Function.comp_def] using this
      have a := mv (fun x => r x) hr v g lv.le
      have b := win (v.map fun x => (r x : X)) g g' (by simpa using lv)
      have c := mv (fun x => r x) hr v' g' lv'.le
      rw [same] at a b
      rw [dist_comm] at c
      calc _ ≤ _ := dist_triangle4 _ _ _ _
        _ < δ / 3 + δ / 3 + δ / 3 := add_lt_add (add_lt_add a b) c
        _ = δ := by ring

end Decompile

#print axioms Decompile.exactly_those
#print axioms Decompile.graph_iff_forgets

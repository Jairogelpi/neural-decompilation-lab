import Theory.LiveMean

/-!
# A copy that says itself how far it can be from the network

One bound for all the texts is too large: it must hold in memories that no text can reach, and it multiplies sizes without their signs. Here the copy reads **one** text and carries, for each number, a
form with signs: `network = c + g · z ± r`, where the unknown `z` are the same for all the nodes. So errors that cancel do cancel, and a network that forgets is seen to forget.

`sound`: for every network of these operations, whatever it reads and however long, and also with what its chip rounds, each answer of the network is within the guarantee that the copy gives with it.
The copy does not look at the network. It works with whole numbers, so nothing it rounds is left out.
-/

open Real Finset

namespace Live

variable {D T : ℤ} {u : ℕ} {z : ℕ → ℝ}

/-! ## Every operation -/

/-- A mean of something, and a norm of a list where the number is. -/
def OkOp : Any.Op → Prop
  | .mean a => a ≠ []
  | .norm a k c _ _ => k ∈ a ∧ 0 < c
  | _ => True

theorem op_says (hz : Small z) (hD : 0 < D) (hT : 0 < T) {F : ℕ → Form} {x : ℕ → ℕ} {y v : ℕ → ℝ} (hy : ∀ t, |y t| ≤ 1) {o : Any.Op} (ok : OkOp o) (h : ∀ k ∈ o.refs, Says D u z (F k) (v k)) :
    Says D u z (opF D T F x (Op.copy T o)) (Any.ev x y v o) := by
  have D0 : (0 : ℝ) < D := by exact_mod_cast hD
  cases o with
  | real t =>
    refine form_says hz (by simp) ?_
    simp only [Any.ev, dot]; push_cast
    rw [add_zero, sub_zero, abs_mul, abs_of_pos D0]; exact mul_le_of_le_one_right D0.le (hy t)
  | look t w =>
    refine shrink_says hz (by omega) (by simp) ?_
    have near0 : near T 0 = 0 := by unfold near; norm_num
    have k : 2 * |(T : ℝ) * ((w.getD (x t) 0 : ℚ) : ℝ) - (w.map (near T)).getD (x t) 0| ≤ loss T w := by
      by_cases c : x t < w.length
      · rw [List.getD_eq_getElem _ _ c, List.getD_eq_getElem _ _ (by simpa using c), List.getElem_map]
        exact loss_near T (List.getElem_mem c)
      · rw [List.getD_eq_default _ _ (by omega), List.getD_eq_default _ _ (by simpa using c)]
        simpa using loss_nonneg T w
    simp only [Any.ev, dot]; push_cast
    rw [show 2 * (T : ℝ) * (D * ((w.getD (x t) 0 : ℚ) : ℝ)) - (2 * ((w.map (near T)).getD (x t) 0 : ℤ) * D + 0) = D * (2 * (T * ((w.getD (x t) 0 : ℚ) : ℝ) - ((w.map (near T)).getD (x t) 0 : ℤ))) by ring,
      abs_mul, abs_mul, abs_of_pos D0, abs_two, mul_comm]
    exact mul_le_mul_of_nonneg_right k D0.le
  | lin a b =>
    have hs := loss_nonneg T (b :: a.map Prod.snd)
    obtain ⟨n, k⟩ := lin_says (T := T) hs (a := a) (fun p hp => loss_near T (List.mem_cons_of_mem _ (List.mem_map_of_mem hp))) h
    have kb := loss_near T (List.mem_cons_self (a := b) (l := a.map Prod.snd))
    refine shrink_says hz hT n ?_
    refine le_trans ?_ (half_up _)
    simp only [Any.ev]; push_cast
    set S := (a.map fun p => (p.2 : ℝ) * v p.1).sum
    set s := loss T (b :: a.map Prod.snd)
    have e : |(D : ℝ) * (T * (b : ℝ) - near T b)| ≤ D * (s / 2) := by rw [abs_mul, abs_of_pos D0]; exact mul_le_mul_of_nonneg_left (by linarith) D0.le
    rw [show (T : ℝ) * (D * (S + b)) - (linC F (a.map fun p => (p.1, near T p.2)) + near T b * D + dot (linG F (a.map fun p => (p.1, near T p.2))) z) =
      (T * (D * S) - (linC F (a.map fun p => (p.1, near T p.2)) + dot (linG F (a.map fun p => (p.1, near T p.2))) z)) + D * (T * (b : ℝ) - near T b) by ring]
    refine (abs_add_le _ _).trans ?_
    linarith
  | mul i j => exact mul_says hz hD (h i (by simp [Any.Op.refs])) (h j (by simp [Any.Op.refs]))
  | relu i => exact relu_says hz hD (h i (by simp [Any.Op.refs]))
  | tanh i => exact tanh_says hz hD (h i (by simp [Any.Op.refs]))
  | sig i => exact sig_says hz hD (h i (by simp [Any.Op.refs]))
  | mix g o d =>
    have hd := h d (by simp [Any.Op.refs])
    have := add_says hz 1 (mul_says hz hD (sig_says hz hD (h g (by simp [Any.Op.refs]))) (add_says hz (-1) hd (h o (by simp [Any.Op.refs])))) hd
    rw [show Any.ev x y v (.mix g o d) = ((1 : ℤ) : ℝ) * (sigmoid (v g) * (((-1 : ℤ) : ℝ) * v d + v o)) + v d by simp only [Any.ev]; push_cast; ring]
    exact this
  | cell f i c g =>
    have := add_says hz 1 (mul_says hz hD (sig_says hz hD (h f (by simp [Any.Op.refs]))) (h c (by simp [Any.Op.refs]))) (mul_says hz hD (sig_says hz hD (h i (by simp [Any.Op.refs]))) (h g (by simp [Any.Op.refs])))
    rw [show Any.ev x y v (.cell f i c g) = ((1 : ℤ) : ℝ) * (sigmoid (v f) * v c) + sigmoid (v i) * v g by simp only [Any.ev]; push_cast; ring]
    exact this
  | mean a =>
    have : NeZero a.length := ⟨by simpa [OkOp] using ok⟩
    have m1 : ∀ i : Fin a.length, a[(i : ℕ)].1 ∈ a.map Prod.fst := fun i => List.mem_map_of_mem (List.getElem_mem _)
    have m2 : ∀ i : Fin a.length, a[(i : ℕ)].2 ∈ a.map Prod.snd := fun i => List.mem_map_of_mem (List.getElem_mem _)
    simp only [Any.ev, ← Fin.sum_univ_fun_getElem]
    simp only [opF, Op.copy, Fin.getElem_fin]
    refine mean_says hz hD ((F (a.headD (0, 0)).1).c + most (a.map fun p => (F p.1).c - (F (a.headD (0, 0)).1).c)) (fun i => h _ (List.mem_append_left _ (m1 i))) (fun i => h _ (List.mem_append_right _ (m2 i))) fun i => ?_
    simp only [Array.getD_eq_getD_getElem?, Array.getElem?_ofFn, i.2, dif_pos, Option.getD_some]
    exact expI_says hD _
  | norm a k c s q =>
    obtain ⟨mem, c0⟩ := ok
    have : NeZero a.length := ⟨by have := List.length_pos_of_mem mem; omega⟩
    obtain ⟨j, hj, e⟩ := List.mem_iff_getElem.1 mem
    have := norm_says hz hD (C := c) c0 (a := fun j : Fin a.length => F a[(j : ℕ)]) (x := fun j => v a[(j : ℕ)]) (fun j => h _ (List.mem_cons_of_mem _ (List.getElem_mem _)))
      (h k (by simp [Any.Op.refs])) ⟨⟨j, hj⟩, by simp [e]⟩
    simp only [Any.ev, ← Fin.sum_univ_fun_getElem]
    simp only [Any.size, Fintype.card_fin] at this
    exact this

theorem rough_says {f : Form} {v w : ℝ} {e : ℤ} (hD : 0 < D) (a : Says D u z f w) (h : |v - w| ≤ e / D) : Says D u z (rough e f) v := by
  have D0 : (0 : ℝ) < D := by exact_mod_cast hD
  have k : |D * v - D * w| ≤ e := by rw [← mul_sub, abs_mul, abs_of_pos D0]; exact (le_div_iff₀' D0).1 h
  refine ⟨a.len, ?_, ?_⟩ <;> simp only [rough] <;> push_cast
  · linarith [a.lin, abs_sub_le (D * v) (D * w) (f.c + dot f.g z)]
  · linarith [a.all, abs_sub_le (D * v) (D * w) f.c]

/-! ## Unknowns that come -/

theorem Says.mono {f : Form} {v : ℝ} {u' : ℕ} {z' : ℕ → ℝ} (a : Says D u z f v) (hu : u ≤ u') (same : ∀ k < u, z' k = z k) : Says D u' z' f v :=
  ⟨a.len.trans hu, by rw [dot_congr fun k hk => same k (hk.trans_le a.len)]; exact a.lin, a.all⟩

theorem mint (hz : Small z) {f : Form} {v : ℝ} (a : Says D u z f v) : ∃ z', Small z' ∧ (∀ k < u, z' k = z k) ∧ Says D (u + 1) z' (fresh u f) v := by
  set ρ := D * v - (f.c + dot f.g z) with hρ
  have r0 : (0 : ℝ) ≤ f.r := (abs_nonneg _).trans a.lin
  have same : ∀ k < u, Function.update z u (ρ / f.r) k = z k := fun k hk => Function.update_of_ne hk.ne _ _
  refine ⟨Function.update z u (ρ / f.r), fun k => ?_, same, ?_, ?_, a.all⟩
  · rcases eq_or_ne k u with c | c
    · subst c; rw [Function.update_self, abs_div, abs_of_nonneg r0]; exact div_le_one_of_le₀ a.lin r0
    · rw [Function.update_of_ne c]; exact hz k
  · have := a.len
    simp only [fresh, List.length_append, List.length_replicate, List.length_singleton]; omega
  · have e : dot (fresh u f).g (Function.update z u (ρ / f.r)) = dot f.g z + ρ := by
      simp only [fresh, dot_append, dot_zeros, dot, List.length_replicate]
      rw [dot_congr fun k hk => same k (hk.trans_le a.len), show 0 + (u - f.g.length) + f.g.length = u by have := a.len; omega, Function.update_self]
      rcases eq_or_ne (f.r : ℝ) 0 with c | c
      · have : ρ = 0 := abs_nonpos_iff.1 (c ▸ a.lin)
        simp [this]
      · field_simp; ring
    rw [e, hρ]
    simp only [fresh]
    rw [show D * v - (f.c + (dot f.g z + (D * v - (f.c + dot f.g z)))) = 0 by ring]; simp

/-- The first `n` forms are right about `v`. -/
def All (D : ℤ) (M : Mem) (z : ℕ → ℝ) (n : ℕ) (v : ℕ → ℝ) : Prop := M.a.size = n ∧ ∀ i < n, Says D M.u z (M.a.getD i default) (v i)

theorem getD_push (a : Array Form) (f : Form) (i : ℕ) : (a.push f).getD i default = if i = a.size then f else a.getD i default := by
  simp only [Array.getD_eq_getD_getElem?, Array.getElem?_push]; split_ifs <;> simp

theorem push_says (hz : Small z) {M : Mem} {f : Form} {v : ℕ → ℝ} {n : ℕ} (b : Bool) (h : All D M z n v) (a : Says D M.u z f (v n)) :
    ∃ z', Small z' ∧ M.u ≤ (M.push b f).u ∧ (∀ k < M.u, z' k = z k) ∧ All D (M.push b f) z' (n + 1) v := by
  obtain ⟨size, h⟩ := h
  cases b with
  | false =>
    refine ⟨z, hz, le_rfl, fun _ _ => rfl, by simp [Mem.push, size], fun i hi => ?_⟩
    simp only [Mem.push, Bool.false_eq_true, if_false, getD_push, size]
    split_ifs with c
    · exact c ▸ a
    · exact h i (by omega)
  | true =>
    obtain ⟨z', hz', same, new⟩ := mint hz a
    refine ⟨z', hz', by simp [Mem.push], same, by simp [Mem.push, size], fun i hi => ?_⟩
    simp only [Mem.push, if_true, getD_push, size]
    split_ifs with c
    · exact c ▸ new
    · exact (h i (by omega)).mono (by omega) same

/-! ## One step -/

/-- What `fits` says. -/
structure Fits (N : Any.Net) : Prop where
  refs : ∀ i < N.ops.size, ∀ j ∈ (N.ops.getD i (.real 0)).refs, j < N.m + i
  ok : ∀ i < N.ops.size, OkOp (N.ops.getD i (.real 0))
  next : ∀ j < N.m, N.next.getD j 0 < N.m + N.ops.size
  out : ∀ o ∈ N.out, o < N.m + N.ops.size

theorem fits_says {N : Any.Net} (h : fits N = true) : Fits N := by
  simp only [fits, Bool.and_eq_true, List.all_eq_true, List.mem_range, decide_eq_true_eq] at h
  obtain ⟨⟨h1, h2⟩, h3⟩ := h
  refine ⟨fun i hi => (h1 i hi).1, fun i hi => ?_, h2, h3⟩
  have := (h1 i hi).2
  cases c : N.ops.getD i (.real 0) <;> simp_all [OkOp]

theorem nodes_says (hD : 0 < D) (hT : 0 < T) {N : Any.Net} (fit : Fits N) {b : ℕ → Bool} {e : ℤ} {x : ℕ → ℕ} {y s v : ℕ → ℝ} (hy : ∀ t, |y t| ≤ 1) (goes : Any.Step N (fun _ => e / D) x y s v)
    {M : Mem} (hz : Small z) (h : All D M z N.m s) : ∀ i ≤ N.ops.size, ∃ z', Small z' ∧ All D (nodes D T e (copy T N b) x M i) z' (N.m + i) v
  | 0, _ => ⟨z, hz, h.1, fun j hj => by rw [goes.1 j hj]; exact h.2 j hj⟩
  | i + 1, hi => by
    obtain ⟨z', hz', size, ih⟩ := nodes_says hD hT fit hy goes hz h i (by omega)
    have op : (copy T N b).ops.getD i default = Op.copy T (N.ops.getD i (.real 0)) := by
      have : i < N.ops.size := by omega
      simp [copy, Array.getD_eq_getD_getElem?, this]
    have new := rough_says hD (op_says (x := x) hz' hD hT hy (fit.ok i (by omega)) fun k hk => ih k (fit.refs i (by omega) k hk)) (goes.2 i (by omega))
    obtain ⟨z'', hz'', -, -, all⟩ := push_says hz' (b i) ⟨size, ih⟩ new
    refine ⟨z'', hz'', ?_⟩
    simp only [nodes, op]
    exact all

theorem takes_says {P : Prog} {A : Mem} {n : ℕ} {v : ℕ → ℝ} (hz : Small z) (h : All D A z n v) (next : ∀ j < P.m, P.next.getD j 0 < n) :
    ∀ j ≤ P.m, ∃ z', Small z' ∧ A.u ≤ (takes P A j).u ∧ (∀ k < A.u, z' k = z k) ∧ All D (takes P A j) z' j fun j => v (P.next.getD j 0)
  | 0, _ => ⟨z, hz, le_rfl, fun _ _ => rfl, rfl, fun i hi => absurd hi (by omega)⟩
  | j + 1, hj => by
    obtain ⟨z', hz', more, same, all⟩ := takes_says hz h next j (by omega)
    obtain ⟨z'', hz'', more', same', all'⟩ := push_says hz' true all ((h.2 _ (next j (by omega))).mono more same)
    exact ⟨z'', hz'', more.trans more', fun k hk => (same' k (hk.trans_le more)).trans (same k hk), all'⟩

/-! ## Old unknowns that become fewer -/

theorem dot_combine {Z : ℝ} : ∀ {g : List ℤ} {C : List (List ℤ)} {z z' : ℕ → ℝ}, g.length = C.length → (∀ k < C.length, Z * z' k = dot (C.getD k []) z) → dot (combine g C) z = Z * dot g z'
  | [], [], _, _, _, _ => by simp [combine, dot]
  | [], _ :: _, _, _, h, _ => by simp at h
  | _ :: _, [], _, _, h, _ => by simp at h
  | a :: g, c :: C, z, z', h, k => by
    have h0 := k 0 (by simp)
    simp only [List.getD_cons_zero] at h0
    simp only [combine, dot_axpy, dot]
    rw [dot_combine (g := g) (C := C) (z' := fun k => z' (k + 1)) (by simpa using h) fun i hi => by simpa using k (i + 1) (by simpa using hi), ← h0]
    ring

theorem recast_says (hz : Small z) {h : Hint} (good : h.good = true) {M : Mem} {n : ℕ} {v : ℕ → ℝ} (all : All D M z n v) : ∃ z', Small z' ∧ All D (M.recast (some h)) z' n v := by
  have good' := good
  simp only [Hint.good, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at good
  obtain ⟨Z0', rows⟩ := good
  have Z0 : (0 : ℝ) < h.Z := by exact_mod_cast Z0'
  set p := h.C.length with hp
  set z' : ℕ → ℝ := fun k => if k < p then dot (h.C.getD k []) z / h.Z else z (h.o + (k - p)) with hz'
  refine ⟨z', fun k => ?_, by simp [Mem.recast, good', all.1], fun i hi => ?_⟩
  · simp only [hz']
    split_ifs with c
    · rw [abs_div, abs_of_pos Z0, div_le_one Z0]
      refine (dot_abs hz).trans ?_
      rw [List.getD_eq_getElem _ _ c]; exact_mod_cast rows _ (List.getElem_mem c)
    · exact hz _
  · have a := all.2 i hi
    have hi' : i < M.a.size := all.1 ▸ hi
    set f := M.a.getD i default with hf
    have e : (M.recast (some h)).a.getD i default = recast h i f := by
      simp [Mem.recast, good', Array.getD_eq_getD_getElem?, hi', hf]
    have eu : (M.recast (some h)).u = p + (M.u - h.o) := by simp [Mem.recast, good', hp]
    rw [e, eu]
    set g := (List.range h.C.length).map ((h.g.getD i []).getD · 0) with hg
    have len : g.length = p := by simp [hg, hp]
    have small' : Small z' := fun k => by
      simp only [hz']
      split_ifs with c
      · rw [abs_div, abs_of_pos Z0, div_le_one Z0]
        refine (dot_abs hz).trans ?_
        rw [List.getD_eq_getElem _ _ c]; exact_mod_cast rows _ (List.getElem_mem c)
      · exact hz _
    refine form_says small' ?_ ?_
    · have := a.len
      simp only [List.length_append, List.length_drop, ← hg, len]; omega
    · have e1 : dot (combine g h.C) z = h.Z * dot g z' := dot_combine len fun k hk => by
        have : z' k = dot (h.C.getD k []) z / h.Z := if_pos hk
        rw [this]; field_simp
      have e2 : dot f.g z = dot (f.g.take h.o) z + dot (f.g.drop h.o) fun k => z (h.o + k) := by
        conv_lhs => rw [← List.take_append_drop h.o f.g, dot_append]
        congr 1
        rcases le_total h.o f.g.length with c | c
        · simp only [List.length_take, min_eq_left c]; congr 1; funext k; rw [add_comm]
        · rw [List.drop_eq_nil_of_le c]; rfl
      have e3 : dot (g ++ f.g.drop h.o) z' = dot g z' + dot (f.g.drop h.o) fun k => z (h.o + k) := by
        rw [dot_append, len]; congr 2; funext k
        simp only [hz', if_neg (by omega : ¬ k + p < p), Nat.add_sub_cancel]
      set L := axpy h.Z (f.g.take h.o) ((combine g h.C).map (-1 * ·)) with hL
      have e4 : h.Z * (dot (f.g.take h.o) z - dot g z') = dot L z := by rw [hL, dot_axpy, dot_map, e1]; push_cast; ring
      have rest : |dot (f.g.take h.o) z - dot g z'| ≤ ((abs1 L / h.Z + 1 : ℤ) : ℝ) := by
        refine le_of_mul_le_mul_left ?_ Z0
        rw [← abs_of_pos Z0, ← abs_mul, abs_of_pos Z0, e4]
        refine (dot_abs hz).trans ?_
        exact_mod_cast (Int.lt_mul_ediv_self_add Z0').le.trans (by rw [mul_add, mul_one])
      rw [← hg, e3]
      rw [show D * v i - ((f.c : ℝ) + (dot g z' + dot (f.g.drop h.o) fun k => z (h.o + k))) = (D * v i - (f.c + dot f.g z)) + (dot (f.g.take h.o) z - dot g z') by rw [e2]; ring]
      refine (abs_add_le _ _).trans ?_
      have := a.lin
      push_cast at rest ⊢
      linarith

/-! ## The whole text -/

theorem read_says (hD : 0 < D) (hT : 0 < T) {N : Any.Net} (fit : Fits N) {b : ℕ → Bool} {e : ℤ} : ∀ {l : List ((ℕ → ℕ) × Option Hint)} {M : Mem} {z : ℕ → ℝ} {y s v : ℕ → ℕ → ℝ}, Small z → All D M z N.m (s 0) →
    (∀ t k, |y t k| ≤ 1) → (∀ t (h : t < l.length), Any.Step N (fun _ => e / D) l[t].1 (y t) (s t) (v t)) → (∀ t, ∀ j < N.m, s (t + 1) j = v t (N.next.getD j 0)) →
    ∀ t < l.length, ∃ a, (read D T e (copy T N b) l M)[t]? = some a ∧ List.Forall₂ (fun o p => |D * v t o - (p.1 : ℤ)| ≤ (p.2 : ℤ)) N.out a
  | [], _, _, _, _, _, _, _, _, _, _, t, ht => absurd ht (by simp)
  | (x, h) :: l, M, z, y, s, v, hz, all, hy, goes, next, t, ht => by
    obtain ⟨z', hz', all'⟩ := nodes_says hD hT fit (b := b) (hy 0) (goes 0 (by simp) : Any.Step N (fun _ => e / D) x (y 0) (s 0) (v 0)) hz all _ le_rfl
    set A := nodes D T e (copy T N b) x M N.ops.size with hA
    have ops : (copy T N b).ops.size = N.ops.size := by simp [copy]
    have one : read D T e (copy T N b) ((x, h) :: l) M = (N.out.map fun o => ((A.a.getD o default).c, (A.a.getD o default).m)) :: read D T e (copy T N b) l ((takes (copy T N b) A N.m).recast h) := by
      simp only [read, ops]; rfl
    cases t with
    | zero =>
      refine ⟨N.out.map fun o => ((A.a.getD o default).c, (A.a.getD o default).m), by rw [one]; rfl, ?_⟩
      rw [List.forall₂_map_right_iff, List.forall₂_same]
      exact fun o ho => (all'.2 o (fit.out o ho)).all
    | succ t =>
      obtain ⟨z'', hz'', -, -, all''⟩ := takes_says (P := copy T N b) hz' all' fit.next N.m le_rfl
      have mem : All D (takes (copy T N b) A N.m) z'' N.m (s 1) := ⟨all''.1, fun j hj => by rw [next 0 j hj]; exact all''.2 j hj⟩
      obtain ⟨w, hw, ready⟩ : ∃ w, Small w ∧ All D ((takes (copy T N b) A N.m).recast h) w N.m (s 1) := by
        cases h with
        | none => exact ⟨z'', hz'', mem⟩
        | some h =>
          by_cases c : h.good = true
          · exact recast_says hz'' c mem
          · exact ⟨z'', hz'', by simpa [Mem.recast, c] using mem⟩
      obtain ⟨a, ha, good⟩ := read_says hD hT fit (b := b) (l := l) (y := fun t => y (t + 1)) (s := fun t => s (t + 1)) (v := fun t => v (t + 1)) hw ready (fun t => hy (t + 1))
        (fun t h => goes (t + 1) (by simpa using h)) (fun t => next (t + 1)) t (by simpa using ht)
      exact ⟨a, by rw [one]; simpa using ha, good⟩

/-- **What the guarantee means.** `N` is any network of these operations: quasi-recurrent, GRU, LSTM, transformer, or a mixture. It starts with an empty memory and its chip rounds up to `e / D` in each
operation. The copy, whose numbers are those of the network to the nearest `1 / T`, reads the same text `l`. Then, at every step, each answer of the network is within the guarantee that the copy gives
with its own answer. It holds for every text of every length, for any choice of unknowns, and for any hint of how to merge them. -/
theorem sound (hD : 0 < D) (hT : 0 < T) {N : Any.Net} (fit : fits N = true) (b : ℕ → Bool) (e : ℤ) {l : List ((ℕ → ℕ) × Option Hint)} {y s v : ℕ → ℕ → ℝ} (hy : ∀ t k, |y t k| ≤ 1)
    (empty : ∀ j < N.m, s 0 j = 0) (goes : ∀ t (h : t < l.length), Any.Step N (fun _ => e / D) l[t].1 (y t) (s t) (v t)) (next : ∀ t, ∀ j < N.m, s (t + 1) j = v t (N.next.getD j 0)) :
    ∀ t < l.length, ∃ a, (read D T e (copy T N b) l (start (copy T N b)))[t]? = some a ∧ List.Forall₂ (fun o p => |v t o - (p.1 : ℤ) / D| ≤ (p.2 : ℤ) / D) N.out a := by
  have D0 : (0 : ℝ) < D := by exact_mod_cast hD
  have zero : All D (start (copy T N b)) (fun _ => 0) N.m (s 0) := by
    refine ⟨by simp [start, copy], fun i hi => ?_⟩
    have : (start (copy T N b)).a.getD i default = form 0 [] 0 := by simp [start, copy, Array.getD_eq_getD_getElem?, hi]
    rw [this, empty i hi]
    exact form_says (fun _ => by simp) (by simp) (by simp [dot])
  intro t ht
  obtain ⟨a, ha, good⟩ := read_says hD hT (fits_says fit) (b := b) (fun _ => by simp) zero hy goes next t ht
  refine ⟨a, ha, good.imp fun o p h => ?_⟩
  rw [le_div_iff₀ D0, ← abs_of_pos D0, ← abs_mul, abs_of_pos D0]
  rwa [show (v t o - ((p.1 : ℤ) : ℝ) / D) * D = D * v t o - (p.1 : ℤ) by field_simp]

/-- If the guarantees do not touch, the network prefers the same answer as the copy. -/
theorem same_choice {v w : ℝ} {p q : ℤ × ℤ} (hv : |v - (p.1 : ℤ) / D| ≤ (p.2 : ℤ) / D) (hw : |w - (q.1 : ℤ) / D| ≤ (q.2 : ℤ) / D) (hD : 0 < D) (h : q.1 + q.2 < p.1 - p.2) : w < v := by
  have D0 : (0 : ℝ) < D := by exact_mod_cast hD
  have h : ((q.1 : ℤ) : ℝ) / D + (q.2 : ℤ) / D < (p.1 : ℤ) / D - (p.2 : ℤ) / D := by rw [← add_div, ← sub_div]; exact div_lt_div_of_pos_right (by exact_mod_cast h) D0
  linarith [(abs_le.1 hv).1, (abs_le.1 hw).2]

end Live

#print axioms Live.sound

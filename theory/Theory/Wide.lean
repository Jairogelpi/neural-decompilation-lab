import Theory.Window
import Theory.Axes

/-!
# A checker for networks with a large memory

The cells are on the last inputs (`Window.lean`), and the memory is followed as sums of symbols, with a new symbol for each unit that may fold: so the
work is (cells of the inputs) × (size of the network), and not exponential in the memory. Whole numbers; the network is the one that was trained.
-/

namespace Decompile

/-- What the search gives. `mid`, `size`: the rough box of memories. `old`: pieces (number, half) of each of the last inputs, the oldest first.
`now`: pieces of the next input. `T`, `t`: what the program sees of the memory, before products. -/
structure Wide where
  mid : List ℤ
  size : List ℤ
  old : List (ℕ × ℤ)
  now : ℕ × ℤ
  T : List (List ℤ)
  t : List ℤ
  read : List (List Term)
  next : List (List Term)
  out : List Term
  ρ : List ℤ
  Q : ℕ
  eps : ℤ

noncomputable def Wide.Φ (D : ℕ) (k : Wide) (h : ℕ → ℝ) : ℕ → ℝ := fun j => sum (k.read.getD j []) (vars (turn D k.T k.t h) 0) / D
noncomputable def Wide.step (D : ℕ) (k : Wide) (z : ℕ → ℝ) (x : ℝ) : ℕ → ℝ := fun j => sum (k.next.getD j []) (tools z x) / D
noncomputable def Wide.answer (D : ℕ) (k : Wide) (z : ℕ → ℝ) (x : ℝ) : ℝ := sum k.out (tools z x) / D
def Wide.around (D : ℕ) (k : Wide) (h : ℕ → ℝ) : Set (ℕ → ℝ) := {z | ∀ j < k.read.length, |D * (z j - k.Φ D h j)| ≤ k.ρ.getD j 0}
def Wide.box (D : ℕ) (k : Wide) : Set (ℕ → ℝ) := {h | ∀ i < k.mid.length, |D * h i - k.mid.getD i 0| ≤ k.size.getD i 0}

/-- Largest number of symbols. -/
def longest : List AF → ℕ
  | [] => 0
  | f :: fs => max f.g.length (longest fs)

/-- What was lost gets a symbol of its own, from the number `N` on. -/
def free : ℕ → List AF → List AF
  | _, [] => []
  | N, f :: fs => if f.r = 0 then f :: free N fs else ⟨f.c, gadd f.g (List.replicate N 0 ++ [f.r]), 0⟩ :: free (N + 1) fs

/-- Divided by `K`; what the division loses is counted. -/
def AF.div (K : ℕ) (f : AF) : AF := ⟨f.c / K, f.g.map (· / (K : ℤ)), f.r / K + 2 + f.g.length⟩

section

variable (n : Net) (k : Wide)

/-- One step of the network. `H`: D h. `X`: D x. The answer: D h'. -/
def stepA (H : List AF) (X : AF) : List AF :=
  let F := (List.range n.W.length).map fun j => (((dotA (n.W.getD j []) H).add (X.scale (n.X.getD j 0))).add (.const (n.b.getD j 0 * n.D))).relu k.Q
  let U := free (max (longest F) (max (longest H) X.g.length)) F
  (List.range n.V.length).map fun i => ((dotA (n.V.getD i []) U).add (.const (n.o.getD i 0 * (k.Q * (n.D : ℤ) ^ 2)))).div (k.Q * n.D ^ 2)

/-- D⁵ Φ -/
def readA (H : List AF) : List AF :=
  let u := (List.range k.T.length).map fun i => (dotA (k.T.getD i []) H).add (.const (k.t.getD i 0 * n.D))
  (List.range k.read.length).map fun j => sumA (k.read.getD j []) (.const ((n.D : ℤ) ^ 2) :: .const 0 :: u)

/-- From these memories, one input of one piece: the program stays near what it reads, and near in the answer. -/
def passes (H : List AF) (R : List AF) (N : ℕ) (cx hx : ℤ) : Bool :=
  let X := sym cx (N + k.read.length) hx
  let z := (List.range k.read.length).map fun j => (at' R j).add (sym 0 (N + j) (k.ρ.getD j 0 * (n.D : ℤ) ^ 4))
  let x2 := X.mul X
  let t := .const ((n.D : ℤ) ^ 5) :: X.scale ((n.D : ℤ) ^ 4) :: x2.scale ((n.D : ℤ) ^ 3) :: (x2.mul X).scale ((n.D : ℤ) ^ 2) :: z
  let H' := stepA n k H X
  let R' := readA n k H'
  (List.range k.read.length).all (fun j => (((at' R' j).scale ((n.D : ℤ) ^ 6)).add ((sumA (k.next.getD j []) t).scale (-1))).most ≤ k.ρ.getD j 0 * (n.D : ℤ) ^ 10)
    && ((((dotA n.c H').add (.const (n.off * n.D))).scale ((n.D : ℤ) ^ 9)).add ((sumA k.out t).scale (-1))).most ≤ k.eps * (n.D : ℤ) ^ 10

/-- These memories are inside the rough box, and the program is right from all of them. -/
def good (H : List AF) : Bool :=
  (List.range k.mid.length).all (fun i => ((at' H i).add (.const (-k.mid.getD i 0))).most ≤ k.size.getD i 0)
    && (let R := readA n k H; let N := max (longest H) (longest R); (middles k.now.1 k.now.2).all fun cx => passes n k H R N cx k.now.2)

/-- After all the inputs of the list. -/
def look : List (ℕ × ℤ) → List AF → Bool
  | [], H => good n k H
  | p :: ps, H => (middles p.1 p.2).all fun cx => look ps (stepA n k H (sym cx (longest H) p.2))

/-- After fewer inputs than that, from the real start: cut as the last ones of the list. -/
def early (h0 : List ℤ) : Bool := (List.range k.old.length).all fun j => look n k (k.old.drop (k.old.length - j)) (h0.map .const)

def plain : Bool :=
  let v := k.read.length + 4
  0 < n.D && 0 < k.Q && n.V.length == k.mid.length && n.W.all (·.length ≤ k.mid.length) && n.V.all (·.length ≤ n.W.length) && n.c.length ≤ k.mid.length
    && k.T.all (·.length ≤ k.mid.length) && k.read.all (·.all fun t => t.2.1 < k.T.length + 2 && t.2.2 < k.T.length + 2) && k.next.all (·.all fun t => t.2.1 < v && t.2.2 < v)
    && k.out.all (fun t => t.2.1 < v && t.2.2 < v) && k.ρ.all (0 ≤ ·) && (k.now :: k.old).all (fun p => (p.1 : ℤ) * p.2 == n.D && 0 < p.1)
    && 0 < k.old.length

/-- All the rough box. -/
def whole : List AF := (List.range k.mid.length).map fun i => sym (k.mid.getD i 0) i (k.size.getD i 0)

/-- The start of the program, as in `Map.begins`. -/
def starting (h0 z0 : List ℤ) : Bool :=
  h0.length == k.mid.length && (List.range k.read.length).all fun j =>
    (AF.add (.const (z0.getD j 0 * (n.D : ℤ) ^ 4)) ((at' (readA n k (h0.map .const)) j).scale (-1))).most ≤ k.ρ.getD j 0 * (n.D : ℤ) ^ 4

end

/-! ### What it accepts is true -/

theorem dot_agree {a : List ℤ} {s s' : ℕ → ℝ} (h : ∀ i < a.length, s' i = s i) : dot a s' = dot a s := by
  induction a generalizing s s' with
  | nil => simp [dot]
  | cons a as ih => simp only [dot]; rw [h 0 (by simp), ih (s := fun i => s (i + 1)) (s' := fun i => s' (i + 1)) fun i hi => h (i + 1) (by simpa using hi)]

theorem Enc.agree {f : AF} {v : ℝ} {s s' : ℕ → ℝ} (e : Enc s f v) {N : ℕ} (l : f.g.length ≤ N) (h : ∀ i < N, s' i = s i) : Enc s' f v := by
  rw [Enc, val, dot_agree fun i hi => h i (by omega)]; exact e

theorem longest_le {fs : List AF} {i : ℕ} (hi : i < fs.length) : (at' fs i).g.length ≤ longest fs := by
  induction fs generalizing i with
  | nil => simp at hi
  | cons f fs ih => cases i with
    | zero => simp [at', longest]
    | succ i => exact (by simpa [at'] using ih (i := i) (by simpa using hi) : (at' (f :: fs) (i + 1)).g.length ≤ longest fs).trans (le_max_right _ _)

theorem EncV.agree {fs : List AF} {v : ℕ → ℝ} {s s' : ℕ → ℝ} (e : EncV s fs v) {N : ℕ} (l : longest fs ≤ N) (h : ∀ i < N, s' i = s i) : EncV s' fs v :=
  fun i hi => (e i hi).agree ((longest_le hi).trans l) h

theorem free_length (N : ℕ) (fs : List AF) : (free N fs).length = fs.length := by
  induction fs generalizing N with
  | nil => rfl
  | cons f fs ih => rw [free]; split_ifs <;> simp [ih]

theorem free_true {fs : List AF} {v s : ℕ → ℝ} (hs : ∀ i, |s i| ≤ 1) {N : ℕ} (l : longest fs ≤ N) (e : EncV s fs v) :
    ∃ s' : ℕ → ℝ, (∀ i, |s' i| ≤ 1) ∧ (∀ i < N, s' i = s i) ∧ EncV s' (free N fs) v := by
  induction fs generalizing N v s with
  | nil => exact ⟨s, hs, fun _ _ => rfl, fun i hi => by simp [free] at hi⟩
  | cons f fs ih =>
    have lf : f.g.length ≤ N := (le_max_left _ _).trans l
    have lt : longest fs ≤ N := (le_max_right _ _).trans l
    have e0 : Enc s f (v 0) := by simpa [at'] using e 0 (by simp)
    have et : EncV s fs (fun i => v (i + 1)) := fun i hi => by simpa [at'] using e (i + 1) (by simpa using hi)
    by_cases r0 : f.r = 0
    · obtain ⟨s', a, b, c⟩ := ih hs lt et
      refine ⟨s', a, b, fun i hi => ?_⟩
      rw [free, ite_eq_left r0] at hi ⊢
      cases i with
      | zero => simpa [at'] using e0.agree lf b
      | succ i => simpa [at'] using c i (by simpa using hi)
    · have rp : (0 : ℝ) < f.r := lt_of_le_of_ne e0.r_nonneg (by exact_mod_cast Ne.symm r0)
      set w := (v 0 - val f s) / f.r with hw
      have w1 : |w| ≤ 1 := by rw [hw, abs_div, abs_of_pos rp, div_le_one rp]; exact e0
      let s1 : ℕ → ℝ := fun i => if i = N then w else s i
      have hs1 : ∀ i, |s1 i| ≤ 1 := fun i => by simp only [s1]; split_ifs; exacts [w1, hs i]
      have ag : ∀ i < N, s1 i = s i := fun i hi => by simp [s1, hi.ne]
      obtain ⟨s', a, b, c⟩ := ih hs1 (lt.trans (Nat.le_succ N)) (et.agree lt ag)
      refine ⟨s', a, fun i hi => (b i (by omega)).trans (ag i hi), fun i hi => ?_⟩
      rw [free, ite_eq_right r0] at hi ⊢
      cases i with
      | zero =>
        have sN : s' N = w := (b N (by omega)).trans (by simp [s1])
        have d : dot f.g s' = dot f.g s := dot_agree fun i hi => (b i (by omega)).trans (ag i (by omega))
        have m : (f.r : ℝ) * w = v 0 - val f s := by rw [hw]; field_simp
        simp only [at', List.getD_cons_zero, Enc, val, dot_gadd, dot_sym, sN, d, m]
        simp
        ring
      | succ i => simpa [at'] using c i (by simpa using hi)

theorem dot_div {K : ℕ} (K0 : 0 < K) (g : List ℤ) {s : ℕ → ℝ} (hs : ∀ i, |s i| ≤ 1) : |dot g s / K - dot (g.map (· / (K : ℤ))) s| ≤ g.length := by
  have K1 : (0 : ℝ) < K := by exact_mod_cast K0
  induction g generalizing s with
  | nil => simp [dot]
  | cons a g ih =>
    have h := ih (s := fun i => s (i + 1)) fun i => hs (i + 1)
    have q1 : ((a / K : ℤ) : ℝ) * K ≤ a := by exact_mod_cast Int.ediv_mul_le a (by omega)
    have q2 : (a : ℝ) < ((a / K : ℤ) + 1) * K := by exact_mod_cast Int.lt_ediv_add_one_mul_self a (by omega)
    have f1 : |(a : ℝ) / K - (a / K : ℤ)| ≤ 1 := by
      rw [abs_le]; constructor
      · have := (le_div_iff₀ K1).2 q1; linarith
      · have := (div_lt_iff₀ K1).2 q2; linarith
    have f2 : |((a : ℝ) / K - (a / K : ℤ)) * s 0| ≤ 1 := by rw [abs_mul]; exact (mul_le_mul f1 (hs 0) (abs_nonneg _) zero_le_one).trans (by norm_num)
    simp only [dot, List.map_cons, List.length_cons]
    have e : ((a : ℝ) * s 0 + dot g fun i => s (i + 1)) / K - (((a / K : ℤ) : ℝ) * s 0 + dot (g.map (· / (K : ℤ))) fun i => s (i + 1)) =
        ((a : ℝ) / K - (a / K : ℤ)) * s 0 + ((dot g fun i => s (i + 1)) / K - dot (g.map (· / (K : ℤ))) fun i => s (i + 1)) := by ring
    rw [e]; push_cast
    exact (abs_add_le _ _).trans (by linarith)

theorem Enc.div {f : AF} {v : ℝ} {s : ℕ → ℝ} {K : ℕ} (K0 : 0 < K) (hs : ∀ i, |s i| ≤ 1) (e : Enc s f (K * v)) : Enc s (f.div K) v := by
  have K1 : (0 : ℝ) < K := by exact_mod_cast K0
  have g := dot_div K0 f.g hs
  have fl : ∀ a : ℤ, |(a : ℝ) / K - (a / K : ℤ)| ≤ 1 := fun a => by
    have q1 : ((a / K : ℤ) : ℝ) * K ≤ a := by exact_mod_cast Int.ediv_mul_le a (by omega)
    have q2 : (a : ℝ) < ((a / K : ℤ) + 1) * K := by exact_mod_cast Int.lt_ediv_add_one_mul_self a (by omega)
    rw [abs_le]; constructor
    · have := (le_div_iff₀ K1).2 q1; linarith
    · have := (div_lt_iff₀ K1).2 q2; linarith
  have c1 := fl f.c
  have r1 := (abs_le.1 (fl f.r)).2
  have m : |v - val f s / K| ≤ f.r / K := by
    rw [show v - val f s / K = (K * v - val f s) / K by field_simp, abs_div, abs_of_pos K1]; exact div_le_div_of_nonneg_right e K1.le
  simp only [Enc, val, AF.div] at m ⊢
  push_cast
  rw [add_div] at m
  have := abs_le.1 m; have := abs_le.1 g; have := abs_le.1 c1
  rw [abs_le]; constructor <;> linarith

variable {n : Net} {k : Wide}

theorem stepA_true (D0 : 0 < n.D) (Q0 : 0 < k.Q) (hW : ∀ w ∈ n.W, w.length ≤ k.mid.length) (hV : ∀ w ∈ n.V, w.length ≤ n.W.length) {H : List AF} {X : AF} {s h : ℕ → ℝ} {x : ℝ}
    (lH : H.length = k.mid.length) (hs : ∀ i, |s i| ≤ 1) (eh : EncV s H fun i => n.D * h i) (ex : Enc s X (n.D * x)) :
    ∃ s' : ℕ → ℝ, (∀ i, |s' i| ≤ 1) ∧ (∀ i < max (longest H) X.g.length, s' i = s i) ∧ EncV s' (stepA n k H X) fun i => n.D * n.step h x i := by
  have D1 : (0 : ℝ) < n.D := by exact_mod_cast D0
  have Q1 : (0 : ℝ) < k.Q := by exact_mod_cast Q0
  set F := (List.range n.W.length).map fun j => (((dotA (n.W.getD j []) H).add (X.scale (n.X.getD j 0))).add (.const (n.b.getD j 0 * n.D))).relu k.Q with hF
  have eu : EncV s F (fun j => k.Q * n.D ^ 2 * n.unit h x j) := by
    refine encV_range fun j hj => ?_
    have lw : (n.W.getD j []).length ≤ H.length := by rw [lH, List.getD_eq_getElem _ _ hj]; exact hW _ (List.getElem_mem _)
    have a := (((enc_dot eh (w := n.W.getD j []) lw).add (ex.scale (n.X.getD j 0))).add (enc_const (n.b.getD j 0 * n.D))).relu k.Q hs
    rw [dot_smul] at a
    have e : (k.Q : ℝ) * n.D ^ 2 * n.unit h x j = k.Q * max 0 (n.D ^ 2 * ((dot (n.W.getD j []) h + n.X.getD j 0 * x + n.b.getD j 0) / n.D)) := by
      rw [max_mul (by positivity), Net.unit]; ring
    rw [e]
    convert a using 3
    push_cast; field_simp
  obtain ⟨s', a1, a2, a3⟩ := free_true hs (le_max_left (longest F) (max (longest H) X.g.length)) eu
  refine ⟨s', a1, fun i hi => a2 i (hi.trans_le (le_max_right _ _)), encV_range fun i hi => ?_⟩
  have lv : (n.V.getD i []).length ≤ (free (max (longest F) (max (longest H) X.g.length)) F).length := by
    rw [free_length, List.getD_eq_getElem _ _ hi]; simpa [hF] using hV _ (List.getElem_mem hi)
  refine Enc.div (by positivity) a1 ?_
  have a := (enc_dot a3 (w := n.V.getD i []) lv).add (enc_const (n.o.getD i 0 * (k.Q * (n.D : ℤ) ^ 2)))
  rw [dot_smul] at a
  convert a using 1
  rw [Net.step]; push_cast; field_simp

theorem stepA_length (H : List AF) (X : AF) : (stepA n k H X).length = n.V.length := by simp [stepA]

theorem readA_true (D0 : 0 < n.D) (hT : ∀ w ∈ k.T, w.length ≤ k.mid.length) (hread : ∀ l ∈ k.read, ∀ t ∈ l, t.2.1 < k.T.length + 2 ∧ t.2.2 < k.T.length + 2) {H : List AF}
    {s h : ℕ → ℝ} (lH : H.length = k.mid.length) (hs : ∀ i, |s i| ≤ 1) (eh : EncV s H fun i => n.D * h i) : EncV s (readA n k H) fun j => n.D ^ 5 * k.Φ n.D h j := by
  have D1 : (0 : ℝ) < n.D := by exact_mod_cast D0
  refine encV_range fun j hj => ?_
  have eu : EncV s ((List.range k.T.length).map fun i => (dotA (k.T.getD i []) H).add (.const (k.t.getD i 0 * n.D))) (fun i => (((n.D : ℤ) ^ 2 : ℤ) : ℝ) * turn n.D k.T k.t h i) := by
    refine encV_range fun i hi => ?_
    have lt : (k.T.getD i []).length ≤ H.length := by rw [lH, List.getD_eq_getElem _ _ hi]; exact hT _ (List.getElem_mem _)
    have a := (enc_dot eh (w := k.T.getD i []) lt).add (enc_const (k.t.getD i 0 * n.D))
    rw [dot_smul] at a
    convert a using 1
    rw [turn]; push_cast; field_simp
  have a := enc_sum hs (encV_vars eu) (l := k.read.getD j []) (fun t ht => by
    simp only [List.length_cons, List.length_map, List.length_range]; exact terms_in hread j t ht)
  rw [sum_smul] at a
  convert a using 1
  rw [Wide.Φ]; push_cast; field_simp

/-- What has to be true at a memory. -/
def Right (n : Net) (k : Wide) (h : ℕ → ℝ) : Prop :=
  h ∈ k.box n.D ∧ ∀ z ∈ k.around n.D h, ∀ x : ℝ, |x| ≤ 1 → k.step n.D z x ∈ k.around n.D (n.step h x) ∧ |n.answer (n.step h x) - k.answer n.D z x| ≤ k.eps / n.D

set_option maxHeartbeats 1000000 in
theorem good_true (ok : plain n k = true) {H : List AF} {s h : ℕ → ℝ} (lH : H.length = k.mid.length) (hs : ∀ i, |s i| ≤ 1) (eh : EncV s H fun i => n.D * h i)
    (g : good n k H = true) : Right n k h := by
  simp only [plain, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, List.all_eq_true] at ok
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨D0, Q0⟩, lV⟩, hW⟩, hV⟩, hc⟩, hT⟩, hread⟩, hnext⟩, hout⟩, hρ⟩, hp⟩, _⟩ := ok
  have D1 : (0 : ℝ) < n.D := by exact_mod_cast D0
  simp only [good, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_range] at g
  obtain ⟨g1, g2⟩ := g
  refine ⟨fun i hi => ?_, fun z hz x hx => ?_⟩
  · have a := (((eh i (by omega)).add (enc_const (-k.mid.getD i 0))).most hs).trans (Int.cast_le.2 (g1 i hi))
    push_cast at a; rw [sub_eq_add_neg]; exact a
  · have er := readA_true D0 hT hread lH hs eh
    set q := k.read.length with hq
    have lR : (readA n k H).length = q := by simp [readA, hq]
    set R := readA n k H with hR
    set N := max (longest H) (longest R) with hN
    obtain ⟨p1, p2⟩ := hp k.now (by simp)
    have p1' : (k.now.1 : ℝ) * k.now.2 = n.D := by exact_mod_cast p1
    obtain ⟨cx, hcx, near_x⟩ := middle (N := k.now.1) (a := k.now.2) p2 (t := n.D * x) (by rw [p1', abs_mul, abs_of_pos D1]; exact mul_le_of_le_one_right D1.le hx)
    have g := g2 cx hcx
    -- the symbols: those of before, the errors of the program, and the input
    let s1 : ℕ → ℝ := fun l => if l < N then s l else if l < N + q then (n.D * (z (l - N) - k.Φ n.D h (l - N))) / (k.ρ.getD (l - N) 0 : ℤ)
      else if l = N + q then (n.D * x - cx) / k.now.2 else 0
    have hs1 : ∀ l, |s1 l| ≤ 1 := by
      intro l; simp only [s1]; split_ifs with h1 h2 h3
      · exact hs l
      · exact (part (hz (l - N) (by omega))).1
      · exact (part near_x).1
      · simp
    have ag : ∀ i < N, s1 i = s i := fun i hi => by simp [s1, hi]
    have eh1 := eh.agree (le_max_left _ _ : longest H ≤ N) ag
    have er1 := er.agree (le_max_right _ _ : longest R ≤ N) ag
    have ex1 : Enc s1 (sym cx (N + q) k.now.2) (n.D * x) := enc_sym (by simpa [s1] using (part near_x).2)
    have ec1 : ∀ j < q, Enc s1 (sym 0 (N + j) (k.ρ.getD j 0 * (n.D : ℤ) ^ 4)) (n.D ^ 4 * (n.D * (z j - k.Φ n.D h j))) := fun j hj => by
      refine enc_sym ?_
      have e1 : ¬ (N + j < N) := by omega
      have e2 : N + j < N + q := by omega
      have e4 : N + j - N = j := by omega
      simp only [s1, e1, e2, e4, ite_true, ite_false]
      have := (part (hz j hj)).2
      push_cast at this ⊢
      linear_combination (n.D : ℝ) ^ 4 * this
    -- one step, with new symbols for what folds
    obtain ⟨s2, hs2, ag2, eh'⟩ := stepA_true (k := k) D0 Q0 hW hV lH hs1 eh1 ex1
    have lx : (sym cx (N + q) k.now.2).g.length = N + q + 1 := by simp [sym]
    have ag3 : ∀ i < N + q + 1, s2 i = s1 i := fun i hi => ag2 i (hi.trans_le (by rw [lx]; exact le_max_right _ _))
    have er2 := er1.agree ((le_max_right _ _ : longest R ≤ N).trans (by omega)) ag3
    have ex := ex1.agree lx.le ag3
    have ez : EncV s2 ((List.range q).map fun j => (at' R j).add (sym 0 (N + j) (k.ρ.getD j 0 * (n.D : ℤ) ^ 4))) (fun j => n.D ^ 5 * z j) := by
      refine encV_range fun j hj => ?_
      convert (er2 j (by omega)).add ((ec1 j hj).agree (by simp [sym]; omega) ag3) using 1
      ring
    set X := sym cx (N + q) k.now.2 with hX
    have ex2 : Enc s2 (X.mul X) (n.D * x * (n.D * x)) := ex.mul hs2 ex
    set Z := (List.range q).map fun j => (at' R j).add (sym 0 (N + j) (k.ρ.getD j 0 * (n.D : ℤ) ^ 4)) with hZ
    set t := AF.const ((n.D : ℤ) ^ 5) :: X.scale ((n.D : ℤ) ^ 4) :: (X.mul X).scale ((n.D : ℤ) ^ 3) :: ((X.mul X).mul X).scale ((n.D : ℤ) ^ 2) :: Z with ht
    have lt' : t.length = q + 4 := by simp [ht, hZ]
    have et : EncV s2 t (fun i => n.D ^ 5 * tools z x i) := by
      intro i hi
      match i with
      | 0 => have := enc_const (s := s2) ((n.D : ℤ) ^ 5); push_cast at this; simpa [at', ht, tools] using this
      | 1 =>
        show Enc s2 _ ((n.D : ℝ) ^ 5 * x)
        rw [show (n.D : ℝ) ^ 5 * x = (((n.D : ℤ) ^ 4 : ℤ) : ℝ) * (n.D * x) by push_cast; ring]; exact ex.scale _
      | 2 =>
        show Enc s2 _ ((n.D : ℝ) ^ 5 * x ^ 2)
        rw [show (n.D : ℝ) ^ 5 * x ^ 2 = (((n.D : ℤ) ^ 3 : ℤ) : ℝ) * (n.D * x * (n.D * x)) by push_cast; ring]; exact ex2.scale _
      | 3 =>
        show Enc s2 _ ((n.D : ℝ) ^ 5 * x ^ 3)
        rw [show (n.D : ℝ) ^ 5 * x ^ 3 = (((n.D : ℤ) ^ 2 : ℤ) : ℝ) * (n.D * x * (n.D * x) * (n.D * x)) by push_cast; ring]; exact (ex2.mul hs2 ex).scale _
      | i + 4 => simpa [at', ht, tools] using ez i (by simpa [ht] using hi)
    have en : ∀ j, Enc s2 (sumA (k.next.getD j []) t) (n.D ^ 11 * k.step n.D z x j) := fun j => by
      have a := enc_sum hs2 et (l := k.next.getD j []) (fun t ht => by rw [lt']; exact terms_in hnext j t ht)
      rw [sum_smul] at a; convert a using 1; rw [Wide.step]; field_simp
    have eo : Enc s2 (sumA k.out t) (n.D ^ 11 * k.answer n.D z x) := by
      have a := enc_sum hs2 et (l := k.out) (fun t ht => by rw [lt']; exact hout t ht)
      rw [sum_smul] at a; convert a using 1; rw [Wide.answer]; field_simp
    have lH' : (stepA n k H X).length = k.mid.length := by rw [stepA_length, lV]
    have er' := readA_true D0 hT hread lH' hs2 eh'
    have lR' : (readA n k (stepA n k H X)).length = q := by simp [readA, hq]
    simp only [passes, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_range] at g
    obtain ⟨g3, g4⟩ := g
    refine ⟨fun j hj => ?_, ?_⟩
    · have a := ((((er' j (by omega)).scale ((n.D : ℤ) ^ 6)).add ((en j).scale (-1))).most hs2).trans (Int.cast_le.2 (g3 j hj))
      push_cast at a
      have e : (n.D : ℝ) ^ 6 * (n.D ^ 5 * k.Φ n.D (n.step h x) j) + -1 * (n.D ^ 11 * k.step n.D z x j) =
          -(n.D ^ 10 * (n.D * (k.step n.D z x j - k.Φ n.D (n.step h x) j))) := by ring
      rw [e, abs_neg, abs_mul, abs_of_pos (by positivity : (0 : ℝ) < n.D ^ 10), mul_comm] at a
      exact le_of_mul_le_mul_right a (by positivity)
    · have a := ((((((enc_dot eh' (w := n.c) (by omega)).add (enc_const (n.off * n.D))).scale ((n.D : ℤ) ^ 9)).add (eo.scale (-1)))).most hs2).trans (Int.cast_le.2 g4)
      rw [dot_smul] at a
      push_cast at a
      have e : (n.D : ℝ) ^ 9 * (n.D * dot n.c (n.step h x) + n.off * n.D) + -1 * (n.D ^ 11 * k.answer n.D z x) =
          n.D ^ 10 * (n.D * (n.answer (n.step h x) - k.answer n.D z x)) := by
        rw [Net.answer]; field_simp; ring
      rw [e, abs_mul, abs_of_pos (by positivity : (0 : ℝ) < n.D ^ 10), mul_comm] at a
      have a := le_of_mul_le_mul_right a (by positivity)
      rw [abs_mul, abs_of_pos D1, mul_comm] at a
      exact (le_div_iff₀ D1).2 a

/-- The next input is in one of the pieces: one more step. -/
theorem one_more (ok : plain n k = true) {p : ℕ × ℤ} (hp : p ∈ k.old) {H : List AF} {s h : ℕ → ℝ} {x : ℝ} (lH : H.length = k.mid.length)
    (hs : ∀ i, |s i| ≤ 1) (eh : EncV s H fun i => n.D * h i) (hx : |x| ≤ 1) :
    ∃ cx ∈ middles p.1 p.2, ∃ s' : ℕ → ℝ, (∀ i, |s' i| ≤ 1) ∧ EncV s' (stepA n k H (sym cx (longest H) p.2)) fun i => n.D * n.step h x i := by
  simp only [plain, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, List.all_eq_true] at ok
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨D0, Q0⟩, lV⟩, hW⟩, hV⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, hall⟩, _⟩ := ok
  have D1 : (0 : ℝ) < n.D := by exact_mod_cast D0
  obtain ⟨p1, p2⟩ := hall p (List.mem_cons_of_mem _ hp)
  have p1' : (p.1 : ℝ) * p.2 = n.D := by exact_mod_cast p1
  obtain ⟨cx, hcx, near_x⟩ := middle (N := p.1) (a := p.2) p2 (t := n.D * x) (by rw [p1', abs_mul, abs_of_pos D1]; exact mul_le_of_le_one_right D1.le hx)
  let s1 : ℕ → ℝ := fun l => if l = longest H then (n.D * x - cx) / p.2 else s l
  have hs1 : ∀ l, |s1 l| ≤ 1 := fun l => by simp only [s1]; split_ifs; exacts [(part near_x).1, hs l]
  obtain ⟨s2, a, _, c⟩ := stepA_true (k := k) D0 Q0 hW hV lH hs1 (eh.agree le_rfl fun i hi => by simp [s1, hi.ne])
    (enc_sym (c := cx) (a := p.2) (i := longest H) (v := n.D * x) (by simpa [s1] using (part near_x).2))
  exact ⟨cx, hcx, s2, a, c⟩

theorem look_true (ok : plain n k = true) {ps : List (ℕ × ℤ)} (sub : ∀ p ∈ ps, p ∈ k.old) {H : List AF} {s h : ℕ → ℝ} (lH : H.length = k.mid.length)
    (hs : ∀ i, |s i| ≤ 1) (eh : EncV s H fun i => n.D * h i) (g : look n k ps H = true) {l : List ℝ} (ll : l.length = ps.length) (hl : ∀ x ∈ l, |x| ≤ 1) :
    Right n k (l.foldl n.step h) := by
  induction ps generalizing H s h l with
  | nil => rw [List.length_eq_zero_iff.1 ll]; exact good_true ok lH hs eh g
  | cons p ps ih => cases l with
    | nil => simp at ll
    | cons x l =>
      obtain ⟨cx, hcx, s', a, b⟩ := one_more ok (sub p (by simp)) lH hs eh (hl x (by simp))
      simp only [look, List.all_eq_true] at g
      refine ih (fun p hp => sub p (by simp [hp])) ?_ a b (g cx hcx) (by simpa using ll) fun x hx => hl x (by simp [hx])
      rw [stepA_length]; simp only [plain, Bool.and_eq_true, beq_iff_eq] at ok; tauto

/-- **What the checker accepts is true of the trained network, whatever the size of its memory**: every stream, and every number of exchanges of its
memory with that of any other past, told to the program or, if the program cannot see it, not told. -/
theorem wide_sound (ok : plain n k = true) {h0 : List ℤ} (l0 : h0.length = k.mid.length) (a : look n k k.old (whole k) = true)
    (b : early n k h0 = true) :
    Reading n.step n.answer (k.step n.D) (k.answer n.D) (k.Φ n.D) {x : ℝ | |x| ≤ 1} (reached n.step (point n.D h0) {x : ℝ | |x| ≤ 1}) (k.around n.D)
      (k.eps / n.D) := by
  have ok' := ok
  simp only [plain, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, List.all_eq_true] at ok'
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨D0, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, hρ⟩, _⟩, lo⟩ := ok'
  have D1 : (0 : ℝ) < n.D := by exact_mod_cast D0
  have all : ∀ h ∈ window n.step (point n.D h0) {x : ℝ | |x| ≤ 1} (k.box n.D) k.old.length, Right n k h := by
    rintro h (⟨b0, hb, l, ll, hl, rfl⟩ | ⟨l, ll, hl, rfl⟩)
    · let s : ℕ → ℝ := fun i => if i < k.mid.length then (n.D * b0 i - k.mid.getD i 0) / k.size.getD i 0 else 0
      refine look_true ok (fun _ hp => hp) (s := s) (by simp [whole]) (fun i => ?_) (encV_range fun i hi => enc_sym ?_) a ll hl
      · simp only [s]; split_ifs with hi
        · exact (part (hb i hi)).1
        · simp
      · simp only [s, hi, ite_true]; exact (part (hb i hi)).2
    · simp only [early, List.all_eq_true, List.mem_range] at b
      refine look_true ok (fun p hp => List.mem_of_mem_drop hp) (s := fun _ => 0) (by simpa using l0) (fun i => by simp) (fun i hi => ?_) (b _ ll) (by simp; omega) hl
      have hi' : i < h0.length := by simpa using hi
      have := enc_const (s := fun _ => 0) (h0.getD i 0)
      have e : (n.D : ℝ) * point n.D h0 i = (h0.getD i 0 : ℤ) := by simp only [point]; field_simp
      show Enc _ _ ((n.D : ℝ) * point n.D h0 i)
      rw [e]; simpa [at', List.getD, hi'] using this
  refine window_reading lo (fun h hh => (all h hh).1) (fun h _ j hj => ?_) (fun h hh z hz x hx => ((all h hh).2 z hz x hx).1)
    fun h hh z hz x hx => ((all h hh).2 z hz x hx).2
  rw [sub_self, mul_zero, abs_zero, List.getD_eq_getElem?_getD]
  rcases e : k.ρ[j]? with _ | r
  · simp
  · simpa [e] using hρ r (List.mem_of_getElem? e)

theorem starting_true (ok : plain n k = true) {h0 z0 : List ℤ} (st : starting n k h0 z0 = true) : point n.D z0 ∈ k.around n.D (point n.D h0) := by
  simp only [plain, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, List.all_eq_true] at ok
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨D0, _⟩, _⟩, _⟩, _⟩, _⟩, hT⟩, hread⟩, _⟩, _⟩, _⟩, _⟩, _⟩ := ok
  have D1 : (0 : ℝ) < n.D := by exact_mod_cast D0
  simp only [starting, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, List.all_eq_true, List.mem_range] at st
  obtain ⟨l0, st⟩ := st
  have eh : EncV (fun _ => 0) (h0.map .const) (fun i => n.D * point n.D h0 i) := fun i hi => by
    have hi' : i < h0.length := by simpa using hi
    have := enc_const (s := fun _ => 0) (h0.getD i 0)
    have e : (n.D : ℝ) * point n.D h0 i = (h0.getD i 0 : ℤ) := by simp only [point]; field_simp
    show Enc _ _ ((n.D : ℝ) * point n.D h0 i)
    rw [e]; simpa [at', List.getD, hi'] using this
  have hs : ∀ i : ℕ, |(fun _ => 0 : ℕ → ℝ) i| ≤ 1 := fun i => by simp
  have er := readA_true D0 hT hread (by simpa using l0) hs eh
  intro j hj
  have a := (((enc_const (s := fun _ => 0) (z0.getD j 0 * (n.D : ℤ) ^ 4)).add ((er j (by simpa [readA] using hj)).scale (-1))).most hs).trans (Int.cast_le.2 (st j hj))
  push_cast at a
  have e : (z0.getD j 0 : ℝ) * n.D ^ 4 + -1 * (n.D ^ 5 * k.Φ n.D (point n.D h0) j) = n.D ^ 4 * (n.D * (point n.D z0 j - k.Φ n.D (point n.D h0) j)) := by
    simp only [point]; field_simp; ring
  rw [e, abs_mul, abs_of_pos (by positivity : (0 : ℝ) < n.D ^ 4), mul_comm] at a
  exact le_of_mul_le_mul_right a (by positivity)

end Decompile

#print axioms Decompile.wide_sound
#print axioms Decompile.starting_true

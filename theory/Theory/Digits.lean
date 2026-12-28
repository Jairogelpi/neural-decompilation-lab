import Theory.Any
import Mathlib.Data.Nat.Log

/-!
# How many digits

`Decompile.every_copy` says that a copy exists. Here is the number of digits. `slope` and `big` are looked up once for each operation: a number of the network moved by `d` moves node `i` by `L i * d` at
most. So `log10 (L / eps)` digits are enough.

* `upto`: every network of operations, with memory or not (GRU, LSTM, transformer), for streams of up to `T` inputs. Nothing must close. A transformer has `T = 1`.
* `every_stream`: if the network also forgets, the same digits are enough for every length: those of the steps it takes to forget.
-/

open Real Finset

namespace Any

/-! ## The copy with `k` digits -/

/-- The first `k` digits of a number. -/
def cut (k : ℕ) (q : ℚ) : ℚ := ⌊q * 10 ^ k⌋ / 10 ^ k

theorem cut_near (k : ℕ) (q : ℚ) : |q - cut k q| ≤ 1 / 10 ^ k := by
  have p : (0 : ℚ) < 10 ^ k := by positivity
  have e : q - cut k q = Int.fract (q * 10 ^ k) / 10 ^ k := by unfold cut Int.fract; field_simp
  rw [e, abs_of_nonneg (div_nonneg (Int.fract_nonneg _) p.le)]
  exact div_le_div_of_nonneg_right (Int.fract_lt_one _).le p.le

def Op.copy (k : ℕ) : Op → Op
  | .look t w => .look t (w.map (cut k))
  | .lin a b => .lin (a.map fun p => (p.1, cut k p.2)) (cut k b)
  | o => o

def Net.copy (k : ℕ) (N : Net) : Net := { N with ops := N.ops.map (Op.copy k) }

/-! ## What each operation needs -/

/-- An attention looks at something, and a norm has right numbers. -/
def Op.wf : Op → Prop
  | .mean a => a ≠ []
  | .norm a k c s q => k ∈ a ∧ 0 < s ∧ s * s ≤ c ∧ 0 ≤ q ∧ (a.length : ℚ) ≤ q * q
  | _ => True

/-- How much an operation moves, if each number of the network moves by 1 and node `i` by `L i`. -/
def slope (L B : ℕ → ℚ) : Op → ℚ
  | .real _ => 0
  | .look _ _ => 1
  | .lin a _ => (a.map fun p => (|p.2| + 1) * L p.1 + B p.1).sum + 1
  | .mul i j => L i * B j + B i * L j
  | .relu i => L i
  | .tanh i => L i
  | .sig i => L i
  | .mix g o d => max (L o) (L d + 2 * L g * (B o + B d))
  | .cell f i c g => max (L c) (2 * L f * B c + (1 + Qrnn.up (B f)) * (L g + 2 * L i * B g))
  | .mean a => top L (a.map Prod.snd) + 4 * top L (a.map Prod.fst) * top B (a.map Prod.snd)
  | .norm a k _ s q => (L k + q * top L a) / s

/-- How large it can be, in the network and in the copy. -/
def big (B : ℕ → ℚ) : Op → ℚ
  | .real _ => 1
  | .look _ w => (w.map fun v => |v|).sum + 1
  | .lin a b => (a.map fun p => (|p.2| + 1) * B p.1).sum + |b| + 1
  | .mul i j => B i * B j
  | .relu i => B i
  | .tanh _ => 1
  | .sig _ => 1
  | .mix _ o d => max (B o) (B d)
  | .cell f _ c g => max (B c) ((1 + Qrnn.up (B f)) * B g)
  | .mean a => top B (a.map Prod.snd)
  | .norm _ _ _ _ q => q

variable {L B : ℕ → ℚ} {d : ℚ}

theorem top_mul (hd : 0 ≤ d) : ∀ l : List ℕ, top (fun i => L i * d) l = top L l * d
  | [] => by simp [top]
  | i :: l => by simp only [top, top_mul hd l]; rw [max_mul_of_nonneg _ _ hd]

theorem linE_copy {k : ℕ} (hk : (1 : ℚ) / 10 ^ k = d) (hd : 0 ≤ d) (h1 : d ≤ 1) : ∀ {a : List (ℕ × ℚ)}, (∀ i ∈ a.map Prod.fst, 0 ≤ L i ∧ 0 ≤ B i) →
    linE (fun i => L i * d) B a (a.map fun p => (p.1, cut k p.2)) ≤ (a.map fun p => (|p.2| + 1) * L p.1 + B p.1).sum * d
  | [], _ => by simp [linE]
  | p :: l, h => by
    have ih := linE_copy hk hd h1 (a := l) fun i hi => h i (by simp only [List.map_cons, List.mem_cons]; exact Or.inr hi)
    obtain ⟨l0, b0⟩ := h p.1 (by simp)
    have c := cut_near k p.2
    rw [hk] at c
    have c' : |cut k p.2| ≤ |p.2| + 1 := by
      have := abs_sub_abs_le_abs_sub (cut k p.2) p.2; rw [abs_sub_comm] at this; linarith
    simp only [List.map_cons, List.sum_cons, linE]
    have a1 := mul_le_mul_of_nonneg_right c' (mul_nonneg l0 hd)
    have a2 := mul_le_mul_of_nonneg_right c b0
    nlinarith

theorem linB_copy {k : ℕ} (h1 : (1 : ℚ) / 10 ^ k ≤ 1) : ∀ {a : List (ℕ × ℚ)}, (∀ i ∈ a.map Prod.fst, 0 ≤ B i) →
    linB B a ≤ (a.map fun p => (|p.2| + 1) * B p.1).sum ∧ linB B (a.map fun p => (p.1, cut k p.2)) ≤ (a.map fun p => (|p.2| + 1) * B p.1).sum
  | [], _ => by simp [linB]
  | p :: l, h => by
    have ih := linB_copy h1 (a := l) fun i hi => h i (by simp only [List.map_cons, List.mem_cons]; exact Or.inr hi)
    have b0 := h p.1 (by simp)
    have c := (cut_near k p.2).trans h1
    have c' : |cut k p.2| ≤ |p.2| + 1 := by
      have := abs_sub_abs_le_abs_sub (cut k p.2) p.2; rw [abs_sub_comm] at this; linarith
    simp only [List.map_cons, List.sum_cons, linB]
    have a1 := mul_le_mul_of_nonneg_right c' b0
    exact ⟨by nlinarith [ih.1], by nlinarith [ih.2]⟩

theorem kap_small {x : ℚ} (h0 : 0 ≤ x) (h1 : x ≤ 1) : Qrnn.kap x ≤ 2 * x := by unfold Qrnn.kap; nlinarith

/-- **With `d` small, the rule of each operation says yes to the copy.** -/
theorem ok_copy {n k : ℕ} {o : Op} (hw : o.wf) (hk : (1 : ℚ) / 10 ^ k = d) (h : ∀ i ∈ o.refs, 0 ≤ L i ∧ 0 ≤ B i ∧ 2 * L i * d ≤ 1)
    (hL : slope L B o ≤ L n) (hB : big B o ≤ B n) : ok (fun i => L i * d) B (fun _ => 0) n o (o.copy k) = true := by
  have hd : 0 ≤ d := by rw [← hk]; positivity
  have h1 : d ≤ 1 := by rw [← hk, div_le_one (by positivity)]; exact one_le_pow₀ (by norm_num)
  have mono : ∀ {z}, z ≤ L n → z * d ≤ L n * d := fun hz => mul_le_mul_of_nonneg_right hz hd
  cases o with
  | real t =>
    simp only [slope, big] at hL hB
    simp only [ok, Op.copy, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq]
    exact ⟨⟨trivial, mul_nonneg hL hd⟩, by linarith⟩
  | look t w =>
    simp only [slope, big] at hL hB
    have s0 : ∀ v ∈ w, |v| ≤ (w.map fun v => |v|).sum := fun v hv =>
      List.single_le_sum (by simp only [List.mem_map]; rintro _ ⟨u, -, rfl⟩; exact abs_nonneg u) _ (List.mem_map_of_mem hv)
    have s1 : 0 ≤ (w.map fun v => |v|).sum := List.sum_nonneg (by simp only [List.mem_map]; rintro _ ⟨u, -, rfl⟩; exact abs_nonneg u)
    simp only [ok, Op.copy, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, List.all_eq_true, List.length_map]
    refine ⟨⟨⟨⟨trivial, trivial⟩, mul_nonneg (by linarith) hd⟩, by linarith⟩, fun p hp => ?_⟩
    rw [List.zip_map_right, List.mem_map] at hp
    obtain ⟨⟨u, u'⟩, hu, rfl⟩ := hp
    have e : u = u' := by
      obtain ⟨i, hi, e⟩ := List.mem_iff_getElem.1 hu
      simp only [List.getElem_zip, Prod.mk.injEq] at e; exact e.1.symm.trans e.2
    subst e
    have := s0 u (List.of_mem_zip hu).1
    have c := cut_near k u
    rw [hk] at c
    have := abs_sub_abs_le_abs_sub (cut k u) u
    rw [abs_sub_comm] at this
    simp only [Prod.map, id]
    exact ⟨⟨by nlinarith, by linarith⟩, by linarith⟩
  | lin a b =>
    simp only [slope, big] at hL hB
    simp only [Op.refs] at h
    have e := linE_copy hk hd h1 (a := a) fun i hi => ⟨(h i hi).1, (h i hi).2.1⟩
    have b' := linB_copy (k := k) (hk.trans_le h1) (a := a) fun i hi => (h i hi).2.1
    have c := cut_near k b
    rw [hk] at c
    have := abs_sub_abs_le_abs_sub (cut k b) b
    rw [abs_sub_comm] at this
    have m := mono hL
    simp only [ok, Op.copy, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, List.map_map]
    exact ⟨⟨⟨rfl, by linarith⟩, by linarith [b'.1]⟩, by linarith [b'.2]⟩
  | mul i j =>
    simp only [slope, big] at hL hB
    have m := mono hL
    simp only [ok, Op.copy, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq]
    exact ⟨⟨⟨trivial, trivial⟩, by linarith⟩, by linarith⟩
  | relu i =>
    simp only [slope, big] at hL hB
    have m := mono hL
    simp only [ok, Op.copy, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq]
    exact ⟨⟨trivial, by linarith⟩, by linarith⟩
  | tanh i =>
    simp only [slope, big] at hL hB
    have m := mono hL
    simp only [ok, Op.copy, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq]
    exact ⟨⟨trivial, by linarith⟩, by linarith⟩
  | sig i =>
    simp only [slope, big] at hL hB
    have m := mono hL
    have := mul_nonneg (h i (by simp [Op.refs])).1 hd
    simp only [ok, Op.copy, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq]
    exact ⟨⟨trivial, by linarith⟩, by linarith⟩
  | mix g o e =>
    simp only [slope, big] at hL hB
    obtain ⟨g0, -, g2⟩ := h g (by simp [Op.refs])
    obtain ⟨-, o1, -⟩ := h o (by simp [Op.refs])
    obtain ⟨-, e1, -⟩ := h e (by simp [Op.refs])
    have m1 := mono ((le_max_left _ _).trans hL)
    have m2 := mono ((le_max_right _ _).trans hL)
    have gd := mul_nonneg g0 hd
    have κ := mul_le_mul_of_nonneg_right (kap_small gd (by linarith)) (add_nonneg o1 e1)
    simp only [ok, Op.copy, keep, ite_true, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq]
    exact ⟨⟨⟨⟨trivial, trivial⟩, trivial⟩, by linarith⟩, Or.inl ⟨⟨⟨m1, (le_max_left _ _).trans hB⟩, by nlinarith⟩, by linarith [(le_max_right _ _).trans hB]⟩⟩
  | cell f i c g =>
    simp only [slope, big] at hL hB
    obtain ⟨f0, f1, f2⟩ := h f (by simp [Op.refs])
    obtain ⟨i0, -, i2⟩ := h i (by simp [Op.refs])
    obtain ⟨-, c1, -⟩ := h c (by simp [Op.refs])
    obtain ⟨-, g1, -⟩ := h g (by simp [Op.refs])
    have m1 := mono ((le_max_left _ _).trans hL)
    have m2 := mono ((le_max_right _ _).trans hL)
    have fd := mul_nonneg f0 hd
    have id := mul_nonneg i0 hd
    have κ := mul_le_mul_of_nonneg_right (kap_small fd (by linarith)) c1
    have κ' := mul_le_mul_of_nonneg_right (kap_small id (by linarith)) g1
    have u : (0 : ℚ) ≤ 1 + Qrnn.up (B f) := by
      have : (0 : ℝ) < Qrnn.up (B f) := (exp_pos _).trans_le (Qrnn.exp_up (B f))
      have : (0 : ℚ) < Qrnn.up (B f) := by exact_mod_cast this
      linarith
    have κ'' := mul_le_mul_of_nonneg_left (add_le_add_right κ' (L g * d)) u
    simp only [ok, Op.copy, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, add_zero]
    exact ⟨⟨⟨⟨⟨⟨⟨⟨⟨trivial, trivial⟩, trivial⟩, trivial⟩, by linarith⟩, by linarith⟩, m1⟩, (le_max_left _ _).trans hB⟩, by nlinarith⟩, (le_max_right _ _).trans hB⟩
  | mean a =>
    simp only [slope, big] at hL hB
    simp only [Op.wf] at hw
    have m := mono hL
    have t0 := top_nonneg L (a.map Prod.fst)
    have small : 2 * top L (a.map Prod.fst) * d ≤ 1 := by
      have : ∀ l : List ℕ, (∀ i ∈ l, 2 * L i * d ≤ 1) → 2 * top L l * d ≤ 1 := by
        intro l; induction l with
        | nil => intro _; simp [top]
        | cons i l ih =>
          intro hl
          simp only [top]
          rcases max_choice (L i) (top L l) with c | c <;> rw [c]
          · exact hl i (by simp)
          · exact ih fun j hj => hl j (by simp [hj])
      exact this _ fun i hi => (h i (List.mem_append_left _ hi)).2.2
    have td := mul_nonneg t0 hd
    have κ := mul_le_mul_of_nonneg_right (kap_small (x := 2 * (top L (a.map Prod.fst) * d)) (by linarith) (by linarith)) (top_nonneg B (a.map Prod.snd))
    simp only [ok, Op.copy, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, Bool.not_eq_true', List.isEmpty_eq_false_iff, top_mul hd]
    exact ⟨⟨⟨⟨trivial, hw⟩, by linarith⟩, by nlinarith⟩, by linarith⟩
  | norm a i c s q =>
    simp only [slope, big] at hL hB
    obtain ⟨w1, w2, w3, w4, w5⟩ := hw
    have m := mono hL
    simp only [ok, Op.copy, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, List.contains_iff_mem, top_mul hd]
    refine ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨trivial, trivial⟩, trivial⟩, trivial⟩, trivial⟩, w1⟩, w2⟩, w3⟩, w4⟩, w5⟩, ?_⟩, by linarith⟩
    rw [add_zero, show (L i * d + q * (top L a * d)) / s = (L i + q * top L a) / s * d by ring]
    exact m

/-! ## The slopes of a whole network, one look at each operation -/

/-- The network is well made: each operation looks back, and the memory is read from a node that exists. -/
def Net.Made (N : Net) : Prop :=
  (∀ i < N.ops.size, (N.ops.getD i (.real 0)).wf ∧ ∀ j ∈ (N.ops.getD i (.real 0)).refs, j < N.m + i) ∧ (∀ j < N.m, N.next.getD j 0 < N.m + N.ops.size) ∧ ∀ o ∈ N.out, o < N.m + N.ops.size

/-- From the slope and the size of each number of the memory, those of the first `i` operations. -/
def fill (N : Net) (M : ℕ → ℚ × ℚ) : ℕ → ℕ → ℚ × ℚ
  | 0 => M
  | i + 1 => Function.update (fill N M i) (N.m + i) (slope (fun j => (fill N M i j).1) (fun j => (fill N M i j).2) (N.ops.getD i (.real 0)), big (fun j => (fill N M i j).2) (N.ops.getD i (.real 0)))

/-- The slopes and the sizes at step `t`, from a memory that is the same in both and at most `b`. -/
def slopes (N : Net) (b : ℕ → ℚ) : ℕ → ℕ → ℚ × ℚ
  | 0 => fill N (fun j => (0, b j)) N.ops.size
  | t + 1 => fill N (fun j => slopes N b t (N.next.getD j 0)) N.ops.size

/-- **The number of digits**: `log10` of the largest slope in `T` steps, over the error. -/
def digits (N : Net) (b : ℕ → ℚ) (T : ℕ) (eps : ℚ) : ℕ :=
  Nat.clog 10 ⌈(2 + 1 / eps) * top (fun t => top (fun i => (slopes N b t i).1) (List.range (N.m + N.ops.size))) (List.range T)⌉₊

theorem top_congr {f g : ℕ → ℚ} : ∀ {l : List ℕ}, (∀ i ∈ l, f i = g i) → top f l = top g l
  | [], _ => rfl
  | i :: l, h => by simp only [top]; rw [h i (by simp), top_congr fun j hj => h j (by simp [hj])]

theorem slope_congr {L L' B B' : ℕ → ℚ} {o : Op} (h : ∀ j ∈ o.refs, L j = L' j ∧ B j = B' j) : slope L B o = slope L' B' o ∧ big B o = big B' o := by
  cases o <;> simp only [Op.refs] at h <;> simp only [slope, big]
  case real => simp
  case look => simp
  case lin a b =>
    constructor
    · congr 2; refine List.map_congr_left fun p hp => ?_
      rw [(h p.1 (List.mem_map_of_mem hp)).1, (h p.1 (List.mem_map_of_mem hp)).2]
    · congr 3; refine List.map_congr_left fun p hp => ?_
      rw [(h p.1 (List.mem_map_of_mem hp)).2]
  case mean a =>
    rw [top_congr fun i hi => (h i (List.mem_append_right _ hi)).1, top_congr fun i hi => (h i (List.mem_append_left _ hi)).1, top_congr fun i hi => (h i (List.mem_append_right _ hi)).2]
    simp
  case norm a k c s q =>
    rw [top_congr (l := a) fun i hi => (h i (List.mem_cons_of_mem _ hi)).1, (h k (by simp)).1]
    simp
  all_goals simp only [List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq] at h; simp [h]

theorem up_nonneg (M : ℚ) : 0 ≤ Qrnn.up M := by
  have : (0 : ℝ) ≤ Qrnn.up M := (exp_pos _).le.trans (Qrnn.exp_up M)
  exact_mod_cast this

theorem slope_nonneg {o : Op} (hw : o.wf) (h : ∀ j ∈ o.refs, 0 ≤ L j ∧ 0 ≤ B j) : 0 ≤ slope L B o ∧ 0 ≤ big B o := by
  cases o <;> simp only [Op.refs] at h <;> simp only [slope, big]
  case real => simp
  case look t w => exact ⟨zero_le_one, add_nonneg (List.sum_nonneg (by simp only [List.mem_map]; rintro _ ⟨u, -, rfl⟩; exact abs_nonneg u)) zero_le_one⟩
  case lin a b =>
    constructor
    · refine add_nonneg (List.sum_nonneg ?_) zero_le_one
      simp only [List.mem_map]; rintro _ ⟨p, hp, rfl⟩
      have := h p.1 (List.mem_map_of_mem hp)
      exact add_nonneg (mul_nonneg (by positivity) this.1) this.2
    · refine add_nonneg (add_nonneg (List.sum_nonneg ?_) (abs_nonneg _)) zero_le_one
      simp only [List.mem_map]; rintro _ ⟨p, hp, rfl⟩
      exact mul_nonneg (by positivity) (h p.1 (List.mem_map_of_mem hp)).2
  case mean a => exact ⟨add_nonneg (top_nonneg _ _) (mul_nonneg (mul_nonneg (by norm_num) (top_nonneg _ _)) (top_nonneg _ _)), top_nonneg _ _⟩
  case norm a k c s q => exact ⟨div_nonneg (add_nonneg (h k (by simp)).1 (mul_nonneg hw.2.2.2.1 (top_nonneg _ _))) hw.2.1.le, hw.2.2.2.1⟩
  all_goals simp only [List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq] at h
  case mul => exact ⟨add_nonneg (mul_nonneg h.1.1 h.2.2) (mul_nonneg h.1.2 h.2.1), mul_nonneg h.1.2 h.2.2⟩
  case relu => exact h
  case tanh => exact ⟨h.1, zero_le_one⟩
  case sig => exact ⟨h.1, zero_le_one⟩
  case mix => exact ⟨h.2.1.1.trans (le_max_left _ _), h.2.1.2.trans (le_max_left _ _)⟩
  case cell => exact ⟨h.2.2.1.1.trans (le_max_left _ _), h.2.2.1.2.trans (le_max_left _ _)⟩

variable {N : Net} {M : ℕ → ℚ × ℚ}

theorem fill_old (i : ℕ) {j : ℕ} (hj : j < N.m) : fill N M i j = M j := by
  induction i with
  | zero => rfl
  | succ i ih => rw [fill, Function.update_of_ne (by omega), ih]

theorem fill_stays {i n j : ℕ} (hj : j < N.m + i) (h : i ≤ n) : fill N M n j = fill N M i j := by
  induction n, h using Nat.le_induction with
  | base => rfl
  | succ n hn ih => rw [fill, Function.update_of_ne (by omega), ih]

theorem fill_new (hN : N.Made) {i : ℕ} (hi : i < N.ops.size) :
    fill N M N.ops.size (N.m + i) = (slope (fun j => (fill N M N.ops.size j).1) (fun j => (fill N M N.ops.size j).2) (N.ops.getD i (.real 0)), big (fun j => (fill N M N.ops.size j).2) (N.ops.getD i (.real 0))) := by
  rw [fill_stays (i := i + 1) (by omega) hi, fill, Function.update_self]
  have := slope_congr (o := N.ops.getD i (.real 0)) (L := fun j => (fill N M i j).1) (L' := fun j => (fill N M N.ops.size j).1) (B := fun j => (fill N M i j).2) (B' := fun j => (fill N M N.ops.size j).2)
    fun j hj => by rw [fill_stays (M := M) ((hN.1 i hi).2 j hj) hi.le]; exact ⟨rfl, rfl⟩
  rw [this.1, this.2]

theorem fill_nonneg (hN : N.Made) (h : ∀ j < N.m, 0 ≤ (M j).1 ∧ 0 ≤ (M j).2) : ∀ k < N.m + N.ops.size, 0 ≤ (fill N M N.ops.size k).1 ∧ 0 ≤ (fill N M N.ops.size k).2 := by
  intro k
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    intro hk
    rcases lt_or_ge k N.m with c | c
    · rw [fill_old _ c]; exact h k c
    · obtain ⟨i, rfl⟩ := Nat.exists_eq_add_of_le c
      have hi : i < N.ops.size := by omega
      rw [fill_new hN hi]
      exact slope_nonneg (hN.1 i hi).1 fun j hj => ih j ((hN.1 i hi).2 j hj) (((hN.1 i hi).2 j hj).trans hk)

theorem slopes_nonneg (hN : N.Made) {b : ℕ → ℚ} (hb : ∀ j < N.m, 0 ≤ b j) : ∀ t, ∀ k < N.m + N.ops.size, 0 ≤ (slopes N b t k).1 ∧ 0 ≤ (slopes N b t k).2
  | 0 => fill_nonneg hN fun j hj => ⟨le_rfl, hb j hj⟩
  | t + 1 => fill_nonneg hN fun j hj => slopes_nonneg hN hb t _ (hN.2.1 j hj)

/-! ## The theorems -/

/-- A run: each step from the memory that the step before left. -/
def Goes (N : Net) (x : ℕ → ℕ → ℕ) (y s v : ℕ → ℕ → ℝ) : Prop :=
  ∀ t, Step N (fun _ => 0) (x t) (y t) (s t) (v t) ∧ ∀ j < N.m, s (t + 1) j = v t (N.next.getD j 0)

theorem refs_copy (k : ℕ) (o : Op) : (o.copy k).refs = o.refs := by cases o <;> simp [Op.copy, Op.refs, List.map_map, Function.comp_def]

theorem wf_copy (k : ℕ) {o : Op} : o.wf → (o.copy k).wf := by cases o <;> exact id

theorem getD_copy (N : Net) (k i : ℕ) : (N.copy k).ops.getD i (.real 0) = (N.ops.getD i (.real 0)).copy k := by
  simp only [Net.copy, Array.getD_eq_getD_getElem?, Array.getElem?_map]
  cases N.ops[i]? <;> rfl

theorem near_digits (hN : N.Made) {b : ℕ → ℚ} {k T : ℕ} (hb : ∀ j < N.m, 0 ≤ b j)
    (hk : ∀ t < T, ∀ i < N.m + N.ops.size, 2 * (slopes N b t i).1 ≤ 10 ^ k) {x : ℕ → ℕ → ℕ} {y s v s' v' : ℕ → ℕ → ℝ} (hy : ∀ t i, |y t i| ≤ 1)
    (goes : Goes N x y s v) (goes' : Goes (N.copy k) x y s' v') (same : ∀ j < N.m, s 0 j = s' 0 j ∧ |s 0 j| ≤ b j) :
    ∀ t < T, ∀ i < N.m + N.ops.size, Nr (fun i => (slopes N b t i).1 * (1 / 10 ^ k)) (fun i => (slopes N b t i).2) (v t) (v' t) i := by
  have size : N.ops.size = (N.copy k).ops.size := by simp [Net.copy]
  have p : (0 : ℚ) < 10 ^ k := by positivity
  -- one step, whatever the slopes of the memory are
  have one : ∀ t < T, (∀ j < N.m, Nr (fun i => (slopes N b t i).1 * (1 / 10 ^ k)) (fun i => (slopes N b t i).2) (s t) (s' t) j) →
      ∀ i < N.m + N.ops.size, Nr (fun i => (slopes N b t i).1 * (1 / 10 ^ k)) (fun i => (slopes N b t i).2) (v t) (v' t) i := by
    intro t ht old
    have pos := slopes_nonneg hN hb t
    refine nodes (η := fun _ => 0) (N := N) (P := N.copy k) rfl size (fun i hi => ⟨⟨mul_nonneg (pos i hi).1 (by positivity), (pos i hi).2⟩, le_rfl⟩) (fun i hi => ⟨(hN.1 i hi).2, ?_⟩) (hy t) (goes t).1
      (by simpa using (goes' t).1) old
    rw [getD_copy]
    obtain ⟨M, hM⟩ : ∃ M, slopes N b t = fill N M N.ops.size := by cases t <;> exact ⟨_, rfl⟩
    have new := fill_new (M := M) hN hi
    rw [← hM] at new
    refine ok_copy (L := fun i => (slopes N b t i).1) (hN.1 i hi).1 rfl (fun j hj => ?_) (by rw [new]) (by rw [new])
    have hj' : j < N.m + N.ops.size := ((hN.1 i hi).2 j hj).trans (by omega)
    exact ⟨(pos j hj').1, (pos j hj').2, by rw [mul_one_div, div_le_one p]; exact hk t ht j hj'⟩
  intro t
  induction t with
  | zero =>
    intro ht
    refine one 0 ht fun j hj => ?_
    obtain ⟨e, h⟩ := same j hj
    unfold Nr
    beta_reduce
    rw [slopes, fill_old _ hj, ← e]
    simpa using h
  | succ t ih =>
    intro ht
    refine one (t + 1) ht fun j hj => ?_
    have := ih (by omega) _ (hN.2.1 j hj)
    unfold Nr at this ⊢
    beta_reduce
    rw [(goes t).2 j hj, (goes' t).2 j hj, slopes, fill_old _ hj]
    exact this

theorem digits_enough (hN : N.Made) {b : ℕ → ℚ} (hb : ∀ j < N.m, 0 ≤ b j) {T k : ℕ} {eps : ℚ} (h0 : 0 < eps) (hk : digits N b T eps ≤ k) :
    ∀ t < T, ∀ i < N.m + N.ops.size, 2 * (slopes N b t i).1 ≤ 10 ^ k ∧ (slopes N b t i).1 * (1 / 10 ^ k) ≤ eps := by
  intro t ht i hi
  have a : (slopes N b t i).1 ≤ top (fun t => top (fun i => (slopes N b t i).1) (List.range (N.m + N.ops.size))) (List.range T) :=
    (le_top (fun i => (slopes N b t i).1) (List.mem_range.2 hi)).trans (le_top (fun t => top (fun i => (slopes N b t i).1) (List.range (N.m + N.ops.size))) (List.mem_range.2 ht))
  have pos := (slopes_nonneg hN hb t i hi).1
  have e0 : 0 < 1 / eps := by positivity
  have c : (2 + 1 / eps) * (slopes N b t i).1 ≤ 10 ^ k := by
    refine (mul_le_mul_of_nonneg_left a (by linarith)).trans ((Nat.le_ceil _).trans ?_)
    have : ⌈(2 + 1 / eps) * top (fun t => top (fun i => (slopes N b t i).1) (List.range (N.m + N.ops.size))) (List.range T)⌉₊ ≤ 10 ^ k :=
      (Nat.le_pow_clog (by norm_num) _).trans (Nat.pow_le_pow_right (by norm_num) hk)
    exact_mod_cast this
  have p : (0 : ℚ) < 10 ^ k := by positivity
  constructor
  · nlinarith
  · have : 1 / eps * (slopes N b t i).1 ≤ 10 ^ k := by nlinarith
    rw [one_div, inv_mul_le_iff₀ h0] at this
    rw [mul_one_div, div_le_iff₀ p]; exact this

/-- **Every network, and how many digits.** Any network of these operations, with memory or not. The copy with `digits N b T eps` digits, or more, is within `eps` in every answer, for every stream of up to
`T` inputs and every start of the memory of size `b`. Nothing about the loop is asked. -/
theorem upto (hN : N.Made) {b : ℕ → ℚ} (hb : ∀ j < N.m, 0 ≤ b j) {T k : ℕ} {eps : ℚ} (h0 : 0 < eps) (hk : digits N b T eps ≤ k) {x : ℕ → ℕ → ℕ} {y s v s' v' : ℕ → ℕ → ℝ}
    (hy : ∀ t i, |y t i| ≤ 1) (goes : Goes N x y s v) (goes' : Goes (N.copy k) x y s' v') (same : ∀ j < N.m, s 0 j = s' 0 j ∧ |s 0 j| ≤ b j) :
    ∀ t < T, ∀ o ∈ N.out, |v t o - v' t o| ≤ eps := by
  intro t ht o ho
  have hd := digits_enough hN hb h0 hk
  have := (near_digits hN hb (fun t ht i hi => (hd t ht i hi).1) hy goes goes' same t ht o (hN.2.2 o ho)).1
  exact this.trans (by exact_mod_cast (hd t ht o (hN.2.2 o ho)).2)

/-! ### Every length, if the network forgets -/

theorem ev_congr {x : ℕ → ℕ} {y v v' : ℕ → ℝ} {o : Op} (h : ∀ j ∈ o.refs, v j = v' j) : ev x y v o = ev x y v' o := by
  cases o <;> simp only [Op.refs] at h <;> simp only [ev]
  case lin a b => congr 2; exact List.map_congr_left fun p hp => by rw [h p.1 (List.mem_map_of_mem hp)]
  case mean a =>
    have h1 : ∀ p ∈ a, v p.1 = v' p.1 := fun p hp => h _ (List.mem_append_left _ (List.mem_map_of_mem hp))
    have h2 : ∀ p ∈ a, v p.2 = v' p.2 := fun p hp => h _ (List.mem_append_right _ (List.mem_map_of_mem hp))
    rw [List.map_congr_left fun p hp => by rw [h1 p hp, h2 p hp], List.map_congr_left (f := fun p : ℕ × ℕ => rexp (v p.1)) fun p hp => by rw [h1 p hp]]
  case norm a k c s q =>
    rw [h k (by simp), List.map_congr_left fun j hj => by rw [h j (List.mem_cons_of_mem _ hj)]]
  all_goals simp only [List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq] at h; simp [h]

/-- The nodes of a step, one after another. -/
noncomputable def play (N : Net) (x : ℕ → ℕ) (y s : ℕ → ℝ) : ℕ → ℕ → ℝ
  | 0 => s
  | i + 1 => Function.update (play N x y s i) (N.m + i) (ev x y (play N x y s i) (N.ops.getD i (.real 0)))

theorem play_stays {x : ℕ → ℕ} {y s : ℕ → ℝ} {i n j : ℕ} (hj : j < N.m + i) (h : i ≤ n) : play N x y s n j = play N x y s i j := by
  induction n, h using Nat.le_induction with
  | base => rfl
  | succ n hn ih => rw [play, Function.update_of_ne (by omega), ih]

theorem play_step (hN : N.Made) (x : ℕ → ℕ) (y s : ℕ → ℝ) : Step N (fun _ => 0) x y s (play N x y s N.ops.size) := by
  refine ⟨fun j hj => play_stays (i := 0) (by omega) (Nat.zero_le _), fun i hi => ?_⟩
  rw [play_stays (i := i + 1) (by omega) hi, play, Function.update_self,
    ev_congr (v := play N x y s N.ops.size) (v' := play N x y s i) fun j hj => play_stays ((hN.1 i hi).2 j hj) hi.le, sub_self, abs_zero]

/-- A network runs from any memory. -/
theorem exists_goes (hN : N.Made) (x : ℕ → ℕ → ℕ) (y : ℕ → ℕ → ℝ) (s0 : ℕ → ℝ) : ∃ s v, Goes N x y s v ∧ s 0 = s0 := by
  let s : ℕ → ℕ → ℝ := fun t => Nat.rec s0 (fun t m j => play N (x t) (y t) m N.ops.size (N.next.getD j 0)) t
  exact ⟨s, fun t => play N (x t) (y t) (s t) N.ops.size, fun t => ⟨play_step hN _ _ _, fun j _ => rfl⟩, rfl⟩

/-- After `w + 1` inputs, whatever the memory was at the start, the answers differ by `δ` at most. -/
def Net.Forgets (N : Net) (b : ℕ → ℚ) (w : ℕ) (δ : ℝ) : Prop :=
  ∀ (x : ℕ → ℕ → ℕ) (y s v s' v' : ℕ → ℕ → ℝ), (∀ t i, |y t i| ≤ 1) → Goes N x y s v → Goes N x y s' v' → (∀ j < N.m, |s 0 j| ≤ b j) → (∀ j < N.m, |s' 0 j| ≤ b j) → ∀ o ∈ N.out, |v w o - v' w o| ≤ δ

/-- **Every stream.** If the memory stays in its box (`stays`, one look at each operation) and the network forgets, the digits for `w + 1` steps are enough for every length, and after ANY change of the
memory of the network or of the copy inside the box. -/
theorem every_stream (hN : N.Made) {b : ℕ → ℚ} (hb : ∀ j < N.m, 0 ≤ b j) (stays : ∀ j < N.m, (slopes N b 0 (N.next.getD j 0)).2 ≤ b j) {w k : ℕ} {δ : ℝ} (forgets : N.Forgets b w δ)
    {eps : ℚ} (h0 : 0 < eps) (hk : digits N b (w + 1) eps ≤ k) {x : ℕ → ℕ → ℕ} {y s v s' v' : ℕ → ℕ → ℝ} (hy : ∀ t i, |y t i| ≤ 1) (goes : Goes N x y s v) (goes' : Goes (N.copy k) x y s' v')
    (h1 : ∀ j < N.m, |s 0 j| ≤ b j) (h2 : ∀ j < N.m, |s' 0 j| ≤ b j) : ∀ t, w ≤ t → ∀ o ∈ N.out, |v t o - v' t o| ≤ δ + eps := by
  have hd := digits_enough hN hb h0 hk
  -- both memories stay in the box
  have shift : ∀ {N : Net} {s v : ℕ → ℕ → ℝ} (a : ℕ), Goes N x y s v → Goes N (fun t => x (a + t)) (fun t => y (a + t)) (fun t => s (a + t)) fun t => v (a + t) := fun a g t => g (a + t)
  have box' : ∀ t, ∀ j < N.m, |s' t j| ≤ b j := by
    intro t; induction t with
    | zero => exact h2
    | succ t ih =>
      intro j hj
      obtain ⟨r, u, g, e⟩ := exists_goes hN (fun i => x (t + i)) (fun i => y (t + i)) (s' t)
      have := near_digits hN hb (T := 1) (fun i hi => (fun a ha => (hd i (by omega) a ha).1)) (fun _ _ => hy _ _) g (shift t goes') (fun j hj => by rw [e]; exact ⟨rfl, ih j hj⟩) 0 one_pos _ (hN.2.1 j hj)
      rw [(goes' t).2 j hj]
      exact this.2.2.trans (by exact_mod_cast stays j hj)
  have box : ∀ t, ∀ j < N.m, |s t j| ≤ b j := by
    intro t; induction t with
    | zero => exact h1
    | succ t ih =>
      intro j hj
      have hC : (N.copy k).Made := by
        refine ⟨fun i hi => ?_, fun j hj => by simpa [Net.copy] using hN.2.1 j hj, fun o ho => by simpa [Net.copy] using hN.2.2 o ho⟩
        have hi' : i < N.ops.size := by simpa [Net.copy] using hi
        rw [getD_copy]
        obtain ⟨a, c⟩ := hN.1 i hi'
        exact ⟨wf_copy k a, by rw [refs_copy]; exact c⟩
      obtain ⟨r, u, g, e⟩ := exists_goes hC (fun i => x (t + i)) (fun i => y (t + i)) (s t)
      have := near_digits hN hb (T := 1) (fun i hi => (fun a ha => (hd i (by omega) a ha).1)) (fun _ _ => hy _ _) (shift t goes) g (fun j hj => by rw [e]; exact ⟨rfl, ih j hj⟩) 0 one_pos _ (hN.2.1 j hj)
      rw [(goes t).2 j hj]
      exact this.2.1.trans (by exact_mod_cast stays j hj)
  intro t ht o ho
  obtain ⟨a, rfl⟩ := Nat.exists_eq_add_of_le' ht
  -- the network again, from the memory of the copy `w` steps before
  obtain ⟨r, u, g, e⟩ := exists_goes hN (fun i => x (a + i)) (fun i => y (a + i)) (s' a)
  have f := forgets _ _ _ _ _ _ (fun _ _ => hy _ _) (shift a goes) g (box a) (fun j hj => by rw [e]; exact box' a j hj) o ho
  have c := upto hN hb h0 hk (fun _ _ => hy _ _) g (shift a goes') (fun j hj => by rw [e]; exact ⟨rfl, box' a j hj⟩) w (by omega) o ho
  exact (abs_sub_le _ (u w o) _).trans (add_le_add f c)

end Any

#print axioms Any.upto
#print axioms Any.every_stream

import Theory.Wide
import Theory.BallCheck

/-!
# What the check of `BallCheck.lean` accepts is true

For networks with a large memory, also if they were not trained to forget. Each class of recent inputs has a set of memories of its own: a centre, a
line for each of the last inputs, and an ellipse. If every input leads from the set of a class into the set of the next, and the real start is in the
first, every memory that the network ever has is in one of them: `ball_sound`. One look at a finite graph, for every stream of any length.

Known: quadratic functions that depend on a finite piece of the past, for switched linear systems (Lee and Dullerud 2006; Philippe, Essick, Dullerud
and Jungers 2016). Here the system is a ReLU network with an input, and the sets carry a program that reads the memory.
-/

open Finset

namespace Decompile.B

def Net.old (n : Net) : Decompile.Net := ⟨n.D, n.W, n.X, n.b, n.V, n.o, n.c, n.off⟩

/-- Symbols of size 1, and the first `m` together in a ball. -/
def Fine (m : ℕ) (s : ℕ → ℝ) : Prop := (∀ i, |s i| ≤ 1) ∧ ∑ i ∈ range m, s i ^ 2 ≤ 1

theorem Fine.agree {m N : ℕ} {s s' : ℕ → ℝ} (hs : Fine m s) (h : ∀ i, |s' i| ≤ 1) (mN : m ≤ N) (ag : ∀ i < N, s' i = s i) : Fine m s' :=
  ⟨h, by rw [sum_congr rfl fun i hi => by rw [ag i (by have := mem_range.1 hi; omega)]]; exact hs.2⟩

theorem size_cast (a : ℤ) : ((size a : ℤ) : ℝ) = |(a : ℝ)| := by simp [size]
theorem size_of {a : ℤ} (h : 0 ≤ a) : size a = a := by simp [size, abs_of_nonneg h]

theorem up_true (a : ℤ) : 0 ≤ up a ∧ a ≤ up a ^ 2 := by
  unfold up; simp only
  split_ifs with h1 h2
  · exact ⟨le_rfl, by simpa using h1⟩
  · exact ⟨by positivity, by rw [_root_.sq]; exact h2⟩
  · exact ⟨by omega, by nlinarith⟩

theorem sq_nonneg' (a : List ℤ) : 0 ≤ sq a := by
  induction a with
  | nil => simp [sq]
  | cons x a ih => simp only [sq]; nlinarith [mul_self_nonneg x]

theorem cs (a : List ℤ) (s : ℕ → ℝ) : dot a s ^ 2 ≤ sq a * ∑ i ∈ range a.length, s i ^ 2 := by
  induction a generalizing s with
  | nil => simp [dot, sq]
  | cons x a ih =>
    have h := ih fun i => s (i + 1)
    have A : (0 : ℝ) ≤ sq a := by exact_mod_cast sq_nonneg' a
    have B : 0 ≤ ∑ i ∈ range a.length, s (i + 1) ^ 2 := sum_nonneg fun _ _ => by positivity
    simp only [dot, sq, List.length_cons, sum_range_succ']; push_cast
    set b := dot a fun i => s (i + 1)
    set S := ∑ i ∈ range a.length, s (i + 1) ^ 2
    have c : 2 * (x * s 0) * b ≤ x ^ 2 * S + s 0 ^ 2 * sq a := by
      refine le_trans (le_abs_self _) (abs_le_of_sq_le_sq (?_ : _ ≤ (x ^ 2 * S + s 0 ^ 2 * sq a) ^ 2) (by positivity))
      have k : (x * s 0) ^ 2 * b ^ 2 ≤ (x * s 0) ^ 2 * (sq a * S) := mul_le_mul_of_nonneg_left h (by positivity)
      nlinarith [sq_nonneg (x ^ 2 * S - s 0 ^ 2 * sq a)]
    nlinarith

theorem dot_split (m : ℕ) (g : List ℤ) (s : ℕ → ℝ) : dot g s = dot (g.take m) s + dot (g.drop m) fun i => s (i + m) := by
  induction m generalizing g s with
  | zero => simp [dot]
  | succ m ih => cases g with
    | nil => simp [dot]
    | cons a g => simp only [List.take_succ_cons, List.drop_succ_cons, dot]; rw [ih g fun i => s (i + 1), add_assoc]; rfl

theorem abs_dot1 (a : List ℤ) {s : ℕ → ℝ} (hs : ∀ i, |s i| ≤ 1) : |dot a s| ≤ norm1 a := by
  induction a generalizing s with
  | nil => simp [dot, norm1]
  | cons x a ih =>
    simp only [dot, norm1]; push_cast [size_cast]
    refine (abs_add_le _ _).trans (add_le_add ?_ (ih fun i => hs (i + 1)))
    rw [abs_mul]
    exact mul_le_of_le_one_right (abs_nonneg _) (hs 0)

theorem abs_dotB {m : ℕ} (g : List ℤ) {s : ℕ → ℝ} (hs : Fine m s) : |dot g s| ≤ normB m g := by
  rw [dot_split m g s, normB]; push_cast
  refine (abs_add_le _ _).trans (add_le_add ?_ (abs_dot1 _ fun i => hs.1 _))
  obtain ⟨u0, u1⟩ := up_true (sq (g.take m))
  have u0 : (0 : ℝ) ≤ up (sq (g.take m)) := by exact_mod_cast u0
  have u1 : (sq (g.take m) : ℝ) ≤ up (sq (g.take m)) ^ 2 := by exact_mod_cast u1
  have b : ∑ i ∈ range (g.take m).length, s i ^ 2 ≤ 1 :=
    (sum_le_sum_of_subset_of_nonneg (range_mono (by simp)) fun _ _ _ => by positivity).trans hs.2
  have q : (0 : ℝ) ≤ sq (g.take m) := by exact_mod_cast sq_nonneg' _
  exact abs_le_of_sq_le_sq ((cs _ s).trans ((mul_le_of_le_one_right q b).trans u1)) u0

/-- `f` holds the number `v`. -/
def val (f : AF) (s : ℕ → ℝ) : ℝ := f.c + dot f.g s
def Enc (s : ℕ → ℝ) (f : AF) (v : ℝ) : Prop := |v - val f s| ≤ f.r

variable {m : ℕ}

theorem dot_gadd (a b : List ℤ) (s : ℕ → ℝ) : dot (gadd a b) s = dot a s + dot b s := by
  induction a generalizing b s with
  | nil => simp [gadd, dot]
  | cons x a ih => cases b with
    | nil => simp [gadd, dot]
    | cons y b => simp [gadd, dot, ih]; ring

theorem dot_map (k : ℤ) (a : List ℤ) (s : ℕ → ℝ) : dot (a.map (k * ·)) s = k * dot a s := by
  induction a generalizing s with
  | nil => simp [dot]
  | cons x a ih => simp [dot, ih]; ring

variable {s : ℕ → ℝ}

theorem Enc.r_nonneg {f : AF} {v : ℝ} (h : Enc s f v) : (0 : ℝ) ≤ f.r := (abs_nonneg _).trans h

theorem enc_const (a : ℤ) : Enc s (.const a) a := by simp [Enc, val, AF.const, dot]

theorem enc_zero : Enc s (.const 0) 0 := by simpa using enc_const (s := s) 0

theorem Enc.add {f h : AF} {v w : ℝ} (a : Enc s f v) (b : Enc s h w) : Enc s (f.add h) (v + w) := by
  simp only [Enc, val, AF.add, dot_gadd] at *; push_cast
  calc _ = |(v - (f.c + dot f.g s)) + (w - (h.c + dot h.g s))| := by congr 1; ring
    _ ≤ _ := (abs_add_le _ _).trans (add_le_add a b)

theorem Enc.scale {f : AF} {v : ℝ} (k : ℤ) (a : Enc s f v) : Enc s (f.scale k) (k * v) := by
  simp only [Enc, val, AF.scale, dot_map] at *; push_cast [size_cast]
  calc _ = |(k : ℝ) * (v - (f.c + dot f.g s))| := by congr 1; ring
    _ ≤ _ := by rw [abs_mul]; exact mul_le_mul_of_nonneg_left a (abs_nonneg _)

theorem Enc.mul {f h : AF} {v w : ℝ} (hs : Fine m s) (a : Enc s f v) (b : Enc s h w) : Enc s (f.mul m h) (v * w) := by
  have ra := a.r_nonneg
  have rb := b.r_nonneg
  have A := abs_dotB f.g hs
  have B := abs_dotB h.g hs
  have nA := (abs_nonneg _).trans A
  have nB := (abs_nonneg _).trans B
  simp only [Enc, val, AF.mul, dot_gadd, dot_map] at *; push_cast [size_cast]
  set x := dot f.g s
  set y := dot h.g s
  set d := v - (f.c + x) with hd
  set e := w - (h.c + y) with he
  have : v * w - (f.c * h.c + (f.c * y + h.c * x)) = x * y + d * (h.c + y) + e * (f.c + x) + d * e := by rw [hd, he]; ring
  rw [this]
  have h1 : |x * y| ≤ normB m f.g * normB m h.g := by rw [abs_mul]; exact mul_le_mul A B (abs_nonneg _) nA
  have h2 : |d * (h.c + y)| ≤ f.r * (|(h.c : ℝ)| + normB m h.g) := by
    rw [abs_mul]; exact mul_le_mul a ((abs_add_le _ _).trans (by linarith)) (abs_nonneg _) ra
  have h3 : |e * (f.c + x)| ≤ h.r * (|(f.c : ℝ)| + normB m f.g) := by
    rw [abs_mul]; exact mul_le_mul b ((abs_add_le _ _).trans (by linarith)) (abs_nonneg _) rb
  have h4 : |d * e| ≤ f.r * h.r := by rw [abs_mul]; exact mul_le_mul a b (abs_nonneg _) ra
  have t1 := abs_add_le (x * y + d * (h.c + y) + e * (f.c + x)) (d * e)
  have t2 := abs_add_le (x * y + d * (h.c + y)) (e * (f.c + x))
  have t3 := abs_add_le (x * y) (d * (h.c + y))
  linarith

theorem Enc.most {f : AF} {v : ℝ} (hs : Fine m s) (a : Enc s f v) : |v| ≤ f.most m := by
  have A := abs_dotB f.g hs
  simp only [Enc, val, AF.most] at *; push_cast [size_cast]
  have : v = (v - (f.c + dot f.g s)) + (f.c + dot f.g s) := by ring
  rw [this]
  have t1 := abs_add_le (v - (f.c + dot f.g s)) (f.c + dot f.g s)
  have t2 := abs_add_le (f.c : ℝ) (dot f.g s)
  linarith

theorem Enc.relu {f : AF} {v : ℝ} (Q : ℕ) (hs : Fine m s) (a : Enc s f v) : Enc s (f.relu m Q) (Q * max 0 v) := by
  have A := abs_le.1 (abs_dotB f.g hs)
  have a' := a
  simp only [Enc, val] at a'
  have a'' := abs_le.1 a'
  have lo : ((f.c - (normB m f.g + f.r) : ℤ) : ℝ) ≤ v := by push_cast; linarith [A.1, a''.1]
  have hi : v ≤ ((f.c + (normB m f.g + f.r) : ℤ) : ℝ) := by push_cast; linarith [A.2, a''.2]
  unfold AF.relu
  simp only
  split_ifs with h1 h2
  · have : (0 : ℝ) ≤ v := le_trans (by exact_mod_cast h1) lo
    rw [max_eq_right this]
    exact_mod_cast a.scale (Q : ℤ)
  · have : v ≤ 0 := hi.trans (by exact_mod_cast h2)
    rw [max_eq_left this, mul_zero]; exact enc_zero
  · set l := f.c - (normB m f.g + f.r)
    set u := f.c + (normB m f.g + f.r)
    set p : ℤ := max 0 (min (Q : ℤ) (Q * u / (u - l)))
    have p0 : 0 ≤ p := le_max_left _ _
    have pQ : p ≤ Q := max_le (by positivity) (min_le_left _ _)
    set M : ℤ := max (-(p * l)) ((Q - p) * u)
    have M1 : (-(p * l) : ℝ) ≤ M := by exact_mod_cast le_max_left (-(p * l)) ((Q - p) * u)
    have M2 : ((Q - p) * u : ℝ) ≤ M := by exact_mod_cast le_max_right (-(p * l)) ((Q - p) * u)
    have p0' : (0 : ℝ) ≤ p := by exact_mod_cast p0
    have pQ' : (p : ℝ) ≤ Q := by exact_mod_cast pQ
    -- between 0 and M over the line
    have low : 0 ≤ Q * max 0 v - p * v := by
      rcases le_total 0 v with c | c
      · rw [max_eq_right c]; nlinarith
      · rw [max_eq_left c]; nlinarith
    have up : Q * max 0 v - p * v ≤ M := by
      rcases le_total 0 v with c | c
      · rw [max_eq_right c]
        have := mul_le_mul_of_nonneg_left hi (sub_nonneg.2 pQ')
        linarith
      · rw [max_eq_left c]
        have := mul_le_mul_of_nonneg_left lo p0'
        linarith
    have m1 : ((M / 2 : ℤ) : ℝ) ≤ ((M - M / 2 : ℤ) : ℝ) := by exact_mod_cast (by omega : M / 2 ≤ M - M / 2)
    have line := (abs_le.1 (a.scale p))
    simp only [val, AF.scale, dot_map, size_of p0] at line
    simp only [Enc, val, dot_map]
    push_cast at *
    exact abs_le.2 ⟨by linarith [line.1], by linarith [line.2]⟩

/-- A list of sums holds the first numbers of a vector. -/
def EncV (s : ℕ → ℝ) (fs : List AF) (v : ℕ → ℝ) : Prop := ∀ i, i < fs.length → Enc s (at' fs i) (v i)

theorem enc_dot {w : List ℤ} {fs : List AF} {v : ℕ → ℝ} (h : EncV s fs v) (len : w.length ≤ fs.length) :
    Enc s (dotA w fs) (dot w v) := by
  induction w generalizing fs v with
  | nil => simpa [dotA, dot] using enc_zero
  | cons a w ih => cases fs with
    | nil => simp at len
    | cons f fs =>
      refine Enc.add ?_ (ih (fun i hi => ?_) (by simpa using len))
      · simpa [at'] using (h 0 (by simp)).scale a
      · simpa [at'] using h (i + 1) (by simpa using hi)

theorem enc_sum {l : List Term} {fs : List AF} {v : ℕ → ℝ} (hs : Fine m s) (h : EncV s fs v)
    (ok : ∀ t ∈ l, t.2.1 < fs.length ∧ t.2.2 < fs.length) : Enc s (sumA m l fs) (sum l v) := by
  induction l with
  | nil => simpa [sumA, sum] using enc_zero
  | cons t l ih =>
    obtain ⟨a, i, j⟩ := t
    have := ok (a, i, j) (by simp)
    exact ((h i this.1).mul hs (h j this.2)).scale a |>.add (ih fun t ht => ok t (by simp [ht]))

theorem encV_range {n : ℕ} {F : ℕ → AF} {v : ℕ → ℝ} (h : ∀ i, i < n → Enc s (F i) (v i)) :
    EncV s ((List.range n).map F) v := by
  intro i hi
  have hi' : i < n := by simpa using hi
  simpa [at', List.getD, hi'] using h i hi'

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


theorem sum_cast_range (m : ℕ) (f : ℕ → ℤ) : (((List.range m).map f).sum : ℤ) = ∑ j ∈ range m, f j := by
  induction m with
  | zero => simp
  | succ m ih => rw [List.range_succ, List.map_append, List.sum_append, ih, sum_range_succ]; simp

/-! ### Inside a ball -/

theorem dot3_eq (w a b : List ℤ) : ((dot3 w a b : ℤ) : ℝ) = ∑ k ∈ range w.length, (w.getD k 0 : ℝ) * a.getD k 0 * b.getD k 0 := by
  induction w generalizing a b with
  | nil => simp [dot3]
  | cons x w ih => cases a with
    | nil => simp [dot3]
    | cons y a => cases b with
      | nil => simp [dot3]
      | cons z b => simp only [dot3, List.length_cons, sum_range_succ', List.getD_cons_succ, List.getD_cons_zero]; push_cast; rw [ih]; ring

theorem dot_eq (a : List ℤ) (s : ℕ → ℝ) {K : ℕ} (h : a.length ≤ K) : dot a s = ∑ k ∈ range K, (a.getD k 0 : ℝ) * s k := by
  induction a generalizing s K with
  | nil => simp [dot]
  | cons x a ih => cases K with
    | zero => simp at h
    | succ K => simp only [dot, sum_range_succ', List.getD_cons_succ, List.getD_cons_zero]; rw [ih _ (by simpa using h)]; ring

/-- Sums of symbols are in a ball if a sum of squares says it. `w`: any weights. -/
theorem ball_real {m K : ℕ} {r S : ℕ → ℕ → ℝ} {w s : ℕ → ℝ} {γ e P Z : ℝ} (w0 : ∀ k ∈ range K, 0 < w k) (hs : ∑ k ∈ range K, s k ^ 2 / w k ≤ P)
    (hE : ∀ i ∈ range m, ∑ j ∈ range m, |(if i = j then γ else 0) - ∑ k ∈ range K, w k * r i k * r j k - ∑ k ∈ range m, S i k * S j k| ≤ e)
    (γe : 0 ≤ γ + e) (hP : P * (γ + e) ≤ Z ^ 2) : ∑ i ∈ range m, (∑ k ∈ range K, r i k * s k) ^ 2 ≤ Z ^ 2 := by
  set y : ℕ → ℝ := fun i => ∑ k ∈ range K, r i k * s k with hy
  set E : ℕ → ℕ → ℝ := fun i j => (if i = j then γ else 0) - ∑ k ∈ range K, w k * r i k * r j k - ∑ k ∈ range m, S i k * S j k with hEd
  set b : ℕ → ℝ := fun k => ∑ i ∈ range m, y i * r i k with hb
  set Y := ∑ i ∈ range m, y i ^ 2 with hY
  have Y0 : 0 ≤ Y := sum_nonneg fun _ _ => by positivity
  have h1 : Y = ∑ k ∈ range K, b k * s k := by
    simp only [hb, sum_mul]; rw [sum_comm]
    refine sum_congr rfl fun i _ => ?_
    rw [_root_.sq]; nth_rw 2 [hy]; rw [mul_sum]; exact sum_congr rfl fun k _ => by ring
  have h2 : Y ^ 2 ≤ (∑ k ∈ range K, s k ^ 2 / w k) * ∑ k ∈ range K, w k * b k ^ 2 := by
    rw [h1]
    refine sum_sq_le_sum_mul_sum_of_sq_le_mul _ (fun k hk => ?_) (fun k hk => ?_) fun k hk => ?_
    · have := w0 k hk; positivity
    · have := w0 k hk; positivity
    · have := (w0 k hk).ne'; exact le_of_eq (by field_simp)
  have sqr : ∀ (M : ℕ) (u : ℕ → ℝ) (R : ℕ → ℕ → ℝ), ∑ k ∈ range M, u k * (∑ i ∈ range m, y i * R i k) ^ 2 =
      ∑ i ∈ range m, ∑ j ∈ range m, y i * y j * ∑ k ∈ range M, u k * R i k * R j k := fun M u R => by
    have : ∀ k, u k * (∑ i ∈ range m, y i * R i k) ^ 2 = ∑ i ∈ range m, ∑ j ∈ range m, y i * y j * (u k * R i k * R j k) := fun k => by
      rw [_root_.sq, sum_mul_sum, mul_sum]; refine sum_congr rfl fun i _ => ?_; rw [mul_sum]; exact sum_congr rfl fun j _ => by ring
    simp only [this, mul_sum]
    rw [sum_comm]; refine sum_congr rfl fun i _ => ?_; rw [sum_comm]
  have h3 : ∑ k ∈ range K, w k * b k ^ 2 + ∑ k ∈ range m, 1 * (∑ i ∈ range m, y i * S i k) ^ 2 + ∑ i ∈ range m, ∑ j ∈ range m, y i * y j * E i j = γ * Y := by
    rw [sqr K w r, sqr m (fun _ => 1) S, ← sum_add_distrib, ← sum_add_distrib, hY, mul_sum]
    refine sum_congr rfl fun i hi => ?_
    rw [← sum_add_distrib, ← sum_add_distrib]
    calc _ = ∑ j ∈ range m, (if i = j then y i * y j * γ else 0) := sum_congr rfl fun j _ => by
            simp only [hEd, one_mul]; split_ifs <;> ring
      _ = _ := by rw [sum_ite_eq, ite_eq_left hi]; ring
  have sym : ∀ i j, E i j = E j i := fun i j => by
    simp only [hEd, eq_comm (a := i) (b := j)]
    congr 1
    · congr 1; exact sum_congr rfl fun k _ => by ring
    · exact sum_congr rfl fun k _ => by ring
  have h4 : -(e * Y) ≤ ∑ i ∈ range m, ∑ j ∈ range m, y i * y j * E i j := by
    have t : ∀ i j, -(y i ^ 2 * |E i j| / 2 + y j ^ 2 * |E i j| / 2) ≤ y i * y j * E i j := fun i j => by
      have a := neg_abs_le (y i * y j * E i j)
      rw [abs_mul, abs_mul] at a
      rw [← sq_abs (y i), ← sq_abs (y j)]; nlinarith [mul_nonneg (sq_nonneg (|y i| - |y j|)) (abs_nonneg (E i j))]
    have p : ∑ i ∈ range m, ∑ j ∈ range m, y i ^ 2 * |E i j| / 2 ≤ e * Y / 2 := by
      rw [hY, mul_sum, sum_div]
      refine sum_le_sum fun i hi => ?_
      rw [← sum_div, ← mul_sum]
      have := mul_le_mul_of_nonneg_left (hE i hi) (sq_nonneg (y i))
      linarith
    have q : ∑ i ∈ range m, ∑ j ∈ range m, y j ^ 2 * |E i j| / 2 ≤ e * Y / 2 := by
      rw [sum_comm]; simpa only [fun i j => sym i j] using (by simpa only [sym] using p)
    have := sum_le_sum fun i (_ : i ∈ range m) => sum_le_sum fun j (_ : j ∈ range m) => t i j
    simp only [sum_neg_distrib, sum_add_distrib] at this
    linarith
  have h5 : 0 ≤ ∑ k ∈ range m, 1 * (∑ i ∈ range m, y i * S i k) ^ 2 := sum_nonneg fun _ _ => by positivity
  have h6 : ∑ k ∈ range K, w k * b k ^ 2 ≤ (γ + e) * Y := by linarith
  have P0 : 0 ≤ ∑ k ∈ range K, s k ^ 2 / w k := sum_nonneg fun k hk => by have := w0 k hk; positivity
  have h7 : Y * Y ≤ Z ^ 2 * Y := by
    calc Y * Y = Y ^ 2 := by ring
      _ ≤ _ := h2
      _ ≤ (∑ k ∈ range K, s k ^ 2 / w k) * ((γ + e) * Y) := mul_le_mul_of_nonneg_left h6 P0
      _ ≤ P * ((γ + e) * Y) := mul_le_mul_of_nonneg_right hs (by positivity)
      _ = P * (γ + e) * Y := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_right hP Y0
  rcases Y0.eq_or_lt with h | h
  · rw [← h]; positivity
  · exact le_of_mul_le_mul_right h7 h

theorem cdiv_true {K a : ℤ} (a0 : 0 < a) : (K : ℝ) / a ≤ cdiv K a := by
  have a1 : (0 : ℝ) < a := by exact_mod_cast a0
  rw [div_le_iff₀ a1, cdiv]; exact_mod_cast (Int.lt_ediv_add_one_mul_self K a0).le

theorem cost {K : ℕ} (w : List ℤ) (h : ∀ a ∈ w, 0 < a) {s : ℕ → ℝ} (hs : ∀ i, |s i| ≤ 1) :
    ∑ k ∈ range w.length, K * (s k ^ 2 / (w.getD k 0 : ℝ)) ≤ ((w.map (cdiv K)).sum : ℤ) := by
  induction w generalizing s with
  | nil => simp
  | cons a w ih =>
    have a1 : (0 : ℝ) < a := by exact_mod_cast h a (by simp)
    have t := ih (fun b hb => h b (by simp [hb])) (s := fun i => s (i + 1)) fun i => hs (i + 1)
    have c := cdiv_true (K := K) (h a (by simp))
    have z : s 0 ^ 2 ≤ 1 := (sq_le_one_iff_abs_le_one _).2 (hs 0)
    have d : (K : ℝ) * (s 0 ^ 2 / a) ≤ (K : ℤ) / a := by
      push_cast; rw [← mul_div_assoc]; exact div_le_div_of_nonneg_right (mul_le_of_le_one_right (by positivity) z) a1.le
    simp only [List.length_cons, sum_range_succ', List.getD_cons_succ, List.getD_cons_zero, List.map_cons, List.sum_cons]; push_cast at *
    linarith

theorem inball_true {m Z K : ℕ} {rows S : List (List ℤ)} {w0 wb : ℤ} {w : List ℤ} {γ e : ℤ} (ok : inball m Z K rows S w0 wb w γ e = true) {s : ℕ → ℝ}
    (hs : Fine m s) : ∑ i ∈ range m, dot (rows.getD i []) (fun j => if j = 0 then 1 else s (j - 1)) ^ 2 ≤ (Z : ℝ) ^ 2 := by
  simp only [inball, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at ok
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨p0, pb⟩, pw⟩, K0⟩, ge⟩, lr⟩, lS⟩, hE⟩, hP⟩ := ok
  have K1 : (0 : ℝ) < K := by exact_mod_cast K0
  set ws := w0 :: (List.replicate m wb ++ w) with hws
  set s1 : ℕ → ℝ := fun j => if j = 0 then 1 else s (j - 1) with hs1
  have len : ws.length = m + w.length + 1 := by simp [hws]
  have pos : ∀ a ∈ ws, 0 < a := by
    intro a ha; simp only [hws, List.mem_cons, List.mem_append, List.mem_replicate] at ha
    rcases ha with h | ⟨_, h⟩ | h
    exacts [h ▸ p0, h ▸ pb, pw a h]
  have row : ∀ i, dot (rows.getD i []) s1 = ∑ k ∈ range ws.length, ((rows.getD i []).getD k 0 : ℝ) * s1 k := fun i => by
    refine dot_eq _ _ ?_
    rcases lt_or_ge i rows.length with h | h
    · rw [List.getD_eq_getElem _ _ h]; exact lr _ (List.getElem_mem h)
    · rw [List.getD_eq_default _ _ h]; simp
  simp only [row]
  refine ball_real (P := ((cdiv K w0 + cdiv K wb + (w.map (cdiv K)).sum : ℤ) : ℝ) / K) (w := fun k => (ws.getD k 0 : ℝ)) (S := fun i k => ((S.getD i []).getD k 0 : ℝ))
    (γ := γ) (e := e) (fun k hk => ?_) ?_ (fun i hi => ?_) (by exact_mod_cast ge) ?_
  · rw [List.getD_eq_getElem _ _ (mem_range.1 hk)]; exact_mod_cast pos _ (List.getElem_mem _)
  · rw [le_div_iff₀ K1, len, sum_range_succ', sum_range_add]
    have c0 := cdiv_true (K := K) p0
    have cb := cdiv_true (K := K) pb
    have cw := cost (K := K) w pw (s := fun i => s (m + i)) fun i => hs.1 _
    have b1 : (0 : ℝ) < wb := by exact_mod_cast pb
    have e1 : ∑ x ∈ range m, s1 (x + 1) ^ 2 / (ws.getD (x + 1) 0 : ℝ) = (∑ x ∈ range m, s x ^ 2) / wb := by
      rw [sum_div]; refine sum_congr rfl fun x hx => ?_
      have : ws.getD (x + 1) 0 = wb := by
        rw [hws, List.getD_cons_succ, List.getD_append _ _ _ _ (by simpa using hx), List.getD_eq_getElem _ _ (by simpa using hx)]; simp
      rw [this]; simp [hs1]
    have e2 : ∑ x ∈ range w.length, s1 (m + x + 1) ^ 2 / (ws.getD (m + x + 1) 0 : ℝ) = ∑ x ∈ range w.length, s (m + x) ^ 2 / (w.getD x 0 : ℝ) := by
      refine sum_congr rfl fun x _ => ?_
      have : ws.getD (m + x + 1) 0 = w.getD x 0 := by
        rw [hws, List.getD_cons_succ, List.getD_append_right _ _ _ _ (by simp)]; simp
      rw [this]; simp [hs1]
    rw [e1, e2]
    have e3 : (∑ x ∈ range m, s x ^ 2) / wb * K ≤ K / wb := by
      rw [div_mul_eq_mul_div]; exact div_le_div_of_nonneg_right (mul_le_of_le_one_left K1.le hs.2) b1.le
    have e4 : s1 0 ^ 2 / (ws.getD 0 0 : ℝ) * K = K / w0 := by simp [hs1, hws]; ring
    rw [← mul_sum] at cw
    rw [add_mul, add_mul, e4]
    push_cast at *
    linarith
  · have h := hE i (List.mem_range.2 (mem_range.1 hi))
    have h : (((List.range m).map fun j => size ((if i = j then γ else 0) - dot3 ws (rows.getD i []) (rows.getD j []) - dot3 (List.replicate m 1) (S.getD i []) (S.getD j []))).sum : ℝ) ≤ e := by exact_mod_cast h
    refine le_trans (le_of_eq ?_) h
    rw [sum_cast_range]; push_cast
    refine sum_congr rfl fun j _ => ?_
    rw [size_cast]; push_cast; rw [dot3_eq, dot3_eq]; congr 2
    rw [List.length_replicate]
    refine sum_congr rfl fun k hk => ?_
    have : (List.replicate m (1 : ℤ)).getD k 0 = 1 := by rw [List.getD_eq_getElem _ _ (by simpa using hk)]; simp
    rw [this]; simp
  · rw [div_mul_eq_mul_div, div_le_iff₀ K1]; exact_mod_cast hP


/-! ### One step -/

noncomputable def Ball.Φ (D : ℕ) (k : Ball) (h : ℕ → ℝ) : ℕ → ℝ := fun j => sum (k.read.getD j []) (vars (turn D k.T k.t h) 0) / D
noncomputable def Ball.step (D : ℕ) (k : Ball) (z : ℕ → ℝ) (x : ℝ) : ℕ → ℝ := fun j => sum (k.next.getD j []) (tools z x) / D
noncomputable def Ball.answer (D : ℕ) (k : Ball) (z : ℕ → ℝ) (x : ℝ) : ℝ := sum k.out (tools z x) / D
def Ball.around (D : ℕ) (k : Ball) (h : ℕ → ℝ) : Set (ℕ → ℝ) := {z | ∀ j < k.read.length, |D * (z j - k.Φ D h j)| ≤ k.ρ.getD j 0}

theorem encV_vars {s : ℕ → ℝ} {K : ℤ} {fs : List AF} {h : ℕ → ℝ} (e : EncV s fs (fun i => K * h i)) :
    EncV s (.const K :: .const 0 :: fs) (fun i => K * vars h 0 i) := by
  intro i hi
  match i with
  | 0 => simpa [at', vars] using enc_const (s := s) K
  | 1 => simpa [at', vars] using enc_zero (s := s)
  | i + 2 => simpa [at', vars] using e i (by simpa using hi)

theorem enc_sym {s : ℕ → ℝ} {c a : ℤ} {i : ℕ} {v : ℝ} (h : (a : ℝ) * s i = v - c) : Enc s (sym c i a) v := by
  simp only [Enc, val, sym, dot_sym, h]; simp

variable {n : Net} {k : Ball}

theorem stepA_true (D0 : 0 < n.D) (Q0 : 0 < k.Q) (hW : ∀ w ∈ n.W, w.length ≤ k.dim) (hV : ∀ w ∈ n.V, w.length ≤ n.W.length) {H : List AF} {X : AF} {s h : ℕ → ℝ} {x : ℝ}
    (lH : H.length = k.dim) (hs : Fine k.m s) (eh : EncV s H fun i => n.D * h i) (ex : Enc s X (n.D * x)) :
    ∃ s' : ℕ → ℝ, Fine k.m s' ∧ (∀ i < max (longest H) X.g.length, s' i = s i) ∧ EncV s' (stepA n k H X) fun i => n.D * n.old.step h x i := by
  have D1 : (0 : ℝ) < n.D := by exact_mod_cast D0
  have Q1 : (0 : ℝ) < k.Q := by exact_mod_cast Q0
  set F := (List.range n.W.length).map fun j => (((dotA (n.W.getD j []) H).add (X.scale (n.X.getD j 0))).add (.const (n.b.getD j 0 * n.D))).relu k.m k.Q with hF
  have eu : EncV s F (fun j => k.Q * n.D ^ 2 * n.old.unit h x j) := by
    refine encV_range fun j hj => ?_
    have lw : (n.W.getD j []).length ≤ H.length := by rw [lH, List.getD_eq_getElem _ _ hj]; exact hW _ (List.getElem_mem _)
    have a := (((enc_dot eh (w := n.W.getD j []) lw).add (ex.scale (n.X.getD j 0))).add (enc_const (n.b.getD j 0 * n.D))).relu k.Q hs
    rw [dot_smul] at a
    have e : (k.Q : ℝ) * n.D ^ 2 * n.old.unit h x j = k.Q * max 0 (n.D ^ 2 * ((dot (n.W.getD j []) h + n.X.getD j 0 * x + n.b.getD j 0) / n.D)) := by
      rw [max_mul (by positivity), Decompile.Net.unit]; simp only [Net.old]; ring
    rw [e]
    convert a using 3
    push_cast; field_simp
  obtain ⟨s', a1, a2, a3⟩ := free_true hs.1 (le_max_left (longest F) (max (longest H) (max X.g.length k.m))) eu
  have fs := hs.agree a1 (N := max (longest F) (max (longest H) (max X.g.length k.m))) (by omega) a2
  refine ⟨s', fs, fun i hi => a2 i (by omega), encV_range fun i hi => ?_⟩
  have lv : (n.V.getD i []).length ≤ (free (max (longest F) (max (longest H) (max X.g.length k.m))) F).length := by
    rw [free_length, List.getD_eq_getElem _ _ hi]; simpa [hF] using hV _ (List.getElem_mem hi)
  refine Enc.div (by positivity) a1 ?_
  have a := (enc_dot a3 (w := n.V.getD i []) lv).add (enc_const (n.o.getD i 0 * (k.Q * (n.D : ℤ) ^ 2)))
  rw [dot_smul] at a
  convert a using 1
  rw [Decompile.Net.step]; simp only [Net.old]; push_cast; field_simp

theorem stepA_length (H : List AF) (X : AF) : (stepA n k H X).length = n.V.length := by simp [stepA]

theorem readA_true (D0 : 0 < n.D) (hT : ∀ w ∈ k.T, w.length ≤ k.dim) (hread : ∀ l ∈ k.read, ∀ t ∈ l, t.2.1 < k.T.length + 2 ∧ t.2.2 < k.T.length + 2) {H : List AF}
    {s h : ℕ → ℝ} (lH : H.length = k.dim) (hs : Fine k.m s) (eh : EncV s H fun i => n.D * h i) : EncV s (readA n k H) fun j => n.D ^ 5 * k.Φ n.D h j := by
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
  rw [Ball.Φ]; push_cast; field_simp

set_option maxHeartbeats 1000000 in
theorem passes_true (ok : plain n k = true) {H : List AF} {s h : ℕ → ℝ} {x : ℝ} {cx : ℤ} (lH : H.length = k.dim) (hs : Fine k.m s) (eh : EncV s H fun i => n.D * h i)
    (near_x : |n.D * x - cx| ≤ k.now.2)
    (g : passes n k (readA n k H) (max k.m (max (longest H) (longest (readA n k H)))) cx k.now.2
      (stepA n k H (sym cx (max k.m (max (longest H) (longest (readA n k H))) + k.read.length) k.now.2)) = true)
    {z : ℕ → ℝ} (hz : z ∈ k.around n.D h) :
    k.step n.D z x ∈ k.around n.D (n.old.step h x) ∧ |n.old.answer (n.old.step h x) - k.answer n.D z x| ≤ k.eps / n.D := by
  simp only [plain, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, List.all_eq_true] at ok
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨D0, Q0⟩, _⟩, lV⟩, hW⟩, hV⟩, hc⟩, hT⟩, hread⟩, hnext⟩, hout⟩, hρ⟩, _⟩, _⟩ := ok
  have D1 : (0 : ℝ) < n.D := by exact_mod_cast D0
  have er := readA_true D0 hT hread lH hs eh
  set q := k.read.length with hq
  have lR : (readA n k H).length = q := by simp [readA, hq]
  set R := readA n k H with hR
  set N := max k.m (max (longest H) (longest R)) with hN
  -- the symbols: those of before, the errors of the program, and the input
  let s1 : ℕ → ℝ := fun l => if l < N then s l else if l < N + q then (n.D * (z (l - N) - k.Φ n.D h (l - N))) / (k.ρ.getD (l - N) 0 : ℤ)
    else if l = N + q then (n.D * x - cx) / k.now.2 else 0
  have hs1 : ∀ l, |s1 l| ≤ 1 := by
    intro l; simp only [s1]; split_ifs with h1 h2 h3
    · exact hs.1 l
    · exact (part (hz (l - N) (by omega))).1
    · exact (part near_x).1
    · simp
  have ag : ∀ i < N, s1 i = s i := fun i hi => by simp [s1, hi]
  have eh1 := eh.agree (by omega : longest H ≤ N) ag
  have er1 := er.agree (by omega : longest R ≤ N) ag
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
  have fs1 : Fine k.m s1 := hs.agree hs1 (le_max_left _ _ : k.m ≤ N) ag
  obtain ⟨s2, hs2, ag2, eh'⟩ := stepA_true (k := k) D0 Q0 hW hV lH fs1 eh1 ex1
  have lx : (sym cx (N + q) k.now.2).g.length = N + q + 1 := by simp [sym]
  have ag3 : ∀ i < N + q + 1, s2 i = s1 i := fun i hi => ag2 i (hi.trans_le (by rw [lx]; exact le_max_right _ _))
  have er2 := er1.agree (by omega) ag3
  have ex := ex1.agree lx.le ag3
  have ez : EncV s2 ((List.range q).map fun j => (at' R j).add (sym 0 (N + j) (k.ρ.getD j 0 * (n.D : ℤ) ^ 4))) (fun j => n.D ^ 5 * z j) := by
    refine encV_range fun j hj => ?_
    convert (er2 j (by omega)).add ((ec1 j hj).agree (by simp [sym]; omega) ag3) using 1
    ring
  set X := sym cx (N + q) k.now.2 with hX
  have ex2 : Enc s2 (X.mul k.m X) (n.D * x * (n.D * x)) := ex.mul hs2 ex
  set Z := (List.range q).map fun j => (at' R j).add (sym 0 (N + j) (k.ρ.getD j 0 * (n.D : ℤ) ^ 4)) with hZ
  set t := AF.const ((n.D : ℤ) ^ 5) :: X.scale ((n.D : ℤ) ^ 4) :: (X.mul k.m X).scale ((n.D : ℤ) ^ 3) :: ((X.mul k.m X).mul k.m X).scale ((n.D : ℤ) ^ 2) :: Z with ht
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
  have en : ∀ j, Enc s2 (sumA k.m (k.next.getD j []) t) (n.D ^ 11 * k.step n.D z x j) := fun j => by
    have a := enc_sum hs2 et (l := k.next.getD j []) (fun t ht => by rw [lt']; exact terms_in hnext j t ht)
    rw [sum_smul] at a; convert a using 1; rw [Ball.step]; field_simp
  have eo : Enc s2 (sumA k.m k.out t) (n.D ^ 11 * k.answer n.D z x) := by
    have a := enc_sum hs2 et (l := k.out) (fun t ht => by rw [lt']; exact hout t ht)
    rw [sum_smul] at a; convert a using 1; rw [Ball.answer]; field_simp
  have lH' : (stepA n k H X).length = k.dim := by rw [stepA_length, lV]
  have er' := readA_true D0 hT hread lH' hs2 eh'
  have lR' : (readA n k (stepA n k H X)).length = q := by simp [readA, hq]
  simp only [passes, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_range] at g
  obtain ⟨g3, g4⟩ := g
  refine ⟨fun j hj => ?_, ?_⟩
  · have a := ((((er' j (by omega)).scale ((n.D : ℤ) ^ 6)).add ((en j).scale (-1))).most hs2).trans (Int.cast_le.2 (g3 j hj))
    push_cast at a
    have e : (n.D : ℝ) ^ 6 * (n.D ^ 5 * k.Φ n.D (n.old.step h x) j) + -1 * (n.D ^ 11 * k.step n.D z x j) =
        -(n.D ^ 10 * (n.D * (k.step n.D z x j - k.Φ n.D (n.old.step h x) j))) := by ring
    rw [e, abs_neg, abs_mul, abs_of_pos (by positivity : (0 : ℝ) < n.D ^ 10), mul_comm] at a
    exact le_of_mul_le_mul_right a (by positivity)
  · have a := ((((((enc_dot eh' (w := n.c) (by omega)).add (enc_const (n.off * n.D))).scale ((n.D : ℤ) ^ 9)).add (eo.scale (-1)))).most hs2).trans (Int.cast_le.2 g4)
    rw [dot_smul] at a
    push_cast at a
    have e : (n.D : ℝ) ^ 9 * (n.D * dot n.c (n.old.step h x) + n.off * n.D) + -1 * (n.D ^ 11 * k.answer n.D z x) =
        n.D ^ 10 * (n.D * (n.old.answer (n.old.step h x) - k.answer n.D z x)) := by
      rw [Decompile.Net.answer]; simp only [Net.old]; field_simp; ring
    rw [e, abs_mul, abs_of_pos (by positivity : (0 : ℝ) < n.D ^ 10), mul_comm] at a
    have a := le_of_mul_le_mul_right a (by positivity)
    rw [abs_mul, abs_of_pos D1, mul_comm] at a
    exact (le_div_iff₀ D1).2 a


theorem at_get {l : List AF} {i : ℕ} (h : i < l.length) : at' l i = l[i] := by rw [at', List.getD_eq_getElem _ _ h]

/-- The memories of `H'` are in the set `T`. -/
theorem into_true (Z0 : 0 < k.Z) {H' T U A R : List AF} (ok : into k H' T U A R = true) {s v : ℕ → ℝ} (lH : H'.length = k.dim) (hs : Fine k.m s) (e : EncV s H' v) :
    T.length = k.dim ∧ ∃ s' : ℕ → ℝ, Fine k.m s' ∧ EncV s' T v := by
  simp only [into, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, List.all_eq_true, List.mem_range] at ok
  obtain ⟨⟨⟨⟨⟨⟨lU, hf⟩, hr⟩, hA⟩, lT⟩, hg⟩, hres⟩ := ok
  have Z1 : (0 : ℝ) < k.Z := by exact_mod_cast Z0
  let s' : ℕ → ℝ := fun j => val (at' (U ++ A) j) s / k.Z
  have zs : ∀ j, k.Z * s' j = val (at' (U ++ A) j) s := fun j => by simp only [s']; field_simp
  have ball : ∑ i ∈ range k.m, s' i ^ 2 ≤ 1 := by
    have b := inball_true hf hs
    have c : ∀ i ∈ range k.m, dot ((U.map fun f => f.c :: f.g).getD i []) (fun j => if j = 0 then 1 else s (j - 1)) ^ 2 = (k.Z : ℝ) ^ 2 * s' i ^ 2 := fun i hi => by
      have hi : i < U.length := by rw [lU]; exact mem_range.1 hi
      rw [← mul_pow, zs, at_get (by simp; omega), List.getElem_append_left hi, List.getD_eq_getElem _ _ (by simpa using hi), List.getElem_map]
      simp [dot, val]
    rw [sum_congr rfl c, ← mul_sum] at b
    exact le_of_mul_le_mul_left (by linarith) (by positivity : (0 : ℝ) < (k.Z : ℝ) ^ 2)
  have one : ∀ j, |s' j| ≤ 1 := fun j => by
    rcases lt_or_ge j k.m with h | h
    · refine (sq_le_one_iff_abs_le_one _).1 (le_trans ?_ ball)
      exact single_le_sum (f := fun i => s' i ^ 2) (fun _ _ => by positivity) (mem_range.2 h)
    · rcases lt_or_ge j (U ++ A).length with h1 | h1
      · have mem : at' (U ++ A) j ∈ A := by
          rw [at_get h1, List.getElem_append_right (by omega)]; exact List.getElem_mem _
        have en : Enc s (at' (U ++ A) j) (k.Z * s' j) := by rw [zs, Enc, sub_self, abs_zero, hr _ (List.mem_append_right _ mem)]; simp
        have a := (en.most hs).trans (Int.cast_le.2 (hA _ mem))
        rw [abs_mul, abs_of_pos Z1] at a; push_cast at a
        exact le_of_mul_le_mul_left (by linarith) Z1
      · simp only [s']; rw [at', List.getD_eq_default _ _ h1]; simp [val, AF.const, dot]
  refine ⟨lT, s', ⟨one, ball⟩, fun i hi => ?_⟩
  have hi' : i < k.dim := by omega
  have eU : EncV s (U ++ A) fun j => k.Z * s' j := fun j hj => by
    show Enc s _ (k.Z * s' j)
    rw [zs, Enc, sub_self, abs_zero, at_get hj, hr _ (List.getElem_mem hj)]; simp
  have lg : (at' T i).g.length ≤ (U ++ A).length := by rw [at_get hi, List.length_append, lU]; exact hg _ (List.getElem_mem hi)
  have a := (((((e i (by omega)).scale k.Z).add (enc_const (-(k.Z * (at' T i).c)))).add ((enc_dot eU lg).scale (-1))).most hs).trans (Int.cast_le.2 (hres i hi'))
  rw [dot_smul] at a; push_cast at a
  have q : (k.Z : ℝ) * v i + -(k.Z * (at' T i).c) + -1 * (k.Z * dot (at' T i).g s') = k.Z * (v i - val (at' T i) s') := by rw [val]; ring
  rw [q, abs_mul, abs_of_pos Z1] at a
  exact le_of_mul_le_mul_left a Z1

/-- The memories of a class. -/
def Node.set (D : ℕ) (m : ℕ) (a : Node) : Set (ℕ → ℝ) := {h | ∃ s : ℕ → ℝ, Fine m s ∧ EncV s a.H fun i => D * h i}

/-- What the check of a class says. -/
theorem node_true (ok : plain n k = true) {all : Array Node} {v : ℕ} (g : node n k all v = true) {a : Node} (hv : all[v]? = some a) {h : ℕ → ℝ} (hh : h ∈ a.set n.D k.m)
    {x : ℝ} (hx : |x| ≤ 1) :
    (∀ z ∈ k.around n.D h, k.step n.D z x ∈ k.around n.D (n.old.step h x) ∧ |n.old.answer (n.old.step h x) - k.answer n.D z x| ≤ k.eps / n.D) ∧
      ∃ (w : ℕ) (b : Node), all[w]? = some b ∧ n.old.step h x ∈ b.set n.D k.m := by
  obtain ⟨s, hs, eh⟩ := hh
  have ok' := ok
  simp only [plain, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, List.all_eq_true] at ok'
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨D0, Q0⟩, Z0⟩, lV⟩, hW⟩, hV⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, p1⟩, p2⟩ := ok'
  have D1 : (0 : ℝ) < n.D := by exact_mod_cast D0
  have p1' : (k.now.1 : ℝ) * k.now.2 = n.D := by exact_mod_cast p1
  simp only [node, hv, Bool.and_eq_true, beq_iff_eq, List.all_eq_true, List.mem_range] at g
  obtain ⟨lH, g⟩ := g
  obtain ⟨cx, hcx, near_x⟩ := middle (N := k.now.1) (a := k.now.2) p2 (t := n.D * x) (by rw [p1', abs_mul, abs_of_pos D1]; exact mul_le_of_le_one_right D1.le hx)
  obtain ⟨p, hp, rfl⟩ := List.mem_map.1 hcx
  obtain ⟨g1, g2⟩ := g p (List.mem_range.1 hp)
  refine ⟨fun z hz => passes_true ok lH hs eh near_x g1 hz, ?_⟩
  set N := max k.m (max (longest a.H) (longest (readA n k a.H))) with hN
  let s1 : ℕ → ℝ := fun l => if l = N + k.read.length then (n.D * x - (k.now.2 * (2 * (p : ℤ) + 1 - k.now.1) : ℤ)) / k.now.2 else s l
  have hs1 : ∀ l, |s1 l| ≤ 1 := fun l => by simp only [s1]; split_ifs; exacts [(part near_x).1, hs.1 l]
  have ag : ∀ i < N + k.read.length, s1 i = s i := fun i hi => by simp [s1, hi.ne]
  obtain ⟨s2, a1, _, a3⟩ := stepA_true (k := k) D0 Q0 hW hV lH (hs.agree hs1 (by omega) ag) (eh.agree (by omega) ag)
    (enc_sym (c := k.now.2 * (2 * (p : ℤ) + 1 - k.now.1)) (a := k.now.2) (i := N + k.read.length) (v := n.D * x) (by simpa [s1] using (part near_x).2))
  split at g2
  · simp at g2
  · rename_i T hT
    obtain ⟨_, s3, b1, b2⟩ := into_true Z0 g2 (by simp [stepA, lV]) a1 a3
    exact ⟨_, T, hT, s3, b1, b2⟩

/-- **What the check accepts is true of the network that was trained**, for streams of any length, and any number of exchanges of its memory with that of
another past, told to the program or, if the program cannot see it, not told. The work: number of classes, times pieces of the input, times the size. -/
theorem ball_sound (ok : plain n k = true) {all : Array Node} {h0 z0 : List ℤ} (st : starting n k all h0 z0 = true) (g : ∀ v < all.size, node n k all v = true) :
    Reading n.old.step n.old.answer (k.step n.D) (k.answer n.D) (k.Φ n.D) {x : ℝ | |x| ≤ 1} (reached n.old.step (point n.D h0) {x : ℝ | |x| ≤ 1}) (k.around n.D)
      (k.eps / n.D) ∧ point n.D z0 ∈ k.around n.D (point n.D h0) := by
  have ok' := ok
  simp only [plain, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, List.all_eq_true] at ok'
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨D0, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, hT⟩, hread⟩, _⟩, _⟩, hρ⟩, _⟩, _⟩ := ok'
  have D1 : (0 : ℝ) < n.D := by exact_mod_cast D0
  simp only [starting, Bool.and_eq_true, beq_iff_eq, List.all_eq_true, List.mem_range, decide_eq_true_eq] at st
  obtain ⟨⟨l0, st1⟩, st2⟩ := st
  have hs : Fine k.m fun _ => 0 := ⟨fun i => by simp, by simp⟩
  have pt : ∀ i, (n.D : ℝ) * point n.D h0 i = (h0.getD i 0 : ℤ) := fun i => by simp only [point]; field_simp
  have first : ∃ (v : ℕ) (a : Node), all[v]? = some a ∧ point n.D h0 ∈ a.set n.D k.m := by
    split at st1
    · simp at st1
    · rename_i a ha
      simp only [Bool.and_eq_true, beq_iff_eq, List.all_eq_true, List.mem_range, decide_eq_true_eq, List.isEmpty_iff] at st1
      refine ⟨0, a, ha, fun _ => 0, hs, fun i hi => ?_⟩
      obtain ⟨⟨c, g0⟩, r⟩ := st1.2 i (by omega)
      show Enc _ _ ((n.D : ℝ) * point n.D h0 i)
      rw [pt, Enc, val, c, g0]; simp only [dot, add_zero, sub_self, abs_zero]; exact_mod_cast r
  have every : ∀ h ∈ reached n.old.step (point n.D h0) {x : ℝ | |x| ≤ 1}, ∃ (v : ℕ) (a : Node), all[v]? = some a ∧ h ∈ a.set n.D k.m := by
    rintro h ⟨l, hl, rfl⟩
    induction l using List.reverseRecOn with
    | nil => exact first
    | append_singleton l x ih =>
      obtain ⟨v, a, hv, ha⟩ := ih fun y hy => hl y (by simp [hy])
      rw [List.foldl_append]
      exact (node_true ok (g v (Array.getElem?_eq_some_iff.1 hv).1) hv ha (hl x (by simp))).2
  have right : ∀ h ∈ reached n.old.step (point n.D h0) {x : ℝ | |x| ≤ 1}, ∀ z ∈ k.around n.D h, ∀ x : ℝ, |x| ≤ 1 →
      k.step n.D z x ∈ k.around n.D (n.old.step h x) ∧ |n.old.answer (n.old.step h x) - k.answer n.D z x| ≤ k.eps / n.D := fun h hh z hz x hx => by
    obtain ⟨v, a, hv, ha⟩ := every h hh
    exact (node_true ok (g v (Array.getElem?_eq_some_iff.1 hv).1) hv ha hx).1 z hz
  refine ⟨⟨?_, fun h _ j hj => ?_, fun h hh z hz x hx => (right h hh z hz x hx).1, fun h hh z hz x hx => (right h hh z hz x hx).2⟩, fun j hj => ?_⟩
  · rintro h ⟨l, hl, rfl⟩ x hx
    exact ⟨l ++ [x], by simpa using fun y hy => hy.elim (hl y) (fun e => e ▸ hx), by simp⟩
  · rw [sub_self, mul_zero, abs_zero, List.getD_eq_getElem?_getD]
    rcases e : k.ρ[j]? with _ | r
    · simp
    · simpa [e] using hρ r (List.mem_of_getElem? e)
  · have eh : EncV (fun _ => 0) (h0.map .const) (fun i => n.D * point n.D h0 i) := fun i hi => by
      have hi' : i < h0.length := by simpa using hi
      have := enc_const (s := fun _ => 0) (h0.getD i 0)
      show Enc _ _ ((n.D : ℝ) * point n.D h0 i)
      rw [pt]; simpa [at', List.getD, hi'] using this
    have er := readA_true (k := k) D0 hT hread (by simpa using l0) hs eh
    have a := (((enc_const (s := fun _ => 0) (z0.getD j 0 * (n.D : ℤ) ^ 4)).add ((er j (by simpa [readA] using hj)).scale (-1))).most hs).trans (Int.cast_le.2 (st2 j hj))
    push_cast at a
    have e : (z0.getD j 0 : ℝ) * n.D ^ 4 + -1 * (n.D ^ 5 * k.Φ n.D (point n.D h0) j) = n.D ^ 4 * (n.D * (point n.D z0 j - k.Φ n.D (point n.D h0) j)) := by
      simp only [point]; field_simp; ring
    rw [e, abs_mul, abs_of_pos (by positivity : (0 : ℝ) < n.D ^ 4), mul_comm] at a
    exact le_of_mul_le_mul_right a (by positivity)

end Decompile.B

#print axioms Decompile.B.ball_sound

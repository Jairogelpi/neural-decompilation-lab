import Mathlib.Basic.Real.Basic
import Mathlib.Data.List.GetD
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Push

/-!
# A program for a recurrent network, with its place in the memory, proved for every stream and every intervention

Part 1 is for any machine: if the memory is always `E z + rest`, with the rest in one fixed set `K`, then the program is right for
every stream **and** for any number of changes inside the memory, at any time.
Part 2 is a checker for ReLU networks with whole numbers, and the proof that what it accepts is true. The text is in `theory/DECOMPILE.md`.
-/

namespace Decompile

/-! ## Part 1. What a certificate of the mechanism gives -/

section Any

variable {H X Z : Type*} [AddCommGroup H]

/-- What can be done to the machine at each moment: give it an input, change ONLY the number of the program inside its memory
to `v`, or change ONLY all the rest to `d`. -/
inductive Act (X Z H : Type*)
  | input (x : X)
  | setNumber (v : Z)
  | setRest (d : H)

/-- The memory of the network and the state of the program, after one act. The program does not see `setRest`. -/
def act (F : H → X → H) (f : Z → X → Z) (E : Z → H) (s : H × Z) : Act X Z H → H × Z
  | .input x => (F s.1 x, f s.2 x)
  | .setNumber v => (s.1 - E s.2 + E v, v)
  | .setRest d => (E s.2 + d, s.2)

/-- What is allowed: inputs of `I`, numbers of `C`, rests of `K`. -/
def Allowed (I : Set X) (C : Set Z) (K : Set H) : Act X Z H → Prop
  | .input x => x ∈ I
  | .setNumber v => v ∈ C
  | .setRest d => d ∈ K

/-- One step, from any number of `C` and any rest of `K`. This is all that has to be checked. -/
structure Certificate (F : H → X → H) (o : H → ℝ) (f : Z → X → Z) (g : Z → X → ℝ) (E : Z → H)
    (I : Set X) (C : Set Z) (K : Set H) (ε : ℝ) : Prop where
  number : ∀ h z x, z ∈ C → h - E z ∈ K → x ∈ I → f z x ∈ C
  rest : ∀ h z x, z ∈ C → h - E z ∈ K → x ∈ I → F h x - E (f z x) ∈ K
  near : ∀ h z x, z ∈ C → h - E z ∈ K → x ∈ I → |o (F h x) - g z x| ≤ ε

variable {F : H → X → H} {o : H → ℝ} {f : Z → X → Z} {g : Z → X → ℝ} {E : Z → H}
  {I : Set X} {C : Set Z} {K : Set H} {ε : ℝ}

/-- After any list of allowed acts, as long as one wants, the memory is still the program plus a rest of `K`. -/
theorem Certificate.always (c : Certificate F o f g E I C K ε) (l : List (Act X Z H)) {h : H} {z : Z}
    (hz : z ∈ C) (hh : h - E z ∈ K) (ok : ∀ a ∈ l, Allowed I C K a) :
    (l.foldl (act F f E) (h, z)).2 ∈ C ∧
      (l.foldl (act F f E) (h, z)).1 - E (l.foldl (act F f E) (h, z)).2 ∈ K := by
  induction l generalizing h z with
  | nil => exact ⟨hz, hh⟩
  | cons a l ih =>
    have ha := ok a (by simp)
    have hl : ∀ a ∈ l, Allowed I C K a := fun a h => ok a (by simp [h])
    cases a with
    | input x => exact ih (c.number h z x hz hh ha) (c.rest h z x hz hh ha) hl
    | setNumber v => exact ih ha (by simpa using hh) hl
    | setRest d => exact ih hz (by simpa [Allowed] using ha) hl

/-- **The program is the mechanism between steps.** Whatever has been done before, inputs and changes inside the memory in any order
and number, the next answer of the network is that of the program with the same changes, within `ε`. -/
theorem Certificate.every_intervention (c : Certificate F o f g E I C K ε) (l : List (Act X Z H)) {h : H} {z : Z}
    (hz : z ∈ C) (hh : h - E z ∈ K) (ok : ∀ a ∈ l, Allowed I C K a) {x : X} (hx : x ∈ I) :
    |o (F (l.foldl (act F f E) (h, z)).1 x) - g (l.foldl (act F f E) (h, z)).2 x| ≤ ε :=
  let r := c.always l hz hh ok
  c.near _ _ x r.1 r.2 hx

/-- With inputs only, both run alone: the program does not need the network. Every stream, every length. -/
theorem Certificate.every_stream (c : Certificate F o f g E I C K ε) (w : List X) {h : H} {z : Z}
    (hz : z ∈ C) (hh : h - E z ∈ K) (ok : ∀ x ∈ w, x ∈ I) {x : X} (hx : x ∈ I) :
    |o (F (w.foldl F h) x) - g (w.foldl f z) x| ≤ ε := by
  have split : ∀ (w : List X) (h : H) (z : Z),
      (w.map Act.input).foldl (act F f E) (h, z) = (w.foldl F h, w.foldl f z) := by
    intro w; induction w with
    | nil => simp
    | cons a w ih => intro h z; simp [act, ih]
  have := c.every_intervention (w.map Act.input) hz hh (by simpa [Allowed] using ok) hx
  rwa [split] at this

/-- The exchange test of `swap.py`, for EVERY pair of pasts and every future: in the memory after `p`, only the number is changed
for the one after `q`, and from there the network answers as the program from the number of `q`. -/
theorem Certificate.every_exchange (c : Certificate F o f g E I C K ε) (p q w : List X) {h : H} {z : Z}
    (hz : z ∈ C) (hh : h - E z ∈ K) (hp : ∀ x ∈ p, x ∈ I) (hq : ∀ x ∈ q, x ∈ I) (hw : ∀ x ∈ w, x ∈ I) {x : X} (hx : x ∈ I) :
    |o (F (w.foldl F (p.foldl F h - E (p.foldl f z) + E (q.foldl f z))) x) - g (w.foldl f (q.foldl f z)) x| ≤ ε := by
  have reach : ∀ (w : List X) (h : H) (z : Z), z ∈ C → h - E z ∈ K → (∀ x ∈ w, x ∈ I) →
      w.foldl f z ∈ C ∧ w.foldl F h - E (w.foldl f z) ∈ K := by
    intro w; induction w with
    | nil => intro h z a b _; exact ⟨a, b⟩
    | cons x w ih =>
      intro h z a b k
      have kx := k x (by simp)
      exact ih _ _ (c.number h z x a b kx) (c.rest h z x a b kx) (fun y hy => k y (by simp [hy]))
  exact c.every_stream w (reach q h z hz hh hq).1 (by simpa using (reach p h z hz hh hp).2) hw hx

end Any

/-! ## Part 2. The checker

All the parameters are whole numbers over one scale `D`. -/

/-- `a₀ s₀ + a₁ s₁ + ...` -/
def dot : List ℤ → (ℕ → ℝ) → ℝ
  | [], _ => 0
  | a :: as, s => a * s 0 + dot as (fun i => s (i + 1))

/-- A recurrent ReLU network: `h' = V relu(W h + X x + b) + o`, answer `c · h' + off`. All over `D`. -/
structure Net where
  D : ℕ
  W : List (List ℤ)
  X : List ℤ
  b : List ℤ
  V : List (List ℤ)
  o : List ℤ
  c : List ℤ
  off : ℤ

noncomputable def Net.unit (n : Net) (h : ℕ → ℝ) (x : ℝ) (j : ℕ) : ℝ :=
  max 0 ((dot (n.W.getD j []) h + n.X.getD j 0 * x + n.b.getD j 0) / n.D)

noncomputable def Net.step (n : Net) (h : ℕ → ℝ) (x : ℝ) : ℕ → ℝ :=
  fun i => (dot (n.V.getD i []) (n.unit h x) + n.o.getD i 0) / n.D

noncomputable def Net.answer (n : Net) (h : ℕ → ℝ) : ℝ := (dot n.c h + n.off) / n.D

/-- A term `a · vᵢ · vⱼ`, with `v = (1, x, z₀, z₁, ...)`. -/
abbrev Term := ℤ × ℕ × ℕ

def vars (z : ℕ → ℝ) (x : ℝ) : ℕ → ℝ
  | 0 => 1
  | 1 => x
  | i + 2 => z i

/-- The sum of some terms. -/
def sum : List Term → (ℕ → ℝ) → ℝ
  | [], _ => 0
  | (a, i, j) :: l, v => a * (v i * v j) + sum l v

/-- A program: some numbers, a short law for each one, and an answer. -/
structure Prog where
  next : List (List Term)
  out : List Term

noncomputable def Prog.step (D : ℕ) (p : Prog) (z : ℕ → ℝ) (x : ℝ) : ℕ → ℝ := fun i => sum (p.next.getD i []) (vars z x) / D

noncomputable def Prog.answer (D : ℕ) (p : Prog) (z : ℕ → ℝ) (x : ℝ) : ℝ := sum p.out (vars z x) / D

/-- What the search gives and the checker does not trust: the address `E`, the axes of the rest (`T`, and `G` with `G T = δ`), its
sizes `ρ`, the range of each number as (pieces, half of a piece), the pieces of the input, and the distance. -/
structure Cert where
  E : List (List Term)
  T : List (List ℤ)
  G : List (List ℤ)
  δ : ℕ
  ρ : List ℤ
  grid : List (ℕ × ℤ)
  pieces : ℕ
  half : ℤ
  Q : ℕ
  eps : ℤ

/-- Where the number `z` of the program is written in the memory. -/
noncomputable def Cert.address (D : ℕ) (k : Cert) (z : ℕ → ℝ) : ℕ → ℝ := fun i => sum (k.E.getD i []) (vars z 0) / D

/-- The numbers allowed. -/
def Cert.numbers (D : ℕ) (k : Cert) : Set (ℕ → ℝ) :=
  {z | ∀ i, i < k.grid.length → |D * z i| ≤ (k.grid.getD i (0, 0)).1 * (k.grid.getD i (0, 0)).2}

/-- The rests allowed: one fixed box in the axes `T`. -/
def Cert.rests (D : ℕ) (k : Cert) : Set (ℕ → ℝ) :=
  {d | ∀ j, j < k.T.length → |D ^ 3 * dot (k.T.getD j []) d| ≤ k.ρ.getD j 0}

/-! ### Sums of symbols: `c + g₀ s₀ + g₁ s₁ + ... ± r`, with every symbol in [-1, 1] -/

structure AF where
  c : ℤ
  g : List ℤ
  r : ℤ

def val (f : AF) (s : ℕ → ℝ) : ℝ := f.c + dot f.g s

/-- `f` holds the number `v`. -/
def Enc (s : ℕ → ℝ) (f : AF) (v : ℝ) : Prop := |v - val f s| ≤ f.r

def gadd : List ℤ → List ℤ → List ℤ
  | [], b => b
  | a, [] => a
  | a :: as, b :: bs => (a + b) :: gadd as bs

def norm1 : List ℤ → ℤ
  | [] => 0
  | a :: as => |a| + norm1 as

def AF.const (a : ℤ) : AF := ⟨a, [], 0⟩
def AF.add (f h : AF) : AF := ⟨f.c + h.c, gadd f.g h.g, f.r + h.r⟩
def AF.scale (k : ℤ) (f : AF) : AF := ⟨k * f.c, f.g.map (k * ·), |k| * f.r⟩
def AF.mul (f h : AF) : AF :=
  let F := norm1 f.g
  let H := norm1 h.g
  ⟨f.c * h.c, gadd (h.g.map (f.c * ·)) (f.g.map (h.c * ·)), F * H + f.r * (|h.c| + H) + h.r * (|f.c| + F) + f.r * h.r⟩
/-- The largest size of what it holds. -/
def AF.most (f : AF) : ℤ := |f.c| + norm1 f.g + f.r

/-- `Q · relu`: exact if the sign is known; if not, a line between 0 and the function. -/
def AF.relu (Q : ℕ) (f : AF) : AF :=
  let w := norm1 f.g + f.r
  let lo := f.c - w
  let hi := f.c + w
  if 0 ≤ lo then f.scale Q
  else if hi ≤ 0 then .const 0
  else
    let p := max 0 (min (Q : ℤ) (Q * hi / (hi - lo)))
    let M := max (-(p * lo)) ((Q - p) * hi)
    ⟨p * f.c + M / 2, f.g.map (p * ·), p * f.r + (M - M / 2)⟩

def dotA : List ℤ → List AF → AF
  | w :: ws, f :: fs => (f.scale w).add (dotA ws fs)
  | _, _ => .const 0

def at' (l : List AF) (i : ℕ) : AF := l.getD i (.const 0)

def sumA : List Term → List AF → AF
  | [], _ => .const 0
  | (a, i, j) :: l, v => (((at' v i).mul (at' v j)).scale a).add (sumA l v)

section Symbols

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

theorem dot_smul (k : ℝ) (a : List ℤ) (s : ℕ → ℝ) : dot a (fun i => k * s i) = k * dot a s := by
  induction a generalizing s with
  | nil => simp [dot]
  | cons x a ih => simp only [dot, ih]; ring

theorem norm1_nonneg (a : List ℤ) : 0 ≤ norm1 a := by
  induction a with
  | nil => simp [norm1]
  | cons x a ih => simp only [norm1]; positivity

theorem abs_dot (a : List ℤ) {s : ℕ → ℝ} (hs : ∀ i, |s i| ≤ 1) : |dot a s| ≤ norm1 a := by
  induction a generalizing s with
  | nil => simp [dot, norm1]
  | cons x a ih =>
    simp only [dot, norm1]; push_cast
    refine (abs_add_le _ _).trans (add_le_add ?_ (ih fun i => hs (i + 1)))
    rw [abs_mul]
    exact mul_le_of_le_one_right (abs_nonneg _) (hs 0)

variable {s : ℕ → ℝ}

theorem Enc.r_nonneg {f : AF} {v : ℝ} (h : Enc s f v) : (0 : ℝ) ≤ f.r := (abs_nonneg _).trans h

theorem enc_const (a : ℤ) : Enc s (.const a) a := by simp [Enc, val, AF.const, dot]

theorem enc_zero : Enc s (.const 0) 0 := by simpa using enc_const (s := s) 0

theorem Enc.add {f h : AF} {v w : ℝ} (a : Enc s f v) (b : Enc s h w) : Enc s (f.add h) (v + w) := by
  simp only [Enc, val, AF.add, dot_gadd] at *; push_cast
  calc _ = |(v - (f.c + dot f.g s)) + (w - (h.c + dot h.g s))| := by congr 1; ring
    _ ≤ _ := (abs_add_le _ _).trans (add_le_add a b)

theorem Enc.scale {f : AF} {v : ℝ} (k : ℤ) (a : Enc s f v) : Enc s (f.scale k) (k * v) := by
  simp only [Enc, val, AF.scale, dot_map] at *; push_cast
  calc _ = |(k : ℝ) * (v - (f.c + dot f.g s))| := by congr 1; ring
    _ ≤ _ := by rw [abs_mul]; exact mul_le_mul_of_nonneg_left a (abs_nonneg _)

theorem Enc.mul {f h : AF} {v w : ℝ} (hs : ∀ i, |s i| ≤ 1) (a : Enc s f v) (b : Enc s h w) : Enc s (f.mul h) (v * w) := by
  have ra := a.r_nonneg
  have rb := b.r_nonneg
  have A := abs_dot f.g hs
  have B := abs_dot h.g hs
  have nA := (abs_nonneg _).trans A
  have nB := (abs_nonneg _).trans B
  simp only [Enc, val, AF.mul, dot_gadd, dot_map] at *; push_cast
  set x := dot f.g s
  set y := dot h.g s
  set d := v - (f.c + x) with hd
  set e := w - (h.c + y) with he
  have : v * w - (f.c * h.c + (f.c * y + h.c * x)) = x * y + d * (h.c + y) + e * (f.c + x) + d * e := by rw [hd, he]; ring
  rw [this]
  have h1 : |x * y| ≤ norm1 f.g * norm1 h.g := by rw [abs_mul]; exact mul_le_mul A B (abs_nonneg _) nA
  have h2 : |d * (h.c + y)| ≤ f.r * (|(h.c : ℝ)| + norm1 h.g) := by
    rw [abs_mul]; exact mul_le_mul a ((abs_add_le _ _).trans (by linarith)) (abs_nonneg _) ra
  have h3 : |e * (f.c + x)| ≤ h.r * (|(f.c : ℝ)| + norm1 f.g) := by
    rw [abs_mul]; exact mul_le_mul b ((abs_add_le _ _).trans (by linarith)) (abs_nonneg _) rb
  have h4 : |d * e| ≤ f.r * h.r := by rw [abs_mul]; exact mul_le_mul a b (abs_nonneg _) ra
  have t1 := abs_add_le (x * y + d * (h.c + y) + e * (f.c + x)) (d * e)
  have t2 := abs_add_le (x * y + d * (h.c + y)) (e * (f.c + x))
  have t3 := abs_add_le (x * y) (d * (h.c + y))
  linarith

theorem Enc.most {f : AF} {v : ℝ} (hs : ∀ i, |s i| ≤ 1) (a : Enc s f v) : |v| ≤ f.most := by
  have A := abs_dot f.g hs
  simp only [Enc, val, AF.most] at *; push_cast
  have : v = (v - (f.c + dot f.g s)) + (f.c + dot f.g s) := by ring
  rw [this]
  have t1 := abs_add_le (v - (f.c + dot f.g s)) (f.c + dot f.g s)
  have t2 := abs_add_le (f.c : ℝ) (dot f.g s)
  linarith

theorem Enc.relu {f : AF} {v : ℝ} (Q : ℕ) (hs : ∀ i, |s i| ≤ 1) (a : Enc s f v) : Enc s (f.relu Q) (Q * max 0 v) := by
  have A := abs_le.1 (abs_dot f.g hs)
  have a' := a
  simp only [Enc, val] at a'
  have a'' := abs_le.1 a'
  have lo : ((f.c - (norm1 f.g + f.r) : ℤ) : ℝ) ≤ v := by push_cast; linarith [A.1, a''.1]
  have hi : v ≤ ((f.c + (norm1 f.g + f.r) : ℤ) : ℝ) := by push_cast; linarith [A.2, a''.2]
  unfold AF.relu
  simp only
  split_ifs with h1 h2
  · have : (0 : ℝ) ≤ v := le_trans (by exact_mod_cast h1) lo
    rw [max_eq_right this]
    exact_mod_cast a.scale (Q : ℤ)
  · have : v ≤ 0 := hi.trans (by exact_mod_cast h2)
    rw [max_eq_left this, mul_zero]; exact enc_zero
  · set l := f.c - (norm1 f.g + f.r)
    set u := f.c + (norm1 f.g + f.r)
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
    simp only [val, AF.scale, dot_map] at line
    rw [abs_of_nonneg p0] at line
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

theorem enc_sum {l : List Term} {fs : List AF} {v : ℕ → ℝ} (hs : ∀ i, |s i| ≤ 1) (h : EncV s fs v)
    (ok : ∀ t ∈ l, t.2.1 < fs.length ∧ t.2.2 < fs.length) : Enc s (sumA l fs) (sum l v) := by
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

theorem dot_sym (i : ℕ) (a : ℤ) (s : ℕ → ℝ) : dot (List.replicate i 0 ++ [a]) s = a * s i := by
  induction i generalizing s with
  | zero => simp [dot]
  | succ i ih => simp [List.replicate_succ, dot, ih]

end Symbols

/-! ### The check -/

/-- The symbol number `i`, `a` wide, around `c`. -/
def sym (c : ℤ) (i : ℕ) (a : ℤ) : AF := ⟨c, List.replicate i 0 ++ [a], 0⟩

/-- `Σⱼ gⱼ Tⱼ` -/
def comb : List ℤ → List (List ℤ) → List ℤ
  | g :: gs, t :: ts => gadd (t.map (g * ·)) (comb gs ts)
  | _, _ => []

/-- Everything of the certificate that does not depend on the piece. -/
def shape (n : Net) (p : Prog) (k : Cert) : Bool :=
  let m := k.T.length
  let v := k.grid.length + 2
  0 < n.D && 0 < k.δ && 0 < k.Q && k.G.length == m && k.E.length == m && p.next.length == k.grid.length
    && k.pieces * k.half == n.D && n.V.length == m && n.X.length == n.W.length && n.b.length == n.W.length
    && n.W.all (·.length ≤ m) && n.c.length ≤ m && n.V.all (·.length ≤ n.W.length)
    && k.G.all (·.length ≤ m) && k.T.all (·.length ≤ m)
    && (List.range m).all (fun i => comb (k.G.getD i []) k.T == List.replicate i 0 ++ (k.δ : ℤ) :: List.replicate (m - i - 1) 0)
    && k.E.all (·.all fun t => t.2.1 < v && t.2.2 < v)
    && p.next.all (·.all fun t => t.2.1 < v && t.2.2 < v)
    && p.out.all (fun t => t.2.1 < v && t.2.2 < v) && k.grid.all (0 < ·.1)

section Piece

variable (n : Net) (p : Prog) (k : Cert) (cz : List ℤ) (cx : ℤ)

/-- The input, the numbers of the program and the rest, in a piece. Each line says what it holds; the powers of `D` keep it whole. -/
def xA : AF := sym cx 0 k.half                                                                         -- D x
def zA : List AF := (List.range k.grid.length).map fun i => sym (cz.getD i 0) (1 + i) (k.grid.getD i (0, 0)).2     -- D z
def eA : List AF := (List.range k.T.length).map fun j => sym 0 (1 + k.grid.length + j) (k.ρ.getD j 0)              -- D³ T rest
def vA : List AF := .const n.D :: xA k cx :: zA k cz                                                   -- D (1, x, z)
def v0A : List AF := .const n.D :: .const 0 :: zA k cz                                                 -- D (1, 0, z)
/-- The memory: D³ δ h -/
def hA : List AF := (List.range k.T.length).map fun i =>
  ((sumA (k.E.getD i []) (v0A n k cz)).scale k.δ).add (dotA (k.G.getD i []) (eA k))
/-- The units: Q D⁴ δ relu(...) -/
def uA (h : List AF) : List AF := (List.range n.W.length).map fun j =>
  (((dotA (n.W.getD j []) h).add ((xA k cx).scale (n.X.getD j 0 * ((n.D : ℤ) ^ 2 * k.δ)))).add
    (.const (n.b.getD j 0 * ((n.D : ℤ) ^ 3 * k.δ)))).relu k.Q
/-- The next memory: Q D⁵ δ h' -/
def hA' (u : List AF) : List AF := (List.range k.T.length).map fun i =>
  (dotA (n.V.getD i []) u).add (.const (n.o.getD i 0 * (k.Q * (n.D : ℤ) ^ 4 * k.δ)))
/-- The next numbers: D³ z' -/
def zA' : List AF := (List.range k.grid.length).map fun i => sumA (p.next.getD i []) (vA n k cz cx)
/-- The next rest: Q D⁷ δ (h' - E z') -/
def dA (h' z' : List AF) : List AF := (List.range k.T.length).map fun i =>
  ((at' h' i).scale ((n.D : ℤ) ^ 2)).add
    ((sumA (k.E.getD i []) (.const ((n.D : ℤ) ^ 3) :: .const 0 :: z')).scale (-(k.Q * k.δ : ℤ)))
/-- The distance: Q D⁶ δ (answer of the network - answer of the program) -/
def aA (h' : List AF) : AF :=
  ((dotA n.c h').add (.const (n.off * (k.Q * (n.D : ℤ) ^ 5 * k.δ)))).add
    ((sumA p.out (vA n k cz cx)).scale (-(k.Q * (n.D : ℤ) ^ 3 * k.δ : ℤ)))

/-- After the step the numbers are in their range, the rest in its box, and the answers near. -/
def after (h' z' : List AF) : Bool :=
  (List.range k.grid.length).all (fun i => (at' z' i).most ≤ (k.grid.getD i (0, 0)).1 * (k.grid.getD i (0, 0)).2 * (n.D : ℤ) ^ 2)
    && (List.range k.T.length).all (fun j =>
      (dotA (k.T.getD j []) (dA n k h' z')).most ≤ k.ρ.getD j 0 * (k.Q * (n.D : ℤ) ^ 4 * k.δ))
    && (aA n p k cz cx h').most ≤ k.eps * (k.Q * (n.D : ℤ) ^ 5 * k.δ)

/-- One piece: the numbers of the program around `cz`, the input around `cx`, and every rest. -/
def piece : Bool := after n p k cz cx (hA' n k (uA n k cx (hA n k cz))) (zA' n p k cz cx)

end Piece

/-- The middles of `N` pieces that are `2 a` wide. -/
def middles (N : ℕ) (a : ℤ) : List ℤ := (List.range N).map fun i : ℕ => a * (2 * (i : ℤ) + 1 - N)

def boxes : List (ℕ × ℤ) → List (List ℤ)
  | [] => [[]]
  | (N, a) :: l => (middles N a).flatMap fun c => (boxes l).map (c :: ·)

def check (n : Net) (p : Prog) (k : Cert) : Bool :=
  shape n p k && (boxes k.grid).all fun cz => (middles k.pieces k.half).all fun cx => piece n p k cz cx

/-! ### What it accepts is true -/

section Sound

theorem sum_smul (l : List Term) (a : ℝ) (v : ℕ → ℝ) : sum l (fun i => a * v i) = a ^ 2 * sum l v := by
  induction l with
  | nil => simp [sum]
  | cons t l ih => obtain ⟨c, i, j⟩ := t; simp only [sum, ih]; ring

theorem dot_zero (g : List ℤ) : dot g (fun _ => 0) = 0 := by
  induction g with
  | nil => rfl
  | cons a g ih => simp [dot, ih]

theorem dot_comb (g : List ℤ) (T : List (List ℤ)) (d : ℕ → ℝ) :
    dot (comb g T) d = dot g (fun j => dot (T.getD j []) d) := by
  induction g generalizing T with
  | nil => simp [comb, dot]
  | cons a g ih => cases T with
    | nil => simp [comb, dot, dot_zero]
    | cons t T => simp [comb, dot, dot_gadd, dot_map, ih]

theorem dot_replicate (r : ℕ) (d : ℕ → ℝ) : dot (List.replicate r 0) d = 0 := by
  induction r generalizing d with
  | zero => rfl
  | succ r ih => simp [List.replicate_succ, dot, ih]

theorem dot_one (i r : ℕ) (a : ℤ) (d : ℕ → ℝ) : dot (List.replicate i 0 ++ a :: List.replicate r 0) d = a * d i := by
  induction i generalizing d with
  | zero => simp [dot, dot_replicate]
  | succ i ih => simp [List.replicate_succ, dot, ih]

theorem middle {N : ℕ} {a : ℤ} (N0 : 0 < N) {t : ℝ} (ht : |t| ≤ N * a) : ∃ c ∈ middles N a, |t - c| ≤ a := by
  have a0 : (0 : ℝ) ≤ a := by
    by_contra h
    have : (N : ℝ) * a < 0 := mul_neg_of_pos_of_neg (by exact_mod_cast N0) (not_le.1 h)
    linarith [abs_nonneg t]
  have ht := abs_le.1 ht
  -- the first piece that ends after `t`
  have ex : ∃ i : ℕ, t ≤ a * (2 * (i : ℝ) + 2 - N) := ⟨N, by nlinarith [ht.2]⟩
  classical
  let i := Nat.find ex
  have hi : t ≤ a * (2 * (i : ℝ) + 2 - N) := Nat.find_spec ex
  have lt : i < N := by
    have : i ≤ N - 1 := Nat.find_min' ex (by
      have : ((N - 1 : ℕ) : ℝ) = N - 1 := by push_cast [Nat.cast_sub (Nat.one_le_iff_ne_zero.2 N0.ne')]; ring
      rw [this]; nlinarith [ht.2])
    omega
  have low : a * (2 * (i : ℝ) - N) ≤ t := by
    rcases Nat.eq_zero_or_pos i with h | h
    · rw [h]; push_cast; nlinarith [ht.1]
    · have := Nat.find_min ex (m := i - 1) (by omega)
      have e : ((i - 1 : ℕ) : ℝ) = i - 1 := by push_cast [Nat.cast_sub h]; ring
      rw [e] at this
      have := not_le.1 this
      nlinarith
  refine ⟨a * (2 * i + 1 - N), List.mem_map.2 ⟨i, List.mem_range.2 lt, rfl⟩, ?_⟩
  push_cast
  exact abs_le.2 ⟨by nlinarith, by nlinarith⟩

theorem box {l : List (ℕ × ℤ)} {t : ℕ → ℝ} (N0 : ∀ q ∈ l, 0 < q.1)
    (ht : ∀ i, i < l.length → |t i| ≤ (l.getD i (0, 0)).1 * (l.getD i (0, 0)).2) :
    ∃ c ∈ boxes l, ∀ i, i < l.length → |t i - (c.getD i 0 : ℤ)| ≤ (l.getD i (0, 0)).2 := by
  induction l generalizing t with
  | nil => exact ⟨[], by simp [boxes], by simp⟩
  | cons q l ih =>
    obtain ⟨N, a⟩ := q
    obtain ⟨c, hc, h0⟩ := middle (N0 (N, a) (by simp)) (t := t 0) (by simpa using ht 0 (by simp))
    obtain ⟨cs, hcs, h1⟩ := ih (t := fun i => t (i + 1)) (fun q hq => N0 q (by simp [hq]))
      (fun i hi => by simpa using ht (i + 1) (by simpa using hi))
    refine ⟨c :: cs, List.mem_flatMap.2 ⟨c, hc, List.mem_map.2 ⟨cs, hcs, rfl⟩⟩, fun i hi => ?_⟩
    cases i with
    | zero => simpa using h0
    | succ i => simpa using h1 i (by simpa using hi)

theorem part {v : ℝ} {a : ℤ} (h : |v| ≤ a) : |v / a| ≤ 1 ∧ (a : ℝ) * (v / a) = v := by
  rcases eq_or_ne (a : ℝ) 0 with e | e
  · have : v = 0 := by rw [e] at h; exact abs_nonpos_iff.1 h
    simp [this]
  · have a0 : (0 : ℝ) < a := lt_of_le_of_ne ((abs_nonneg v).trans h) e.symm
    exact ⟨by rw [abs_div, abs_of_pos a0]; exact (div_le_one a0).2 h, by field_simp⟩

theorem enc_sym {s : ℕ → ℝ} {c a : ℤ} {i : ℕ} {v : ℝ} (h : (a : ℝ) * s i = v - c) : Enc s (sym c i a) v := by
  simp [Enc, val, sym, dot_sym, h]

theorem max_mul {K : ℝ} (h : 0 ≤ K) (u : ℝ) : max 0 (K * u) = K * max 0 u := by
  rw [mul_max_of_nonneg _ _ h, mul_zero]

/-- The last part of the check, for any lists that hold the next memory and the next numbers. -/
theorem after_true {n : Net} {p : Prog} {k : Cert} {cz : List ℤ} {cx : ℤ} {s : ℕ → ℝ} {H Z : List AF} {h' z' : ℕ → ℝ} {g : ℝ}
    (hs : ∀ i, |s i| ≤ 1) (D1 : (0 : ℝ) < n.D) (δ1 : (0 : ℝ) < k.δ) (Q1 : (0 : ℝ) < k.Q)
    (lH : H.length = k.T.length) (lZ : Z.length = k.grid.length)
    (eh : EncV s H (fun i => k.Q * n.D ^ 5 * k.δ * h' i)) (ez : EncV s Z (fun i => n.D ^ 3 * z' i))
    (eg : Enc s (sumA p.out (vA n k cz cx)) (n.D ^ 2 * g))
    (termsE : ∀ i, ∀ t ∈ k.E.getD i [], t.2.1 < k.grid.length + 2 ∧ t.2.2 < k.grid.length + 2)
    (hT : ∀ j, j < k.T.length → (k.T.getD j []).length ≤ k.T.length) (hc : n.c.length ≤ k.T.length)
    (good : after n p k cz cx H Z = true) :
    z' ∈ k.numbers n.D ∧ h' - k.address n.D z' ∈ k.rests n.D ∧ |n.answer h' - g / n.D| ≤ k.eps / n.D := by
  have ev : EncV s (.const ((n.D : ℤ) ^ 3) :: .const 0 :: Z) (fun i => n.D ^ 3 * vars z' 0 i) := by
    intro i hi
    match i with
    | 0 =>
      have := enc_const (s := s) ((n.D : ℤ) ^ 3)
      push_cast at this
      simpa only [at', vars, mul_one, List.getD_cons_zero] using this
    | 1 => simpa only [at', vars, mul_zero, List.getD_cons_succ, List.getD_cons_zero] using enc_zero (s := s)
    | i + 2 =>
      simp only [List.length_cons] at hi
      simpa only [at', vars, List.getD_cons_succ] using ez i (by omega)
  have ed : EncV s (dA n k H Z) (fun i => k.Q * n.D ^ 7 * k.δ * (h' - k.address n.D z') i) := by
    refine encV_range fun i hi => ?_
    have a := (eh i (by omega)).scale ((n.D : ℤ) ^ 2)
    have b := (enc_sum hs ev (l := k.E.getD i []) (fun t ht => by
      simp only [List.length_cons, lZ]; exact termsE i t ht)).scale (-(k.Q * k.δ : ℤ))
    rw [sum_smul] at b
    have e : (k.Q : ℝ) * n.D ^ 7 * k.δ * (h' - k.address n.D z') i =
        (((n.D : ℤ) ^ 2 : ℤ) : ℝ) * (k.Q * n.D ^ 5 * k.δ * h' i) +
          ((-(k.Q * k.δ : ℤ) : ℤ) : ℝ) * ((n.D ^ 3) ^ 2 * sum (k.E.getD i []) (vars z' 0)) := by
      rw [Pi.sub_apply, Cert.address]; push_cast; field_simp; ring
    rw [e]
    exact a.add b
  have ld : (dA n k H Z).length = k.T.length := by simp only [dA, List.length_map, List.length_range]
  simp only [after, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_range] at good
  obtain ⟨⟨g1, g2⟩, g3⟩ := good
  generalize dA n k H Z = L at ed ld g2
  refine ⟨fun i hi => ?_, fun j hj => ?_, ?_⟩
  · have c := ((ez i (by omega)).most hs).trans (Int.cast_le.2 (g1 i hi))
    push_cast at c
    have e : (n.D : ℝ) ^ 3 * z' i = n.D ^ 2 * (n.D * z' i) := by ring
    rw [e, abs_mul, abs_of_pos (by positivity : (0 : ℝ) < n.D ^ 2), mul_comm] at c
    exact le_of_mul_le_mul_right c (by positivity)
  · have c := ((enc_dot ed (w := k.T.getD j []) (by rw [ld]; exact hT j hj)).most hs).trans (Int.cast_le.2 (g2 j hj))
    rw [dot_smul] at c
    push_cast at c
    have e : (k.Q : ℝ) * n.D ^ 7 * k.δ * dot (k.T.getD j []) (h' - k.address n.D z') =
        (k.Q * n.D ^ 4 * k.δ) * (n.D ^ 3 * dot (k.T.getD j []) (h' - k.address n.D z')) := by ring
    rw [e, abs_mul, abs_of_pos (by positivity : (0 : ℝ) < k.Q * n.D ^ 4 * k.δ), mul_comm] at c
    exact le_of_mul_le_mul_right c (by positivity)
  · have a := ((enc_dot eh (w := n.c) (by omega)).add (enc_const (n.off * (k.Q * (n.D : ℤ) ^ 5 * k.δ)))).add
      (eg.scale (-(k.Q * (n.D : ℤ) ^ 3 * k.δ : ℤ)))
    rw [dot_smul] at a
    have c := (a.most hs).trans (Int.cast_le.2 g3)
    push_cast at c
    have e : (k.Q : ℝ) * n.D ^ 5 * k.δ * dot n.c h' + n.off * (k.Q * n.D ^ 5 * k.δ) +
        -(k.Q * n.D ^ 3 * k.δ) * (n.D ^ 2 * g) = (k.Q * n.D ^ 5 * k.δ) * (n.D * (n.answer h' - g / n.D)) := by
      rw [Net.answer]; field_simp; ring
    rw [e, abs_mul, abs_of_pos (by positivity : (0 : ℝ) < k.Q * n.D ^ 5 * k.δ), mul_comm] at c
    have c := le_of_mul_le_mul_right c (by positivity)
    rw [abs_mul, abs_of_pos D1, mul_comm] at c
    exact (le_div_iff₀ D1).2 c

set_option maxHeartbeats 1000000 in
/-- **What the checker accepts is a certificate of the mechanism**: with it, `Certificate.every_stream`,
`Certificate.every_intervention` and `Certificate.every_exchange` hold for this network and this program. -/
theorem sound {n : Net} {p : Prog} {k : Cert} (ok : check n p k = true) :
    Certificate n.step n.answer (p.step n.D) (p.answer n.D) (k.address n.D) {x : ℝ | |x| ≤ 1} (k.numbers n.D) (k.rests n.D)
      (k.eps / n.D) := by
  simp only [check, shape, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, List.all_eq_true, List.mem_range] at ok
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨D0, δ0⟩, Q0⟩, lG⟩, lE⟩, lp⟩, lx⟩, lV⟩, lX⟩, lb⟩, hW⟩, hc⟩, hV⟩, hG⟩, hT⟩, hGT⟩, hE⟩, hnext⟩, hout⟩, N0⟩, all⟩ := ok
  have key : ∀ h z x, z ∈ k.numbers n.D → h - k.address n.D z ∈ k.rests n.D → x ∈ {x : ℝ | |x| ≤ 1} →
      p.step n.D z x ∈ k.numbers n.D ∧ n.step h x - k.address n.D (p.step n.D z x) ∈ k.rests n.D ∧
        |n.answer (n.step h x) - p.answer n.D z x| ≤ k.eps / n.D := by
    intro h z x hz hr hx
    have D1 : (0 : ℝ) < n.D := by exact_mod_cast D0
    have δ1 : (0 : ℝ) < k.δ := by exact_mod_cast δ0
    have Q1 : (0 : ℝ) < k.Q := by exact_mod_cast Q0
    obtain ⟨cz, hcz, near_z⟩ := box (l := k.grid) (t := fun i => n.D * z i) (fun q hq => N0 q hq) hz
    have lx' : (k.pieces : ℝ) * k.half = n.D := by exact_mod_cast lx
    have P0 : 0 < k.pieces := by
      rcases Nat.eq_zero_or_pos k.pieces with e | e
      · rw [e] at lx'; simp at lx'; exact absurd lx'.symm D1.ne'
      · exact e
    obtain ⟨cx, hcx, near_x⟩ := middle (N := k.pieces) (a := k.half) P0 (t := n.D * x) (by
      rw [lx', abs_mul, abs_of_pos D1]; exact mul_le_of_le_one_right D1.le hx)
    have good := all cz hcz cx hcx
    set q := k.grid.length with hq
    set m := k.T.length with hm
    set d := h - k.address n.D z with hd
    let s : ℕ → ℝ := fun l =>
      if l = 0 then (n.D * x - cx) / k.half
      else if l ≤ q then (n.D * z (l - 1) - (cz.getD (l - 1) 0 : ℤ)) / (k.grid.getD (l - 1) (0, 0)).2
      else if l ≤ q + m then (n.D ^ 3 * dot (k.T.getD (l - 1 - q) []) d) / (k.ρ.getD (l - 1 - q) 0 : ℤ)
      else 0
    have hs : ∀ l, |s l| ≤ 1 := by
      intro l
      simp only [s]
      split_ifs with h1 h2 h3
      · exact (part near_x).1
      · exact (part (near_z (l - 1) (by omega))).1
      · exact (part (hr (l - 1 - q) (by omega))).1
      · simp
    have ex : Enc s (xA k cx) (n.D * x) := enc_sym (by simpa [s] using (part near_x).2)
    have ez : EncV s (zA k cz) (fun i => n.D * z i) := by
      refine encV_range fun i hi => enc_sym ?_
      have e1 : ¬ (1 + i = 0) := by omega
      have e2 : 1 + i ≤ q := by omega
      have e3 : 1 + i - 1 = i := by omega
      simp only [s, e1, e2, e3, ite_true, ite_false]
      exact (part (near_z i hi)).2
    have ee : EncV s (eA k) (fun j => n.D ^ 3 * dot (k.T.getD j []) d) := by
      refine encV_range fun j hj => enc_sym ?_
      have e1 : ¬ (1 + q + j = 0) := by omega
      have e2 : ¬ (1 + q + j ≤ q) := by omega
      have e3 : 1 + q + j ≤ q + m := by omega
      have e4 : 1 + q + j - 1 - q = j := by omega
      simp only [s, ← hq, e1, e2, e3, e4, ite_true, ite_false]
      simpa using (part (hr j hj)).2
    have lz : (zA k cz).length = q := by simp [zA, hq]
    have ev : EncV s (vA n k cz cx) (fun i => n.D * vars z x i) := by
      intro i hi
      match i with
      | 0 => simpa [at', vA, vars] using enc_const (s := s) (n.D : ℤ)
      | 1 => simpa [at', vA, vars] using ex
      | i + 2 => simpa [at', vA, vars] using ez i (by simpa [vA] using hi)
    have ev0 : EncV s (v0A n k cz) (fun i => n.D * vars z 0 i) := by
      intro i hi
      match i with
      | 0 => simpa [at', v0A, vars] using enc_const (s := s) (n.D : ℤ)
      | 1 => simpa [at', v0A, vars] using enc_zero (s := s)
      | i + 2 => simpa [at', v0A, vars] using ez i (by simpa [v0A] using hi)
    have termsE : ∀ i, ∀ t ∈ k.E.getD i [], t.2.1 < q + 2 ∧ t.2.2 < q + 2 := by
      intro i t ht
      rcases lt_or_ge i k.E.length with hi | hi
      · rw [List.getD_eq_getElem _ _ hi] at ht; exact hE _ (List.getElem_mem hi) t ht
      · rw [List.getD_eq_default _ _ hi] at ht; simp at ht
    have termsN : ∀ i, ∀ t ∈ p.next.getD i [], t.2.1 < q + 2 ∧ t.2.2 < q + 2 := by
      intro i t ht
      rcases lt_or_ge i p.next.length with hi | hi
      · rw [List.getD_eq_getElem _ _ hi] at ht; exact hnext _ (List.getElem_mem hi) t ht
      · rw [List.getD_eq_default _ _ hi] at ht; simp at ht
    have eh : EncV s (hA n k cz) (fun i => n.D ^ 3 * k.δ * h i) := by
      refine encV_range fun i hi => ?_
      have a := (enc_sum hs ev0 (fun t ht => by simpa [v0A, lz] using termsE i t ht)).scale (k.δ : ℤ)
      have lg : (k.G.getD i []).length ≤ m := by
        rw [List.getD_eq_getElem _ _ (by omega : i < k.G.length)]; exact hG _ (List.getElem_mem _)
      have b := enc_dot ee (w := k.G.getD i []) (by simpa [eA] using lg)
      have e := congrArg (fun l => dot l d) (hGT i hi)
      simp only [dot_comb, dot_one] at e
      rw [sum_smul] at a
      rw [dot_smul, e] at b
      convert a.add b using 1
      have : h i = k.address n.D z i + d i := by simp [hd]
      rw [this, Cert.address]; push_cast; field_simp
    have eu : EncV s (uA n k cx (hA n k cz)) (fun j => k.Q * n.D ^ 4 * k.δ * n.unit h x j) := by
      refine encV_range fun j hj => ?_
      have lw : (n.W.getD j []).length ≤ m := by rw [List.getD_eq_getElem _ _ hj]; exact hW _ (List.getElem_mem _)
      have a := (((enc_dot eh (w := n.W.getD j []) (by simpa [hA] using lw)).add
        (ex.scale (n.X.getD j 0 * ((n.D : ℤ) ^ 2 * k.δ)))).add (enc_const (n.b.getD j 0 * ((n.D : ℤ) ^ 3 * k.δ)))).relu k.Q hs
      rw [dot_smul] at a
      have e : (k.Q : ℝ) * n.D ^ 4 * k.δ * n.unit h x j = k.Q * max 0 (n.D ^ 4 * k.δ *
          ((dot (n.W.getD j []) h + n.X.getD j 0 * x + n.b.getD j 0) / n.D)) := by
        rw [max_mul (by positivity), Net.unit]; ring
      rw [e]
      convert a using 3
      push_cast; field_simp
    have eh' : EncV s (hA' n k (uA n k cx (hA n k cz))) (fun i => k.Q * n.D ^ 5 * k.δ * n.step h x i) := by
      refine encV_range fun i hi => ?_
      have lv : (n.V.getD i []).length ≤ n.W.length := by
        rw [List.getD_eq_getElem _ _ (by omega : i < n.V.length)]; exact hV _ (List.getElem_mem _)
      have a := (enc_dot eu (w := n.V.getD i []) (by simpa [uA] using lv)).add
        (enc_const (n.o.getD i 0 * (k.Q * (n.D : ℤ) ^ 4 * k.δ)))
      rw [dot_smul] at a
      convert a using 1
      rw [Net.step]; push_cast; field_simp
    have ez' : EncV s (zA' n p k cz cx) (fun i => n.D ^ 3 * p.step n.D z x i) := by
      refine encV_range fun i hi => ?_
      have a := enc_sum hs ev (l := p.next.getD i []) (fun t ht => by simpa [vA, lz] using termsN i t ht)
      rw [sum_smul] at a
      convert a using 1
      rw [Prog.step]; field_simp
    have eg := enc_sum hs ev (l := p.out) (fun t ht => by simpa [vA, lz] using hout t ht)
    rw [sum_smul] at eg
    exact after_true hs D1 δ1 Q1 (by simp only [hA', List.length_map, List.length_range])
      (by simp only [zA', List.length_map, List.length_range]) eh' ez' eg termsE
      (fun j hj => by rw [List.getD_eq_getElem _ _ hj]; exact hT _ (List.getElem_mem _)) hc good
  exact ⟨fun h z x a b c => (key h z x a b c).1, fun h z x a b c => (key h z x a b c).2.1, fun h z x a b c => (key h z x a b c).2.2⟩

/-- A real vector written with whole numbers over `D`. -/
noncomputable def point (D : ℕ) (a : List ℤ) : ℕ → ℝ := fun i => a.getD i 0 / D

/-- The first memory of the network and the first numbers of the program are inside. -/
def starts (n : Net) (k : Cert) (h0 z0 : List ℤ) : Bool :=
  let v := AF.const n.D :: .const 0 :: z0.map .const
  let d := (List.range k.T.length).map fun i => (AF.const (h0.getD i 0 * (n.D : ℤ) ^ 2)).add ((sumA (k.E.getD i []) v).scale (-1))
  z0.length == k.grid.length
    && (List.range k.grid.length).all (fun i => |z0.getD i 0| ≤ (k.grid.getD i (0, 0)).1 * (k.grid.getD i (0, 0)).2)
    && (List.range k.T.length).all fun j => (dotA (k.T.getD j []) d).most ≤ k.ρ.getD j 0

theorem starts_true {n : Net} {p : Prog} {k : Cert} {h0 z0 : List ℤ} (ok : check n p k = true) (st : starts n k h0 z0 = true) :
    point n.D z0 ∈ k.numbers n.D ∧ point n.D h0 - k.address n.D (point n.D z0) ∈ k.rests n.D := by
  simp only [check, shape, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, List.all_eq_true, List.mem_range] at ok
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨D0, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, hT⟩, _⟩, hE⟩, _⟩, _⟩, _⟩, _⟩ := ok
  simp only [starts, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, List.all_eq_true, List.mem_range] at st
  obtain ⟨⟨lz, g1⟩, g2⟩ := st
  have D1 : (0 : ℝ) < n.D := by exact_mod_cast D0
  let s : ℕ → ℝ := fun _ => 0
  have hs : ∀ i, |s i| ≤ 1 := fun i => by simp [s]
  have ev : EncV s (AF.const n.D :: .const 0 :: z0.map .const) (fun i => n.D * vars (point n.D z0) 0 i) := by
    intro i hi
    match i with
    | 0 => simpa [at', vars] using enc_const (s := s) (n.D : ℤ)
    | 1 => simpa [at', vars] using enc_zero (s := s)
    | i + 2 =>
      have hi : i < z0.length := by simpa using hi
      have := enc_const (s := s) (z0.getD i 0)
      have e : (n.D : ℝ) * vars (point n.D z0) 0 (i + 2) = (z0.getD i 0 : ℤ) := by simp only [vars, point]; field_simp
      show Enc s _ ((n.D : ℝ) * vars (point n.D z0) 0 (i + 2))
      rw [e]
      simpa [at', List.getD, hi] using this
  have ed : EncV s ((List.range k.T.length).map fun i => (AF.const (h0.getD i 0 * (n.D : ℤ) ^ 2)).add
      ((sumA (k.E.getD i []) (AF.const n.D :: .const 0 :: z0.map .const)).scale (-1)))
      (fun i => n.D ^ 3 * (point n.D h0 - k.address n.D (point n.D z0)) i) := by
    refine encV_range fun i hi => ?_
    have t : ∀ t ∈ k.E.getD i [], t.2.1 < k.grid.length + 2 ∧ t.2.2 < k.grid.length + 2 := by
      intro t ht
      rcases lt_or_ge i k.E.length with hi | hi
      · rw [List.getD_eq_getElem _ _ hi] at ht; exact hE _ (List.getElem_mem hi) t ht
      · rw [List.getD_eq_default _ _ hi] at ht; simp at ht
    have b := (enc_const (s := s) (h0.getD i 0 * (n.D : ℤ) ^ 2)).add
      ((enc_sum hs ev (l := k.E.getD i []) (fun a ha => by simpa [lz] using t a ha)).scale (-1))
    rw [sum_smul] at b
    convert b using 1
    rw [Pi.sub_apply, Cert.address, point]; push_cast; field_simp; ring
  refine ⟨fun i hi => ?_, fun j hj => ?_⟩
  · have e : (n.D : ℝ) * point n.D z0 i = (z0.getD i 0 : ℤ) := by simp only [point]; field_simp
    rw [e]; exact_mod_cast g1 i hi
  · have c := ((enc_dot ed (w := k.T.getD j []) (by
      rw [List.length_map, List.length_range, List.getD_eq_getElem _ _ hj]; exact hT _ (List.getElem_mem _))).most hs).trans
        (Int.cast_le.2 (g2 j hj))
    rwa [dot_smul] at c

/-- Some of the pieces: the boxes from `i b` to `i b + b`. The kernel forgets what it has calculated after each theorem, so a large check
is made in parts. -/
def share (n : Net) (p : Prog) (k : Cert) (b i : ℕ) : Bool :=
  (((boxes k.grid).drop (i * b)).take b).all fun cz => (middles k.pieces k.half).all fun cx => piece n p k cz cx

theorem check_of_parts {n : Net} {p : Prog} {k : Cert} (s : shape n p k = true) (N b : ℕ) (len : (boxes k.grid).length ≤ N * b)
    (h : ∀ i < N, share n p k b i = true) : check n p k = true := by
  simp only [check, s, Bool.true_and, List.all_eq_true]
  intro cz hz cx hx
  obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.1 hz
  have b0 : 0 < b := Nat.pos_of_ne_zero fun e => by subst e; omega
  have hi : j / b < N := (Nat.div_lt_iff_lt_mul b0).2 (hj.trans_le len)
  have := h _ hi
  simp only [share, List.all_eq_true] at this
  refine this _ ?_ cx hx
  refine List.mem_iff_getElem.2 ⟨j % b, ?_, ?_⟩
  · have := Nat.mod_lt j b0; have := Nat.div_add_mod' j b
    simp only [List.length_take, List.length_drop]; omega
  · simp only [List.getElem_take, List.getElem_drop, Nat.div_add_mod']

/-- All together, for one network: the checker says yes to the piece and to the start, and then, whatever inputs of [-1, 1] and whatever
changes inside the memory are made, in any order and number, the next answer is that of the program. -/
theorem decompiled {n : Net} {p : Prog} {k : Cert} {h0 z0 : List ℤ} (ok : check n p k = true) (st : starts n k h0 z0 = true)
    (l : List (Act ℝ (ℕ → ℝ) (ℕ → ℝ))) (allowed : ∀ a ∈ l, Allowed {x : ℝ | |x| ≤ 1} (k.numbers n.D) (k.rests n.D) a)
    (x : ℝ) (hx : |x| ≤ 1) :
    let now := l.foldl (act n.step (p.step n.D) (k.address n.D)) (point n.D h0, point n.D z0)
    |n.answer (n.step now.1 x) - p.answer n.D now.2 x| ≤ k.eps / n.D :=
  (sound ok).every_intervention l (starts_true ok st).1 (starts_true ok st).2 allowed hx

end Sound

#print axioms Certificate.every_intervention
#print axioms Certificate.every_exchange
#print axioms sound
#print axioms check_of_parts
#print axioms decompiled

end Decompile

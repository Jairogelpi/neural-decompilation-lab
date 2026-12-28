import Theory.Reader
import Theory.LiveCheck

/-! The copy of `Live.lean` as a program. `livecheck file`: only whole numbers, a fraction is two. Reads `D`, `T` and `e`; `m`, the number of operations and of answers, `next`, `out`, the operations of the
network; for each operation, if its loss becomes an unknown; then the steps: the letters, and maybe how to merge the oldest unknowns. It makes the copy, reads, and writes for each step the answers of the
copy and their guarantees, in units of `1 / D`. `Live.sound` proves what they mean. Trusted here: the compiler of Lean, and the reader. -/

open Live Reader

def main (a : List String) : IO UInt32 := do
  let d := numbers (← IO.FS.readBinFile a[0]!)
  let int : Get Int := do let i ← get; set (i + 1); return d[i]!
  let ((D, T, e, N, mint, steps), _) := (do
    let D ← int; let T ← int; let e ← int
    let m ← nat d; let size ← nat d; let outs ← nat d
    let next ← many m (nat d); let out := (← many outs (nat d)).toList; let ops ← many size (op d)
    let mint ← many size (nat d); let n ← nat d
    let steps ← many n (do
      let x ← many (← nat d) (nat d)
      if (← nat d) == 0 then return ((fun t => x.getD t 0), none)
      let o ← nat d; let Z ← int; let p ← nat d
      let C ← many p (list d int); let g ← many m (list d int)
      return ((fun t => x.getD t 0), some ⟨o, Z, C.toList, g⟩))
    return (D, T, e, ⟨m, ops, next, out⟩, mint, steps.toList) : Get (ℤ × ℤ × ℤ × Any.Net × Array ℕ × List ((ℕ → ℕ) × Option Hint))).run 0
  if !(fits N && 0 < D && 0 < T) then IO.println "not a network"; return 1
  let P := copy T N fun i => mint.getD i 0 == 1
  for l in read D T e P steps (start P) do
    IO.println s!"{most (l.map (·.2))} | {" ".intercalate (l.map fun p => toString p.1)}"
  return 0

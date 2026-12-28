import Theory.Reader

/-! The check of `Any.lean` as a program. `anycheck file`: only whole numbers, a fraction is two. Reads `m`, the number of operations and of answers, `next`, `out`, the operations of the network, those of the
program, then `E`, `B` and `η` of each node, and `eps`. Says yes or no. `Any.sound` proves what a yes means. Trusted here: the compiler of Lean, and this reader. `Small.lean` needs neither. -/

open Any Reader

def main (a : List String) : IO UInt32 := do
  let d := numbers (← IO.FS.readBinFile a[0]!)
  let ((N, P, E, B, h, eps), _) := (do
    let m ← nat d; let size ← nat d; let outs ← nat d
    let next ← many m (nat d); let out := (← many outs (nat d)).toList
    let N ← many size (op d); let P ← many size (op d); let all := many (m + size) (rat d)
    return (⟨m, N, next, out⟩, ⟨m, P, next, out⟩, ← all, ← all, ← all, ← rat d) : Get (Net × Net × Array ℚ × Array ℚ × Array ℚ × ℚ)).run 0
  let yes := check (E.getD · 0) (B.getD · 0) (h.getD · 0) N P eps
  IO.println s!"memory {N.m} operations {N.ops.size} eps {(eps * 1000000).ceil} / 1000000 : {if yes then "yes" else "no"}"
  return if yes then 0 else 1

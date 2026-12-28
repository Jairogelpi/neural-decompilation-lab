"""What Lean has to see of one certificate (a pickle of readout_run.py or split.py).
python readout_lean.py eval q.pkl out jobs     files name_0.lean, ...: all the cells, by the evaluator of Lean, each file a part; and name_wrong.lean
python readout_lean.py kernel q.pkl theory/Theory/Proved parts jobs      modules Name, Name_0, ... and Name_all with the theorem of the network, by the kernel"""
import os, pickle, sys
import numpy as np
from readout import lean, exact, Q
from readout_run import wrong
how, file, out, parts = *sys.argv[1:4], int(sys.argv[4]); q = pickle.load(open(file, "rb")); name = os.path.basename(file)[:-4]; size = int(np.prod(q["num"])); D = exact(q)["D"]
text, machine = lean(q); at = f", {D // q['M']}, {Q}, "; assert text.count(at) == 1; text = text.replace(at, f", {D // q['M']}, {[int(i) for i in q.get('turns', [])]}, {Q}, ")
head = "import Theory.Axes\nimport Mathlib.Tactic.IntervalCases\nnamespace Decompile\nset_option maxRecDepth 100000\nset_option maxHeartbeats 0\n" + text
b = -(-size // parts)
if how == "kernel":
    name = "N" + name; jobs = int(sys.argv[5]); opt = "namespace Decompile\nset_option maxRecDepth 100000\nset_option maxHeartbeats 0\nopen %s\n" % name; w = lambda f, t: open(f"{out}/{f}.lean", "w").write(t)
    count = np.bincount(q["cells"] // b, minlength=parts); order = np.argsort(-count); load = [0] * jobs; mine = [[] for _ in range(jobs)]
    for j in order: i = int(np.argmin(load)); load[i] += count[j] + 1; mine[i].append(int(j))                 # the same work for each job
    w(name, head.split("set_option")[0].replace("import Mathlib.Tactic.IntervalCases\n", "").replace("namespace Decompile", f"namespace Decompile.{name}") + text + f"end Decompile.{name}\n")
    for i in range(jobs): w(f"{name}_{i}", f"import Theory.Proved.{name}\n" + opt + "".join(f"theorem {name}.part_{j} : prog.share net {b} {j} = true := by decide +kernel\n" for j in sorted(mine[i])) + "end Decompile\n")
    w(f"{name}_all", "import Mathlib.Tactic.IntervalCases\n" + "".join(f"import Theory.Proved.{name}_{i}\n" for i in range(jobs)) + opt + f"""
theorem {name}.the_same : same original net T t = true := by decide +kernel
theorem {name}.begins : prog.begins net u0 z0 first = true := by decide +kernel
theorem {name}.formed : form net prog = true := by decide +kernel

/-- The network that was trained, number by number, against the linear program: any list of inputs, and any number of changes between memories that it
can reach. `eps / D` is {q["eps"]:.4f}. -/
theorem {name}.this_network (l : List (Move ℝ (ℕ → ℝ)))
    (fair : Fair original.step (prog.step net.D) (prog.Φ net.D ∘ turn original.D T t) {{x : ℝ | |x| ≤ 1}} (turn original.D T t ⁻¹' prog.cells net.D)
      (prog.around net.D ∘ turn original.D T t) (point original.D h0, point net.D z0) l) (x : ℝ) (hx : |x| ≤ 1) :
    let now := l.foldl (move original.step (prog.step net.D) (prog.Φ net.D ∘ turn original.D T t)) (point original.D h0, point net.D z0)
    |original.answer (original.step now.1 x) - prog.answer net.D now.2 x| ≤ prog.eps / net.D := by
  have place : turn original.D T t (point original.D h0) = point net.D u0 := turn_point (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel)
  refine original_as_program the_same formed {parts} {b} (by decide +kernel) (fun i hi => ?_) (by rw [place]; exact begins_true formed (by decide +kernel) begins) l fair x hx
  interval_cases i
  exacts [{', '.join(f'part_{j}' for j in range(parts))}]
#print axioms {name}.this_network
end Decompile
""")
else:
    b = 256; blocks = np.array_split(np.unique(q["cells"] // b), parts); N = -(-size // b); empty = sorted(set(range(N)) - set((q["cells"] // b).tolist()))      # blocks without cells: all in the file of the controls
    for j, s in enumerate(blocks): open(f"{out}/{name}_{j}.lean", "w").write(head + f"#eval {[int(i) for i in s]}.all fun i => prog.share net {b} i\nend Decompile\n")
    bad = wrong(q); print(name, "blocks", N, "cells", len(q["cells"]), "eps", q["eps"])
    open(f"{out}/{name}_wrong.lean", "w").write(head + f"def wrong : List Map := [{', '.join(f'{{ prog with next := {a}, out := {c} }}' for a, c in (machine(*w) for w in bad))}]\n#eval (form net prog && prog.begins net u0 z0 first && same original net T t && decide (prog.num.prod ≤ {N} * {b}))\n"
        f"#eval (List.range {N}).all fun i => {{BLOCKS}}.contains i || prog.share net {b} i\n#eval same {{{{ original with off := original.off + 1 }}}} net T t\n#eval wrong.map fun p => {{BLOCKS}}.all fun i => p.share net {b} i\nend Decompile\n".replace("{BLOCKS}", str([int(i) for i in np.concatenate(blocks)])).replace("{{", "{").replace("}}", "}"))

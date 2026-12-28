"""python judge.py dir : the evaluation of README.md, section 3, judged as it was written."""
import json, os, sys; sys.path.insert(0, os.environ["INV03"])
import numpy as np, glass, train
D = sys.argv[1]; load = lambda f: json.load(open(f"{D}/{f}.json")); free = load("free"); G = {u: {(r["task"], r["seed"]): r for r in load(f"g{u}")} for u in (3, 6)}; C = {u: {(r["task"], r["seed"]): r for r in load(f"c{u}")} for u in (3, 6)}
def series(task, f):
    y = train.series(task); n = len(y); lo = int(.8 * n); return float(np.sqrt(((f(y) - y)[lo:] ** 2).mean()))
def line(y): n = int(.8 * len(y)); X = np.column_stack([np.ones(len(y) - 3), y[2:-1], y[1:-2], y[:-3]]); return np.r_[y[:3], X @ np.linalg.lstsq(X[: n - 3], y[3:n], rcond=None)[0]]
yes = wrong = near = small = good = 0; rows = []
for task in sorted({t for t, _ in G[3]}):
    pick = [6 if G[3][task, s]["valid"] > 1.15 * G[6][task, s]["valid"] else 3 for s in range(3)]; R = [G[u][task, s] for s, u in enumerate(pick)]; K = [C[u][task, s] for s, u in enumerate(pick)]
    e = float(np.mean([r["test"] for r in R])); base = {k: float(np.mean([r["test"] for r in free if r["task"] == task and r["kind"] == k])) for k in ("gru", "relu")}; b = min(base.values()); size = R[0]["scale"]
    yes += sum(k["ok"] for k in K); wrong += sum(w[1] for k in K for w in k.get("wrong", [])); law = task.startswith("law"); ok = e <= 1.1 * b; near += ok and not law; small += law and e <= .05 * size; good += law and ok
    P = [series(task[7:], lambda y: np.r_[y[0], glass.run(k["program"], y[None, :-1])[0]]) for k in K if not law and "program" in k]
    print(f"{task} | glass {e:.4f} ({', '.join(f'{r['test']:.4f}' for r in R)}) units {pick} | gru {base['gru']:.4f} relu {base['relu']:.4f} | size {size:.3f} | " + ("" if law else f"same {R[0]['same']:.4f} line {series(task[7:], line):.4f} program {np.round(P, 4).tolist()} | ") + f"{'as good' if ok else '-'} | Lean {[k['ok'] for k in K]} eps {[round(k.get('eps', 9), 4) for k in K]} | {R[0].get('text', '')}")
print(f"SERIES as good {near} of 6 | LAWS under 5 % {small} of 12, as good {good} of 12 | LEAN YES {yes} of 54 | wrong accepted {wrong}")

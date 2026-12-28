"""One text again, with the program of the theorem: python lean.py livecheck gru [letters]. The first place of the run. The network goes in whole, as fractions; Lean makes the copy, reads the text with whole numbers and
says the guarantee of each answer. The float version only gives hints of how to merge the oldest unknowns. Here the answers are compared with those of the network."""
import json, subprocess, sys, time
import numpy as np
from run import HERE, KEEP, LETTERS, DIGITS, load, places
import live, nets, text  # noqa: E401
D, Z = 2 ** 40, 2 ** 30
def file_of(N, x, k, keep, mint, chip=1):
    """`chip`: what the chip of the network may round in each operation, in units of 1 / D."""
    row = lambda v: f"{len(v)} " + " ".join(map(str, v)); L = live.Live(N, nets.Copy(N, k), keep, mint, chip / D); say = []
    for q in x:
        L.step(q); h = L.hint; a = row([int(i) for i in q])
        say.append(a + " 0" if h is None else f"{a} 1 {h[0].shape[1]} {Z} {len(h[0])} " + " ".join(row(np.trunc(c * Z * (1 - 1e-12)).astype(int).tolist()) for c in h[0]) + " " + " ".join(row(np.rint(g * D).astype(int).tolist()) for g in h[1]))
    flags = [int(mint and o[0] == nets.LIN and h > 0) for o, h in zip(N.ops, L.h)]
    return "\n".join([f"{D} {10 ** k} {chip}", f"{N.m} {len(N.ops)} {len(N.out)}", " ".join(map(str, N.next)), " ".join(map(str, N.out)), *map(nets.text_of, N.ops), " ".join(map(str, flags)), str(len(say)), *say]) + "\n"
def main(check, name, letters=None):
    T = int(letters or LETTERS[name]); N = load(name); i = int(places(name, test := text.data()[2])[0]); x = test[i:i + LETTERS[name]][:T]; x = x[None] if name == "transformer" else x[:, None]; f = f"/tmp/live_{name}.txt"
    open(f, "w").write(file_of(N, x, DIGITS[name], KEEP[name], name == "transformer")); t = time.time(); said = subprocess.run([check, f], capture_output=True, text=True); s = time.time() - t
    if said.returncode or not said.stdout: sys.exit(f"{name}: {said.returncode} {said.stdout[:300]} {said.stderr[:300]}")
    lines = [q.split("|") for q in said.stdout.strip().split("\n")]; g = [int(a) / D for a, _ in lines]; c = np.array([[int(q) / D for q in b.split()] for _, b in lines]); true = np.array(nets.run(N, x)).reshape(c.shape); e = abs(c - true).max(1)
    a = dict(name=name, place=i, letters=T, digits=DIGITS[name], D=D, chip=1 / D, guarantee=max(g), error=float(e.max()), inside=bool((e <= np.array(g)).all()), same_letter=int((c.argmax(1) == true.argmax(1)).sum()), answers=len(c), seconds=s, each=[float(f"{q:.3g}") for q in g])
    (HERE / "results" / f"lean_{name}.json").write_text(json.dumps(a, indent=1)); print(f"{name}: Lean, {T} letters, {DIGITS[name]} digits: largest guarantee {max(g):.4g}, largest error seen {e.max():.2g}, inside {a['inside']}, {s:.0f} s")
if __name__ == "__main__": main(*sys.argv[1:])

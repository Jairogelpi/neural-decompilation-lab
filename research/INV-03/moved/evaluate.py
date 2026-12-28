"""The evaluation of MOVED.md, section 2. python evaluate.py move|check out_folder name [cores]"""
import copy, json, os, subprocess, sys, time
import numpy as np
from cert import D, round_net
from extract import lean
from mech import feats
from polish import job as move, own
from sharpen import job as read
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(os.environ.get("INV03", os.path.join(HERE, "..")), "results")
GROUPS = dict(main=["sealed_eval", "nest_eval", "common_eval"], second=["ask_eval", "search_eval"], real=["real_eval_nets", "series_eval"], dev=["sealed_dev"])

def networks(name):
    out = []
    for f in GROUPS[name]:
        for r in json.load(open(f"{RES}/{f}.json", encoding="utf8")):
            if r["kind"] == "relu": out.append(dict(r, n=len(r["net"][4]), m=len(r["net"][2]), id=f"{f}_{r['seed'][1]}_{len(out)}"))
    return out

def streams(seed, runs, long):
    x = np.random.default_rng(seed).uniform(-1, 1, (runs, long)); x[::4] = np.sign(x[::4]); return x

def program(p, D=D):
    t = lambda l, v: sum(a / D * v[i] * v[j] for a, i, j in l) if l else 0 * v[1]
    return (lambda z, x: [t(l, [1., x] + z) for l in p["next"]]), (lambda z, x: t(p["out"], [1., x] + z))

def along(d, prog=None, runs=2000, long=200, touch=True, seed=77):
    """Largest distance between the network and a program that runs alone, with changes of the number and of the rest at random moments."""
    rng = np.random.default_rng(seed); n, k = d["net"], d["cert"]; f, g = program(prog or d["prog"]); A = lambda q: np.array(n[q]) / D
    W, X, b, V, o, c = (A(q) for q in "WXbVoc"); T, G, rho = np.array(k["T"], float), np.array(k["G"], float) / k["delta"], np.array(k["rho"], float) / float(D) ** 3
    E = lambda z: np.stack([sum((a / D * [1., 0., *z][i] * [1., 0., *z][j] for a, i, j in l), np.zeros(runs)) for l in k["E"]], 1)
    h = np.tile(np.array(d["h0"]) / D, (runs, 1)); z = [np.full(runs, v / D) for v in d["z0"]]; x = streams(seed, runs, long); far = 0.; size = [a * q / D for a, q in k["grid"]]
    for t in range(long):
        if touch:
            who = rng.random(runs) < .1; new = [np.where(who, rng.uniform(-s, s, runs), v) for s, v in zip(size, z)]; h = h - E(z) + E(new); z = new
            who = rng.random(runs) < .1; e = rng.choice([-1, 1], (runs, len(o))) * rho; h = np.where(who[:, None], E(z) + e @ G.T, h)
        h = np.maximum(h @ W.T + x[:, t, None] * X + b, 0) @ V.T + o; far = max(far, float(abs(h @ c + n["off"] / D - g(z, x[:, t])).max())); z = [np.clip(v, -4, 4) for v in f(z, x[:, t])]
    return far

def wrong(d, eps, rng, many=4):
    p = d["prog"]; v = 2 + len(p["next"]); out = []
    for _ in range(200):
        q = copy.deepcopy(p); l = (q["next"] + [q["out"]])[rng.integers(len(q["next"]) + 1)]; i = int(rng.integers(v)); j = int(rng.integers(i, v)); s = int(rng.choice([-1, 1]) * rng.uniform(1.5, 4) * eps * D); hit = [a for a in l if a[1:] == [i, j]]
        if hit: hit[0][0] += s
        else: l.append([s, i, j])
        if along(d, q, 500, 40, False) > eps * 1.001: out.append(q)
        if len(out) == many: break
    return out

def files(q, folder):
    d = q["data"]; t = lambda l: "[" + ", ".join(f"({a}, {i}, {j})" for a, i, j in l) + "]"
    head = "import Theory.Decompile\nimport Mathlib.Tactic.IntervalCases\nnamespace Decompile\nset_option maxRecDepth 100000\nset_option maxHeartbeats 0\n" + lean(d)
    size = int(np.prod([a for a, _ in d["cert"]["grid"]])); N = 64; b = -(-size // N)     # in parts: in one theorem the kernel needs up to 31 GB
    parts = "".join(f"theorem part_{i} : share net prog cert {b} {i} = true := by decide +kernel\n" for i in range(N))
    open(f"{folder}/{q['id']}.lean", "w", encoding="utf8").write(head + parts + f"""
theorem checked : check net prog cert = true := by
  refine check_of_parts (by decide +kernel) {N} {b} (by decide +kernel) fun i hi => ?_
  interval_cases i
  exacts [{', '.join(f'part_{i}' for i in range(N))}]
""" + """theorem started : starts net cert h0 z0 = true := by decide +kernel
theorem this_network (l : List (Act ℝ (ℕ → ℝ) (ℕ → ℝ))) (allowed : ∀ a ∈ l, Allowed {x : ℝ | |x| ≤ 1} (cert.numbers net.D) (cert.rests net.D) a)
    (x : ℝ) (hx : |x| ≤ 1) :
    let now := l.foldl (act net.step (prog.step net.D) (cert.address net.D)) (point net.D h0, point net.D z0)
    |net.answer (net.step now.1 x) - prog.answer net.D now.2 x| ≤ cert.eps / net.D :=
  decompiled checked started l allowed x hx
#print axioms this_network
end Decompile
""")
    w = ",\n".join(f"⟨[{', '.join(t(l) for l in p['next'])}], {t(p['out'])}⟩" for p in q["wrong"])
    open(f"{folder}/{q['id']}_wrong.lean", "w", encoding="utf8").write(head + f"def wrong : List Prog := [{w}]\n#eval (check net prog cert, wrong.map fun p => check net p cert)\nend Decompile\n")

def finish(a):
    """Both moved networks are read, one is kept, and it is attacked."""
    r, moved = a; back = read(r); out = dict(id=r["id"], text=r["text"], before=back.get("eps"), flat=back["flat"], tries=[]); best = None
    for m in moved:
        if "failed" in m: out["tries"].append(m["failed"]); continue
        e = read(m); out["tries"].append(dict(k=m["k"], moved=m["moved"], eps=e.get("eps"), error=m["error"]))
        if "eps" in e and (best is None or e["eps"] + m["moved"] < best[0]["eps"] + best[1]["moved"]): best = e, m
    if best is None: return out
    e, m = best; rng = np.random.default_rng(5); x = streams(4321, 100000, 40); first = [np.array(v, float) for v in r["net"][:8]]; second = round_net(m["net"]); far = np.concatenate([abs(own(first, q) - own(second, q)).max(1) for q in np.split(x, 20)])
    out.update(eps=e["eps"], k=e["k"], moved=m["moved"], error=[r["error"], m["error"]], program=e["program"], data=e["data"], limit=1.5 * m["moved"], over=int((far > 1.5 * m["moved"]).sum()), far=float(far.max()), along=along(e["data"]), wrong=wrong(e["data"], e["eps"], rng))
    return out

if __name__ == "__main__":
    from multiprocessing import Pool
    what, folder, name = sys.argv[1:4]; cores = int(sys.argv[4]) if len(sys.argv) > 4 else 14; os.makedirs(folder, exist_ok=True); R = networks(name)
    if what == "move":
        with Pool(cores) as p: M = p.map(move, [(r, dict(k=k, teacher="own", first=4000)) for r in R for k in (1, 2)], chunksize=1); json.dump(M, open(f"{folder}/{name}_moved.json", "w"))
        out = []
        with Pool(cores) as p:
            for q in p.imap(finish, [(r, M[2 * i:2 * i + 2]) for i, r in enumerate(R)]):
                out.append(q); json.dump(out, open(f"{folder}/{name}.json", "w"))
                print(q["id"], f"before {q['before']} | now {q.get('eps')} moved {q.get('moved')} flat {q['flat']:.2f} k {q.get('k')} along {q.get('along')} over {q.get('over')} wrong {len(q.get('wrong', []))} | {q['text']} || {q.get('program')}", flush=True)
                if "eps" in q: files(q, folder)
        print("DONE", flush=True)

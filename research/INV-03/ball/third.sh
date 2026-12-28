# The third method of BALL.md (section 6): the second with three changes more. bash third.sh out_dir
set -e; here=$(cd "$(dirname "$0")"; pwd); bash "$here/second.sh" "$1" > /dev/null; cd "$1"; python3 - <<'P'
def change(f, a, b):
    s = open(f, encoding="utf8").read(); assert s.count(a) == 1, (f, a); open(f, "w", encoding="utf8").write(s.replace(a, b))
# (1) where an arrow leaves the set of the next class, that set grows
change("ball.py", "size = lambda B, L:", '''def far(a): os.environ["OPENBLAS_NUM_THREADS"] = "1"; n, G, j, Li = a; return j, np.concatenate([reach(n, G, j[i:i + 32], Li)[0] for i in range(0, len(j), 32)])
def mend(n, G, pool, parts, rounds=60):
    """Where an arrow leaves the set of the next class, that set grows, and then its own arrows are looked at again. Growing never spoils the arrows that come in."""
    look = np.arange(len(G["C"])); grown = np.ones(len(look)); eye = np.eye(G["L"].shape[1])
    for r in range(rounds):
        L = G["L"].copy(); L[0] = eye; Li = np.linalg.inv(L); need = np.zeros(len(L))
        for j, v in pool.map(far, [(n, G, look[i::parts], Li) for i in range(min(parts, len(look)))], chunksize=1): np.maximum.at(need, G["to"][j].ravel(), v.ravel())
        look = np.flatnonzero(need > .998); print("mend", r, "sets to grow", len(look), "worst", round(float(need.max()), 3), "grown so far", round(float(grown.max()), 2), flush=True)
        if len(look) == 0: return True
        if grown.max() > 1e3: return False
        f = np.where(need > .998, need * 1.03, 1); grown *= f; G["L"] *= np.sqrt(f)[:, None, None]
    return False
size = lambda B, L:''')
change("ball.py", 'f = G["first"][0:1]\n', '''f = G["first"][0:1]
    with Pool(procs) as pool: say("mended" if mend(n, G, pool, procs * 4) else "not mended")
    L = G["L"]
''')
# (2) the first sets: the small number that is added is measured in the axes of the network, and not in those of its memory
change("ball.py", "sum(l) / len(l) + 1e-6 * np.eye(N)", "sum(l) / len(l) + 1e-6 * tiny"); change("ball.py", "* 1.05 + 1e-5 * np.eye(N)", "* 1.05 + 1e-5 * tiny"); change("ball.py", 'N = len(n[4]); f = G["first"]\n', 'N = len(n[4]); f = G["first"]; tiny = np.linalg.inv(G["T"].T @ G["T"])\n')
# (3) all the bounds are asked to Lean, and not only that of the answer
s = open("ball_lean.py", encoding="utf8").read(); a = s.index("rho = r20(b[\"rho\"]"); e = s.index("\n", a)
s = s[:a] + '''B_ = __import__("os").environ.get("BOUNDS"); B_ = [float(v) for v in B_.split()] if B_ else [*(b["rho"] * 1.02 + 2e-5), b["eps"] * 1.02 + 1e-4]; rho = r20(B_[:-1]); eps = float(r20(B_[-1]))''' + s[e:]
a = "ints = lambda v:"; assert s.count(a) == 1; s = s.replace(a, "if __import__('os').environ.get('HEAD'): sys.exit()\n" + a); open("ball_lean.py", "w", encoding="utf8").write(s)
P
cat > bounds.py <<'P'
"""The bounds that Lean needs in the worst classes, found by asking it. python bounds.py b.pkl out_prefix ballcheck : prints them, with 2 % more."""
import os, pickle, subprocess, sys
pk, out, check = sys.argv[1:4]; b = pickle.load(open(pk, "rb")); worst = open(out + ".worst").read().split(); B = [*(b["rho"] * 1.02 + 2e-5), b["eps"] * 1.02 + 1e-4]; here = os.path.dirname(os.path.abspath(__file__))
for r in range(30):
    subprocess.run([sys.executable, here + "/ball_lean.py", pk, out], env={**os.environ, "HEAD": "1", "BOUNDS": " ".join(map(str, B))}, check=True, stdout=subprocess.DEVNULL)
    need = [int(v) / 2 ** 20 for v in subprocess.run([check, out + ".head", out + ".nodes", "need", *worst], capture_output=True, text=True, check=True).stdout.split()]
    if all(n * 1.015 <= v for n, v in zip(need, B)): break
    B = [max(n * 1.02, v) for n, v in zip(need, B)]
else: sys.exit("no end")
print(" ".join(map(str, B)))
P
cat onestep3.py closing.py ball.py ball_lean.py rank.py bounds.py | sha256sum

"""python control.py gru|lstm|transformer : the control that the design should have had. A copy is wrong if on the text that is read an answer is farther than .1 from the network, and not because one number is another.
near: the 8 copies of run.py, that were not seen. far: a weight is changed by 1, 2, 4... units of 10^-3 until an answer is farther than .1. In both: does an answer go out of its guarantee, and does the look at each number (half a unit of the last digit, what `Live.sound` asks) see it?"""
import json, sys, time
from multiprocessing import Pool
import numpy as np
from run import DIGITS, HERE, KEEP, LETTERS, load, places
import live, nets  # noqa: E401
def sums(P, h): return [i for i, (o, e) in enumerate(zip(P.ops, h)) if o[0] == nets.LIN and e > 0]
def change(P, i, j, by): o = P.ops[i]; w = o[2].copy(); w[j] += by; P.ops[i] = (o[0], o[1], w, *o[3:])
def right(N, P, k): return all((abs(np.asarray(a) - np.asarray(b)) <= .5 * 10. ** -k * (1 + 1e-9)).all() for o, p in zip(N.ops, P.ops) for a, b in zip(nets.numbers(o), nets.numbers(p)))
def one(job):
    name, x, seed = job; N = load(name); k = DIGITS[name]; g = np.random.default_rng(seed); x = x[None] if name == "transformer" else x[:, None]; true = nets.run(N, x); out = {}
    def read(P, C): L = live.Live(N, C, KEEP[name], name == "transformer"); L.P = P; return [(float(abs(c - y.reshape(-1)).max()), float(b.max()), bool((abs(c - y.reshape(-1)) > b).any())) for (c, b), y in zip((L.step(q) for q in x), true)]
    error = lambda P: max(float(abs(a.reshape(-1) - b.reshape(-1)).max()) for a, b in zip(nets.run(P, x), true)); C = nets.Copy(N, k); P = C.net; h = live.Live(N, C).h; i = int(g.choice(sums(P, h))); j = int(g.integers(len(P.ops[i][2])))
    change(P, i, j, 10. ** (1 - k)); r = read(P, C); out["near"] = dict(error=max(q[0] for q in r), guarantee=max(q[1] for q in r), seen=any(q[2] for q in r), numbers=not right(N, P, k)); change(P, i, j, -10. ** (1 - k)); by = 1e-3
    while error(P) <= .1 and by < 1e3: change(P, i, j, by); by *= 2
    r = read(P, C); return out | dict(far=dict(error=max(q[0] for q in r), guarantee=max(q[1] for q in r), seen=any(q[2] for q in r), numbers=not right(N, P, k), by=by - 1e-3), copy_is_right=right(N, nets.Copy(N, k).net, k))
def main(name):
    import text
    t = time.time(); test = text.data()[2]; at = places(name, test)
    with Pool(2) as pool: r = pool.map(one, [(name, test[a:a + LETTERS[name]], 20 + i) for i, a in enumerate(at[20:])], chunksize=1)
    a = dict(name=name, copies=len(r), right_copy_passes=all(q["copy_is_right"] for q in r), **{f"{w}_{k}": sum(q[w][k] for q in r) for w in ("near", "far") for k in ("seen", "numbers")}, wrong_far=sum(q["far"]["error"] > .1 for q in r), seconds=time.time() - t); print(a); (HERE / "results" / f"control_{name}.json").write_text(json.dumps(a | dict(each=r), indent=1))
if __name__ == "__main__": main(sys.argv[1])

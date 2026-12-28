"""After the third evaluation, not part of it: the sets of the first inputs are made again with more room, all the rest is the same. python again3.py in.pkl out_prefix room procs"""
import os, pickle, sys
from multiprocessing import Pool
import numpy as np
import ball
from window import raw
if __name__ == "__main__":
    src = open(ball.__file__, encoding="utf8").read(); assert src.count("* 1.05 + 1e-5 * tiny") == 1
    i = src.index("def start_sets"); j = src.index("def far(a)"); exec(src[i:j].replace("* 1.05 + 1e-5", f"* {float(sys.argv[3])} + 1e-5"), ball.__dict__)
    b = pickle.load(open(sys.argv[1], "rb")); G = b["G"]; n = raw(b["net"]); procs = int(sys.argv[4]); f = G["first"]
    r20 = lambda v: np.round(np.asarray(v, float) * 2 ** 20) / 2 ** 20
    ball.start_sets(n, G)
    with Pool(procs) as pool: assert ball.mend(n, G, pool, procs * 4)
    G["L"] = r20(G["L"]); G["L"][0] = 0; Lx = G["L"].copy(); Lx[0] = np.eye(Lx.shape[1]); b["Li"] = np.linalg.inv(Lx)
    K = len(Lx); split = [np.arange(i, K, procs * 4) for i in range(procs * 4)]
    with Pool(procs) as pool:
        v = pool.map(ball.go, [(n, G, j, b["Li"]) for j in split], chunksize=1); top = max(x[0] for x in v)
        far = np.max([a[0] for a in pool.map(ball.program, [(n, G, j, b["q"], b["F"], b["fm"], b["mon"]) for j in split], chunksize=1)], 0)
    old = b["eps"]; b["rho"], b["eps"] = ball.carried(b["q"], far); b["far"] = far
    print("largest", top, "eps", old, "->", b["eps"], flush=True); assert top <= .999
    pickle.dump(b, open(sys.argv[2] + ".pkl", "wb"))

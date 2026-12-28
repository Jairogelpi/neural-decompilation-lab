"""The classes where the program is worst, by the search in floats. python rank.py b.pkl how_many procs"""
import os, pickle, sys
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np, ball
from multiprocessing import Pool
from window import raw
b = pickle.load(open(sys.argv[1], "rb")); G = b["G"]; n = raw(b["net"]); q = b["q"]; w = None
def f(v): return ball.program((n, G, np.array([v]), q, b["F"], b["fm"], b["mon"]))[0]
if __name__ == "__main__":
    with Pool(int(sys.argv[3])) as p: far = np.array(p.map(f, range(len(G["C"])), chunksize=64))
    k = int(sys.argv[2]); s = far / far.max(0); print(*dict.fromkeys(np.stack([np.argsort(-s[:, j])[:k] for j in range(s.shape[1])], 1).ravel()))

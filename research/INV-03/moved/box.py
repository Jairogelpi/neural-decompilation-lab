"""Sums of symbols with floats, as in Decompile.lean, and fits with the smallest largest error."""
import numpy as np
from scipy.optimize import linprog

class AF:
    def __init__(s, c, g, r): s.c, s.g, s.r = c, g, r
    def __add__(s, o): return AF(s.c + o.c, s.g + o.g, s.r + o.r)
    def k(s, a): return AF(a * s.c, a * s.g, abs(a) * s.r)
    def __mul__(s, o):
        F, H = abs(s.g).sum(-1), abs(o.g).sum(-1)
        return AF(s.c * o.c, s.c[..., None] * o.g + o.c[..., None] * s.g, F * H + s.r * (abs(o.c) + H) + o.r * (abs(s.c) + F) + s.r * o.r)
    def most(s): return abs(s.c) + abs(s.g).sum(-1) + s.r
def mat(M, f): return AF(f.c @ M.T, np.einsum("ij,pjs->pis", M, f.g), f.r @ abs(M).T)
def minimax(A, y):
    """Smallest largest error, on the hardest rows (added little by little)."""
    k = A.shape[1]; c0 = np.linalg.lstsq(A, y, rcond=None)[0]; use = np.argsort(-abs(A @ c0 - y))[:300]
    for _ in range(12):
        a, b = A[use], y[use]
        s = linprog(np.r_[np.zeros(k), 1], np.block([[a, -np.ones((len(a), 1))], [-a, -np.ones((len(a), 1))]]), np.r_[b, -b], bounds=[(None, None)] * k + [(0, None)], method="highs")
        c = s.x[:k]; e = abs(A @ c - y)
        if e.max() < s.x[k] * 1.01 + 1e-9: break
        use = np.union1d(use, np.argsort(-e)[:200])
    return c

def quad(C, ix, v):
    """C: outputs x terms, v: list of AF [P]"""
    out = None
    P = [v[i] * v[j] for i, j in ix]
    f = AF(np.stack([p.c for p in P], 1), np.stack([p.g for p in P], 1), np.stack([p.r for p in P], 1))
    return mat(C, f)

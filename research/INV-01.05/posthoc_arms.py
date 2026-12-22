"""Exploratory, written after the evaluation: size of the pairs that change between GPT-2 arms. No verdict uses it."""
import numpy as np

from analyze import HEADS, INDEX, fwht, ra

if __name__ == "__main__":
    c = {a: fwht(np.load(ra.RESULTS / "tables" / f"{a}.npz")["mean"])[INDEX] for a in ("B1", "B2", "B3", "B5")}
    for a, b in (("B1", "B5"), ("B2", "B3")):
        single = np.linalg.norm(c[b][:HEADS]) / np.linalg.norm(c[a][:HEADS])
        x, y = c[a][HEADS:], c[b][HEADS:]
        flip = np.sign(x) != np.sign(y)
        rank = np.argsort(np.argsort(-np.abs(x))) + 1
        top = len(set(np.argsort(-np.abs(x))[:10]) & set(np.argsort(-np.abs(y))[:10]))
        print(f"{a} -> {b}: norm ratio, order 1 {single:.2f}, pairs {np.linalg.norm(y) / np.linalg.norm(x):.2f}; "
              f"flipped {flip.sum()} of {len(x)}, ranks in {a} {sorted(rank[flip].tolist())}, "
              f"energy share {(x[flip] ** 2).sum() / (x ** 2).sum():.3f} ({a}) {(y[flip] ** 2).sum() / (y ** 2).sum():.3f} ({b}); "
              f"shared in the 10 largest: {top}")

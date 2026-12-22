"""Exploratory, written after the evaluation: do the exact GPT-2 coefficients depend on the prompt template? No verdict uses it."""
from itertools import combinations

import numpy as np

from analyze import HEADS, INDEX, corr, fwht, ra

T, N = 8, 64  # templates, name pairs per template


def check_blocks(texts):
    """Prompts come in 8 blocks of 64; inside a block only the three name positions change."""
    fixed = set()
    for block in np.asarray(texts).reshape(T, N):
        cols = list(zip(*(str(s).split() for s in block), strict=True))
        assert sum(len(set(c)) > 1 for c in cols) == 3
        fixed.add(tuple(c[0] for c in cols if len(set(c)) == 1))
    assert len(fixed) == T


if __name__ == "__main__":
    for arm in ("B2", "B3", "B4"):
        z = np.load(ra.RESULTS / "tables" / f"{arm}.npz")
        check_blocks(z["texts"])
        v = z["values"].astype(float)
        c = np.stack([fwht(v[:, j])[INDEX] for j in range(T * N)], 1)
        by = c.reshape(len(c), T, N)
        t = by.mean(2)
        rng = np.random.default_rng(0)
        for name, k in (("order 1", slice(0, HEADS)), ("pairs", slice(HEADS, None))):
            halves, within = [], []
            for _ in range(200):
                q = rng.permutation(T * N)
                halves.append(corr(c[k][:, q[:256]].mean(1), c[k][:, q[256:]].mean(1)))
                q = rng.permutation(N)
                within.append([corr(by[k][:, g, q[:32]].mean(1), by[k][:, g, q[32:]].mean(1)) for g in range(T)])
            within = np.median(within, 0)
            between = [corr(t[k][:, a], t[k][:, b]) for a, b in combinations(range(T), 2)]
            four = [corr(t[k][:, list(g)].mean(1), t[k][:, [i for i in range(T) if i not in g]].mean(1))
                    for g in combinations(range(T), 4) if 0 in g]
            print(f"{arm} {name}: random halves {np.median(halves):.3f}; same template, other names {np.median(within):.3f} (min {min(within):.3f}); "
                  f"two templates {np.median(between):.2f} [{min(between):.2f}, {max(between):.2f}]; 4 against 4 {np.median(four):.2f} (min {min(four):.2f})")
        p = c[HEADS:].mean(1)
        top = np.argsort(-np.abs(p))[:10]
        print(f"{arm} 10 largest pairs: templates with the same sign as the mean {[int((np.sign(t[HEADS + i]) == np.sign(p[i])).sum()) for i in top]}")

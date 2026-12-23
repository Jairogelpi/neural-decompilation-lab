"""INV-01.07: the detector HPC of arXiv:2609.39243, reimplemented from its text, on K5 and K6 (see K5_DETECTOR.md).

Usage: modal run research/INV-02/modal_exploratory.py --what k5
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata

import method as M
import nets as N
import stored as S

NATURAL, KEEP, BINS = 40000, 1500, 20
CASES = {"K5 a*b": ("K5", 1), "K6 a*b": ("K6", 1), "K5 a+b": ("K5", -1), "K6 a+b": ("K6", -1), "planted": ("K6", 1)}
COMPARISONS = {"sanity": ("planted", "K6 a*b"), "main": ("K5 a*b", "K6 a*b"), "mirror": ("K6 a+b", "K5 a+b")}
LAYER = 1                                                          # both networks are studied in their second hidden layer


def pca(A, share):
    """Mean and principal directions that keep `share` of the variance, for a stack of samples (..., n, d)."""
    mu = A.mean(-2, keepdims=True)
    _, s, Vt = np.linalg.svd(A - mu, full_matrices=False)
    e = np.cumsum(s ** 2, -1)
    keep = np.concatenate([np.zeros_like(e[..., :1]), e[..., :-1]], -1) < share * e[..., -1:]
    return mu[..., 0, :], Vt * keep[..., None]


def project(z, mu, V):
    return mu + ((z - mu)[..., None, :] @ np.swapaxes(V, -1, -2) @ V)[..., 0, :]


def local(z, nat, share=0.95, k=30):
    """Projection on the local PCA of the 30 nearest natural states."""
    return project(z, *pca(nat[cKDTree(nat).query(z, k=min(k, len(nat)))[1]], share))


def hpc(net, z, nat, variant):
    """z: states after the intervention. nat: natural activations of every hidden layer in runs of the same class. Returns the output after clamping."""
    for q in range(LAYER + 1, len(net) - 1):
        W, b = net[q]
        z, A = np.maximum(z @ W + b, 0), nat[q]
        if variant == "PCA":
            z = project(z, *pca(A, 0.99))
        if variant == "Loc":
            z = local(z, A)
        lo, hi = np.quantile(A, [0.001, 0.999], axis=0)
        c = np.clip(z, lo, hi)
        z = np.where((abs(A) > 0.05).mean(0) < 0.01, c, z) if variant == "S" else c
    W, b = net[-1]
    return (z @ W + b)[:, 0]


def run(name):
    """Scores of the successful interventions of one case."""
    (kind, sign), rng = CASES[name], np.random.default_rng([41, sum(map(ord, name))])
    net = [(W.copy(), b.copy()) for W, b in N.hand_built(kind)[0]]
    if name == "planted":                                          # unit 20 of layer 2 is always 0; unit 20 of layer 3 is silent unless something writes on it
        net[LAYER + 1][0][20, 20], net[LAYER + 1][1][20], net[-1][0][20, 0] = 1, -0.1, 1
    x, s, t = (S.side(rng, 8000, q) for q in (sign, sign, -sign))
    h, hs, ht = (N.hidden(net, q)[LAYER] for q in (x, s, t))
    want = S.content(net, "right", s, sign)
    far = abs(want - S.content(net, "right", x, sign)) > M.TOL
    if name == "planted":
        far &= want - N.output(net, x) > M.TOL                     # the planted unit can only add
        new = h.copy()
        new[:, 20] = np.maximum(want - N.output(net, x), 0) + 0.1
    else:
        R, _ = S.learn(net, LAYER, sign, "right", 4, np.random.default_rng([14, LAYER, 4]))
        U, G = R[:, :4], R[:, 4:]
        new = h + (hs - h) @ U @ U.T + (ht - h) @ G @ G.T
    out = N.tail(net, LAYER, new)
    ok = np.flatnonzero(far & (abs(out - want) <= M.TOL))[:KEEP]
    new, out = new[ok], out[ok]

    z = N.inputs(rng, NATURAL)
    acts, y = N.hidden(net, z), N.output(net, z)
    side = np.sign(z[:, 2]) == -sign
    edges = np.linspace(y.min(), y.max(), BINS + 1)[1:-1]
    yb, ob = np.digitize(y, edges), np.digitize(out, edges)
    scores = {}
    for reading in ("side", "output", "both"):
        for variant in ("S", "L", "PCA", "Loc"):
            lost = np.empty(len(ok))
            for b in ([None] if reading == "side" else np.unique(ob)):
                mine = slice(None) if b is None else ob == b
                cls = side if b is None else (yb == b) & (side | (reading == "output"))
                lost[mine] = abs(out[mine] - hpc(net, new[mine], [a[cls] for a in acts], variant)) if cls.sum() >= 30 else np.nan
            scores[f"HPC-{variant} {reading}"] = lost / np.median(abs(y))
    site = acts[LAYER][side]
    scores["layer: nearest"] = cKDTree(site).query(new)[0]
    scores["layer: local PCA"] = np.linalg.norm(new - local(new, site), axis=1)
    return dict(name=name, successes=int(len(ok)), scores={k: np.round(v, 6).tolist() for k, v in scores.items()})


def auroc(pos, neg):
    pos, neg = (np.array([v for v in q if np.isfinite(v)]) for q in (np.asarray(pos, float), np.asarray(neg, float)))
    if not len(pos) or not len(neg):
        return None
    r = rankdata(np.round(np.concatenate([pos, neg]), 5))          # equal up to rounding: a tie
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def summary(rows):
    by = {r["name"]: r for r in rows}
    table = {d: {c: auroc(by[p]["scores"][d], by[g]["scores"][d]) for c, (p, g) in COMPARISONS.items()} for d in rows[0]["scores"]}
    ours = {d: t for d, t in table.items() if d.startswith("HPC")}
    worst = [min(t["main"] or 0, t["mirror"] or 0) for t in ours.values()]
    sane = max(t["sanity"] or 0 for d, t in ours.items() if d.startswith("HPC-L ")) >= 0.95
    verdict = "implementation fails the sanity check" if not sane else "separates" if max(worst) >= 0.80 else "does not separate" if max(worst) < 0.70 else "undetermined"
    med = {r["name"]: {d: float(np.nanmedian(v)) for d, v in r["scores"].items()} for r in rows}
    return dict(verdict=verdict, successes={r["name"]: r["successes"] for r in rows}, auroc=table, median_score=med)

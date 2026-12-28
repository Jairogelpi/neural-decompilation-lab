"""python words.py : exploratory, on the text to validate. Are there few words, directions of the memory and not units, from which each sum of layer 2 and each logit is a constant and 3 terms?
The words are looked for with the weights and with how the units move together: W C^(1/2) = A D, 3 numbers in each row of A (OMP and least squares, in turns). all: each row may use every word (the best subspace, by SVD).
chance: the words are drawn by chance, with the same 3 terms chosen in the best way. A word is a direction of 512 units, so that there are few does not say yet that a person can read one."""
import json
import numpy as np, torch, torch.nn.functional as F
from short import HERE, TEACHER, go, put, take, text
def omp(M, D, s):
    """The best s words for each row of M, one after another."""
    D = D / (np.linalg.norm(D, axis=1, keepdims=True) + 1e-12); A = np.zeros((len(M), len(D)))
    for i, y in enumerate(M):
        S, r = [], y
        for _ in range(s): c = np.abs(D @ r); c[S] = -1; S.append(int(c.argmax())); w = np.linalg.lstsq(D[S].T, y, rcond=None)[0]; r = y - w @ D[S]
        A[i, S] = w
    return A, D
def words(M, r, s, g, turns=12, fixed=False):
    D = g.normal(size=(r, len(M))) @ M if fixed else M[g.choice(len(M), r, replace=False)] + 1e-6 * g.normal(size=(r, M.shape[1]))
    A, D = omp(M, D, s)
    for _ in range(0 if fixed else turns):
        D = np.linalg.lstsq(A, M, rcond=None)[0]; dead = np.linalg.norm(D, axis=1) < 1e-9; D[dead] = (M - A @ D)[g.choice(len(M), int(dead.sum()))]; A, D = omp(M, D, s)
    return A @ D
def main():
    torch.set_num_threads(4); torch.set_grad_enabled(False); T = torch.load(TEACHER); N = [(W.double().numpy(), b.double().numpy()) for W, b in T]; net = put(N); va = text.data()[1]; r = np.random.default_rng(31); at = lambda n, L: torch.tensor(va[r.integers(0, len(va) - L - 1, n)[:, None] + np.arange(L + 1)])
    h1, h2 = go(net, at(400, 128)[:, :-1])[1]; h2in = torch.cat([h1, F.pad(h1[:, :-1], (0, 0, 1, 0))], -1).reshape(-1, 512).double().numpy(); out = torch.cat([h1, h2], -1).reshape(-1, 512).double().numpy(); x = at(60, 256)
    loss = lambda n: float(F.cross_entropy(go(n, x[:, :-1])[0][:, 32:].reshape(-1, n.o.weight.shape[0]), x[:, 33:].reshape(-1).long())); a = dict(network=loss(net)); print(a, flush=True); g = np.random.default_rng(3); parts = []
    for (W, b), H in zip(N[1:], (h2in, out)):
        C = np.cov(H.T) + 1e-9 * np.eye(512); e, V = np.linalg.eigh(C); R = V * np.sqrt(e.clip(1e-12)) @ V.T; parts.append((W, b, H.mean(0), R, np.linalg.inv(R), W @ R))
    def net_with(j, f): Q = list(N); W, b, mean, R, I, M = parts[j]; W2 = f(M) @ I; Q[j + 1] = (W2, b + (W - W2) @ mean); return put(Q)
    def svd(M, k): U, S, V = np.linalg.svd(M, full_matrices=False); return U[:, :k] * S[:k] @ V[:k]
    for j, name in ((0, "layer 2"), (1, "logits")):
        for k in ((8, 32, 64, 128) if j == 0 else (8, 16, 32, 64)):
            q = dict(all=loss(net_with(j, lambda M: svd(M, k))), three=loss(net_with(j, lambda M: words(M, k, 3, g))), chance=loss(net_with(j, lambda M: words(M, k, 3, g, fixed=True)))); a[f"{name} {k}"] = q; print(name, k, "words:", *(f"{n} {v:.2f}" for n, v in q.items()), flush=True)
    (HERE / "results/words.json").write_text(json.dumps(a, indent=1))
if __name__ == "__main__": main()

"""python control.py qrnncheck near : the control that the design should have had. A copy is WRONG if on real text an answer goes farther from the program than what Lean is asked to say, and not only if a number is changed.
A weight is changed by 1, by chance, until eight copies are wrong in that sense. Lean has to say no to all, with the bound of the right copy and with the limit of .1. And the rival of the design, seen from the network."""
import json, sys
from fractions import Fraction as F
import numpy as np, torch
from judge import load, old, qcert  # first: INV-04 has a judge.py too
from short import HERE, K, TEACHER, go, put, text
from table import MOST, Table
def main(check, name, wrong=8):
    torch.set_grad_enabled(False); N = load(name); m = 256; d = json.loads((HERE / "results" / f"judge_{name}.json").read_text())["proof"]["digits"]; P = [(W.round(d), b.round(d)) for W, b in N]; q = old.bounds(N, P, m, K); g = np.random.default_rng(9); te = text.data()[2]
    x = torch.tensor(te[g.integers(0, len(te) - 128, 40)[:, None] + np.arange(128)]); true = go(put(N, torch.float64), x)[0]; far = lambda Q: float((go(put(Q, torch.float64), x)[0] - true).abs().max()); right = far(P); rows = []; tried = 0
    while len(rows) < wrong:
        tried += 1; Q = [(W.copy(), b.copy()) for W, b in P]; l = int(g.integers(3)); at = np.argwhere(Q[l][0]); i, j = at[g.integers(len(at))]; Q[l][0][i, j] = round(Q[l][0][i, j] + 1, d); e = far(Q)
        if e > .1: rows.append(dict(layer=l, row=int(i), column=int(j), seen=e, yes=qcert.ask(check, N, Q, m, K, *q)[0], yes_limit=qcert.ask(check, N, Q, m, K, q[0], F(1, 10))[0])); print(rows[-1], flush=True)
    r = dict(name=name, digits=d, bound=float(q[1]), right_seen=right, right_yes=qcert.ask(check, N, P, m, K, *q)[0], tried=tried, wrong_accepted=sum(a["yes"] or a["yes_limit"] for a in rows), wrong=rows); (HERE / "results" / f"control_{name}.json").write_text(json.dumps(r, indent=1)); print({k: v for k, v in r.items() if k != "wrong"}, flush=True)
def rival():
    """How near the table is to the network, on the places of `follows`."""
    torch.set_grad_enabled(False); tr, _, te = text.data(); T = Table(tr); teacher = put([(W.numpy(), b.numpy()) for W, b in torch.load(TEACHER)], torch.float64); n, L = 60, 512; x = te[np.arange(n)[:, None] * L + np.arange(L)]; ly = go(teacher, torch.tensor(x))[0].log_softmax(-1).numpy(); out = []
    for size in (6496, 15456, 60000):
        T.cut(size); kl = same = 0
        for a, y in zip(x.astype(int).tolist(), ly):
            for t in range(L):
                k = min(t + 1, MOST); c = 0
                for b in a[t + 1 - k:t + 1]: c = c * K + b
                p = T.kept.get(T.near(k, c), T.first); kl += float((np.exp(y[t]) * (y[t] - np.log(p))).sum()); same += int(p.argmax() == y[t].argmax())
        out.append(dict(numbers=T.numbers, contexts=len(T.kept), test=T.loss(te), kl=kl / (n * L), same_letter=same / (n * L))); print(out[-1], flush=True)
    (HERE / "results/rival.json").write_text(json.dumps(out, indent=1))
if __name__ == "__main__": rival() if sys.argv[1] == "rival" else main(*sys.argv[1:])

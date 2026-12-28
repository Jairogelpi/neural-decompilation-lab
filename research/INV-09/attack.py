"""Looks for a text that has the letters of a rule and another next letter: that text shows that the rule is wrong. Finding none does not show that it is right.
Real text and letters by chance, and then the letters that are free are changed step by step where the slope says that the answer moves most."""
import sys
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent / d) for d in ("INV-04", "INV-05", "INV-08")]
from short import K, TEACHER, put, text  # noqa: E402
torch.set_num_threads(1)
class Reader:
    def __init__(s, N, kind=torch.float32): s.l = [(torch.tensor(W, dtype=kind), torch.tensor(b, dtype=kind)) for W, b in N]; s.m = len(N[0][1]) // 2; s.kind = kind; s.K = N[2][0].shape[0]
    def hot(s, x): return torch.nn.functional.one_hot(torch.as_tensor(np.asarray(x)).long(), s.K).to(s.kind)
    def run(s, y, h=None, last=None):
        """The logits after the last letter. y: (texts, letters, 96). h: the two memories before them, zeros if none; last: the letter before."""
        (W1, b1), (W2, b2), (W, b) = s.l; m = s.m; old = torch.zeros(len(y), m, dtype=s.kind) if h is None else h[0]; two = torch.zeros_like(old) if h is None else h[1]; before = torch.zeros(len(y), 1, y.shape[2], dtype=s.kind) if last is None else last[:, None]
        q = torch.cat([y, torch.cat([before, y[:, :-1]], 1)], -1) @ W1.T + b1; z, f = torch.tanh(q[..., :m]).unbind(1), torch.sigmoid(q[..., m:]).unbind(1); all_, u = [old], old
        for a, c in zip(f, z): u = torch.lerp(c, u, a); all_.append(u)
        g = torch.stack(all_, 1); q = torch.cat([g[:, 1:], g[:, :-1]], -1) @ W2.T + b2
        for a, c in zip(torch.sigmoid(q[..., m:]).unbind(1), torch.tanh(q[..., :m]).unbind(1)): two = torch.lerp(c, two, a)
        return torch.cat([u, two], -1) @ W.T + b
def room(y, top): o = y.clone(); o[:, top] = -torch.inf; return y[:, top] - o.max(1).values
def fill(rule, real, g, many, past):
    """Texts with the rule at the end: half are pieces of real text, half are letters by chance."""
    n = past + len(rule); x = real[g.integers(0, len(real) - n, many)[:, None] + np.arange(n)].astype(np.int64); x[::2] = g.integers(0, 96, x[::2].shape); k = np.flatnonzero(np.asarray(rule) >= 0); x[:, past + k] = np.asarray(rule)[k]; return x
def letters(R, exact, rule, top, real, g, past=24, starts=24, turns=10):
    """A text of letters that the rule should cover and with another answer, or None. `exact`: the same network in 64 bits, that has to agree."""
    x = fill(rule, real, g, 8 * starts, past); free = np.ones(x.shape[1], bool); free[past + np.flatnonzero(np.asarray(rule) >= 0)] = False
    def wrong(x, r):
        for i in np.argsort(r)[:3]:
            if r[i] < 0 and float(room(exact.run(exact.hot(x[i:i + 1])), top)[0]) < 0: return x[i]
    with torch.no_grad(): r = room(R.run(R.hot(x)), top).numpy()
    if (t := wrong(x, r)) is not None: return t
    x = x[np.argsort(r)[:starts]]
    for _ in range(turns):
        y = R.hot(x).requires_grad_(); room(R.run(y), top).sum().backward(); d = y.grad.numpy(); d = d - np.take_along_axis(d, x[..., None], 2); d[:, ~free] = np.inf; to = d.argmin(2); gain = d.min(2); order = np.argsort(gain, 1); tries = [x]
        for j in (1, 2, 4, 8):
            q = x.copy(); at = order[:, :j] if j > 1 else order[np.arange(len(x)), g.integers(0, 6, len(x))][:, None]; at = np.where(np.take_along_axis(gain, at, 1) < 0, at, order[:, :1]); np.put_along_axis(q, at, np.take_along_axis(to, at, 1), 1); tries.append(q)
        q = np.stack(tries, 1).reshape(-1, x.shape[1])
        with torch.no_grad(): r = room(R.run(R.hot(q)), top).numpy()
        if (t := wrong(q, r)) is not None: return t
        r = r.reshape(len(x), -1); x = q.reshape(len(x), -1, x.shape[1])[np.arange(len(x)), r.argmin(1)]
    return None
def memory(R, exact, rule, top, one, two, g, starts=24, turns=30):
    """The same with any memory of the box before the rule. Only for a rule with all its letters. True if one changes the answer."""
    y = R.hot(np.tile(rule, (starts, 1))); lo, hi = (torch.tensor(np.stack([a, b]), dtype=R.kind) for a, b in ((one[0], two[0]), (one[1], two[1]))); h = lo + (hi - lo) * torch.tensor(g.random((starts, 2, R.m)), dtype=R.kind); h[::2] = torch.where(h[::2] > (lo + hi) / 2, hi, lo); last = R.hot(g.integers(0, 96, starts))
    for i in range(turns + 1):
        h.requires_grad_(); r = room(R.run(y, (h[:, 0], h[:, 1]), last), top); k = int(r.argmin())
        if r[k] < 0:
            t = [q[k:k + 1].detach().double() for q in (y, h, last)]
            if float(room(exact.run(t[0], (t[1][:, 0], t[1][:, 1]), t[2]), top)[0]) < 0: return True
        d, = torch.autograd.grad(r.sum(), h); h = h.detach(); h = torch.maximum(torch.minimum(h - .3 * (1 - i / turns + .1) * (hi - lo) * d.sign(), hi), lo)
    return False

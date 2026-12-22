"""INV-01.07 revision 4, exploratory: how much of a*b can be guessed from what K5 keeps in layer 2 while c > 0 (the sum and the condition, not the product)."""
import numpy as np

import nets as N
import stored as S

net, rng, n = N.hand_built("K5")[0], np.random.default_rng(16), 40000
x, s = S.side(rng, n, 1), S.side(rng, n, 1)
f = lambda z: z[:, 0] * z[:, 1]
far = np.abs(f(s) - f(x)) > 0.15
A = lambda z: np.c_[N.hidden(net, z)[1], np.ones(n)]
C = np.linalg.lstsq(A(x), f(x), rcond=1e-8)[0]
print("product units while c > 0, largest activation:", N.hidden(net, x)[1][:, 2:4].max())
print("linear guess from the layer: correlation %.2f, within 0.15 in %.2f of the cases" % (np.corrcoef(A(s) @ C, f(s))[0, 1], np.mean(np.abs(A(s) @ C - f(s))[far] <= 0.15)))
grid = np.linspace(0, 2, 41)
u, v = np.digitize(np.abs(x[:, 0] + x[:, 1]), grid), np.digitize(np.abs(s[:, 0] + s[:, 1]), grid)
best = np.array([f(x)[u == b].mean() if (u == b).any() else 0 for b in range(43)])
print("average product for each |a+b|: within 0.15 in %.2f" % np.mean(np.abs(best[v] - f(s))[far] <= 0.15))
R, _ = S.learn(net, 1, 1, "right", 4, np.random.default_rng([14, 1, 4]))
P = R[:, :4] @ R[:, :4].T
print("share of the inserted change that lands on the switched-off product units: %.2f" % np.mean(((N.hidden(net, s)[1] - N.hidden(net, x)[1]) @ P)[:, 2:4].__abs__().sum(1) > 1e-3))

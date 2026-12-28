"""python tie.py c.json limit glasscheck out.json : after the evaluation. In each accepted program, a unit with the same wires as an earlier one is made its copy (the same gate
a, and b or -b), if the bound still allows it. A copy keeps the same number, or minus it, for every stream from the start, so the program is printed with each unit once.
The program with copies is checked again by `glasscheck`, with 8 wrong ones."""
import copy, json, sys
import numpy as np, glass, cert
def tie(N, P, limit):
    P = copy.deepcopy(P); same = {}                                        # unit -> (earlier unit, sign)
    for j in sorted(glass.used(P)):
        v = P["units"][j - 1]
        for i in sorted(glass.used(P)):
            u = P["units"][i - 1]
            if i >= j or i in same or (u["p"], u["q"], u["wp"], u["wq"]) != (v["p"], v["q"], v["wp"], v["wq"]): continue
            best = None
            for s in (1, -1):
                Q = copy.deepcopy(P); Q["units"][j - 1].update(a=list(u["a"]), b=[s * w for w in u["b"]]); e = glass.bounds(N, Q)[1]
                if e <= limit and (best is None or e < best[0]): best = (e, s, Q)
            if best: P = best[2]; same[j] = (i, best[1]); break
    return P, same
def text(P, same):
    """Each unit once. `u3 = -u1` is not printed: its place in the answer goes to u1."""
    c = list(P["c"])
    for j, (i, s) in sorted(same.items(), reverse=True): c[i - 1] += s * c[j - 1]; c[j - 1] = 0
    name = lambda w: "x" if w == 0 else (lambda k, new: (f"{'-' if same.get(k, (0, 1))[1] < 0 else ''}u{same.get(k, (k,))[0]}") + ("" if new else "°"))((w + 1) // 2, w % 2)
    out = []
    for k in sorted(glass.used(P) - set(same)):
        u = P["units"][k - 1]; p, q, wp, wq = name(u["p"]), name(u["q"]), u["wp"], u["wq"]
        def f(K):                                                          # the weights of the wires go into the numbers; the same wire twice is one
            d = {}
            for v, t in zip([K[0], K[1] * wp, K[2] * wq, K[3] * wp * wq, K[4] * wp * wp, K[5] * wq * wq], ("", p, q, "*".join(sorted((p, q))) if p != q else p + "²", p + "²", q + "²")): d[t] = d.get(t, 0) + v
            return " ".join(f"{v:+.3g}{'·' if t else ''}{t}" for t, v in d.items() if abs(v) > 5e-4) or "0"
        out.append(f"{name(2 * k - 1)} = a·{name(2 * k)} + (1 - |a|)·b, a = {P['rho']:g}·clip({f(u['a'])}), b = clip({f(u['b'])})")
    return "; ".join(out) + " | answer " + " ".join(f"{v:+.3g}·u{k}" for k, v in enumerate(c, 1) if v) + f" {P['d']:+.3g}"
if __name__ == "__main__":
    rows = []; limit = float(sys.argv[2])
    for r in json.load(open(sys.argv[1])):
        if not r["ok"]: continue
        N = r["net"]; P, same = tie(N, r["program"], limit * r["scale"]); P = cert.saved(P); E, eps = cert.loose(N, P); ok = cert.ask(sys.argv[3], N, P, E, eps)[0]; g = np.random.default_rng(5); wrong = []
        while len(wrong) < 8:
            W = copy.deepcopy(P); i = g.choice(sorted(glass.used(P))); k = g.choice(["a", "b"]); W["units"][i - 1][k][g.integers(6)] += float(g.choice([-1, 1]) * g.uniform(.05, 1)); W = cert.saved(W)
            if cert.far(N, W, 2, 500) > eps: wrong.append(cert.ask(sys.argv[3], N, W, E, eps)[0])
        units = len(glass.used(P) - set(same)); rows.append(dict(task=r["task"], seed=r["seed"], ok=ok, eps=eps, wrong=sum(wrong), units=[r["units"][1], units], text=text(P, same), law=r.get("text", "")))
        print(r["task"], r["seed"], "LEAN YES" if ok else "no", f"eps {eps:.4f} wrong accepted {sum(wrong)} of 8 | units {r['units'][1]} -> {units} | {rows[-1]['text']} | LAW {rows[-1]['law']}", flush=True)
    json.dump(rows, open(sys.argv[4], "w"), indent=0)

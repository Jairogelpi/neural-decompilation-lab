"""python write.py near 3 : the short program, with the digits that Lean accepted, as a file of Python that needs nothing. Each unit is a register: it keeps a part of what it had and takes the rest from something new."""
import sys
import numpy as np
from judge import load
from short import HERE, K
HEAD = '''"""A program taken out of a letter model of {numbers} numbers. It reads a text of Python letter by letter and says what comes next. It needs no network and no library.
Every line is a register: name = keep(...) * before + (1 - keep) * new(...), with 3 things at most in each bracket. now(x): this letter is x, 1 or 0. last(x): the letter before was x. old_a7: a7 one letter before.
Written by research/INV-08/write.py. For every text, its logits are within {eps} of those of the same program with all its digits (Lean, `Qrnn.sound_open`). To the network it is only near: README.md says how much."""
from math import exp, tanh
LETTERS = [chr(i + 32) for i in range(95)] + ["\\n"]
keep = lambda x: 1 / (1 + exp(-x))
'''
def num(x, d): return f"{float(x):.{d}f}".rstrip("0").rstrip(".") or "0"
def row(w, names, b, d):
    s = [num(b, d)] + [f"{'+' if w[j] > 0 else '-'} {num(abs(w[j]), d)} * {names[j]}" for j in np.argsort(-abs(w)) if w[j]]; return " ".join(s)
def write(N, d, eps, numbers=410720):
    (W1, b1), (W2, b2), (WO, bO) = [(W.round(d), b.round(d)) for W, b in N]; m = len(W2) // 2; name = lambda i: repr(chr(i + 32)) if i < 95 else repr("\n"); first = [f"now({name(i)})" for i in range(K)] + [f"last({name(i)})" for i in range(K)]
    a, b = [f"a{i}" for i in range(m)], [f"b{i}" for i in range(m)]; second = a + [f"old_a{i}" for i in range(m)]; used_b = np.abs(WO[:, m:]).sum(0) > 0; used_a = (np.abs(WO[:, :m]).sum(0) > 0) | (sum(np.abs(W2[np.r_[used_b, used_b]][:, k:k + m]).sum(0) for k in (0, m)) > 0)
    reg = lambda n, W, c, i, names: f"        k = keep({row(W[m + i], names, c[m + i], d)}); {n} = k * {n} + (1 - k) * tanh({row(W[i], names, c[i], d)})"
    ra, rb = np.flatnonzero(used_a), np.flatnonzero(used_b); olds = sorted({j - m for r in np.r_[rb, rb + m] for j in np.flatnonzero(W2[r]) if j >= m}); L = [HEAD.format(eps=eps, numbers=f"{numbers:,}"), "def read(text):", '    """For each letter, the logits of the next one."""', "    " + " = ".join(a[i] for i in ra) + " = 0.", "    " + " = ".join(b[i] for i in rb) + " = 0.", "    before = None", "    for letter in text:", "        now = lambda x: letter == x", "        last = lambda x: before == x"]
    if olds: L.append("        " + ", ".join(f"old_a{i}" for i in olds) + " = " + ", ".join(a[i] for i in olds))
    L += [reg(a[i], W1, b1, i, first) for i in ra] + [reg(b[i], W2, b2, i, second) for i in rb]
    L += ["        yield {"] + [f"            {name(i)}: {row(WO[i], a + b, bO[i], d)}," for i in range(K)] + ["        }", "        before = letter", ""]
    L += ['if __name__ == "__main__":', "    import sys", "    text = sys.argv[1]", "    *_, say = read(text)", "    total = sum(map(exp, say.values()))", "    for letter, x in sorted(say.items(), key=lambda q: -q[1])[:5]:", "        print(repr(letter), f\"{exp(x) / total:.0%}\")", ""]
    return "\n".join(L), dict(registers=len(ra) + len(rb), left_out=2 * m - len(ra) - len(rb))
if __name__ == "__main__":
    import json
    n = sys.argv[1]; q = json.loads((HERE / "results" / f"judge_{n}.json").read_text())["proof"]; s, r = write(load(n), q["digits"], f"{q['eps']:.2g}"); (HERE / f"program_{n}.py").write_text(s, encoding="utf8", newline="\n"); print(r, len(s), "letters")

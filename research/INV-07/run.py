"""The run of the design in README.md: python run.py gru|lstm|transformer. Digits, texts and criterion were fixed before."""
import json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parent / "INV-06"), str(HERE.parent / "INV-04")]
import live, nets  # noqa: E402
DIGITS = {"gru": 5, "lstm": 5, "transformer": 6}; LETTERS = {"gru": 100, "lstm": 100, "transformer": 16}; KEEP = {"gru": 32, "lstm": 48, "transformer": 0}; LIMIT = .1
def load(name):
    import torch
    torch.set_num_threads(1); f = HERE.parent / "INV-06/results" / f"{name}.json"; a = json.loads(f.read_text()); net = nets.torch_net(a["kind"], a["n"]).double(); net.load_state_dict(torch.load(f"{f}.pt"))
    return nets.write_as_net(a["kind"], net, LETTERS[name] if name == "transformer" else None)
def places(name, text, many=28): return np.random.default_rng(20261228).integers(0, len(text) - LETTERS[name], many)
def one(job):
    """One text: the largest guarantee, and the largest error that is seen. wrong: a weight of the copy changed by 10 units of its last digit."""
    name, x, wrong = job; N = load(name); C = nets.Copy(N, DIGITS[name]); P = C.net; L = live.Live(N, C, KEEP[name], name == "transformer"); said = None
    if wrong is not None:
        g = np.random.default_rng(wrong); sums = [i for i, (o, h) in enumerate(zip(P.ops, L.h)) if o[0] == nets.LIN and h > 0]; i = int(g.choice(sums)); o = P.ops[i]; w = o[2].copy(); j = int(g.integers(len(w))); w[j] += 10. ** (1 - DIGITS[name]); P.ops[i] = (o[0], o[1], w, *o[3:]); said = [i, j]
    t = time.time(); x = x[None] if name == "transformer" else x[:, None]; true = nets.run(N, x); g, e = [], []
    out = False
    for q, y in zip(x, true): c, b = L.step(q); d = abs(c - y.reshape(-1)); g.append(float(b.max())); e.append(float(d.max())); out |= bool((d > b).any())
    return dict(guarantee=max(g), error=max(e), out=out, each=[float(f"{q:.3g}") for q in g], wrong=said, seconds=time.time() - t)
def main(name):
    import text
    test = text.data()[2]; at = places(name, test); x = [test[i:i + LETTERS[name]] for i in at]
    with Pool(2) as pool: r = pool.map(one, [(name, q, None if i < 20 else i) for i, q in enumerate(x)], chunksize=1)
    right, wrong = r[:20], r[20:]; good = sum(q["guarantee"] <= LIMIT for q in right)
    a = dict(name=name, digits=DIGITS[name], letters=LETTERS[name], places=[int(i) for i in at], within=good, out=sum(q["out"] for q in right), wrong_seen=sum(q["out"] for q in wrong), passes=bool(good >= 18 and not any(q["out"] for q in right)), right=right, wrong=wrong)
    (HERE / "results" / f"{name}.json").write_text(json.dumps(a, indent=1)); g = np.array([q["guarantee"] for q in right]); e = np.array([q["error"] for q in right])
    print(f"{name}: {DIGITS[name]} digits, {LETTERS[name]} letters: {good} of 20 within {LIMIT}; guarantee median {np.median(g):.3g} largest {g.max():.3g}; error seen median {np.median(e):.2g} largest {e.max():.2g}; ratio median {np.median(g / e):.0f}; "
          f"answers out of the guarantee {a['out']}; wrong copies seen {a['wrong_seen']} of {len(wrong)}; passes {a['passes']}")
if __name__ == "__main__": main(sys.argv[1])

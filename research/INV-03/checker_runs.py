"""INV-03 (CHECKER.md, section 4): what is given to checker.py. This file prepares certificates and is not trusted: a mistake here can only make the checker say no, or make it check another thing, that is printed.
Usage: modal run research/INV-02/modal_exploratory.py --what checker_bars, then checker_run"""
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

import checker as C
import hidden as H
import sharp as S
import whole as U

RESULTS, ETA, CORES = Path(__file__).parent / "results", 1e-12, 4
BROKEN = ("a cell less", "smaller box", "a weight", "a coefficient", "the anchor")
LADDER = (1e-10, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4)


def read(name):
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf8"))


def certificate(net, proof):
    """None of the saved proofs changed the coordinates. If one did, its matrix would have to be saved: sharp.py does not do it."""
    if not proof.get("wrong") and proof.get("reading", proof["law"]) != proof["law"]:
        raise ValueError("a proof in other coordinates, without its matrix")
    law = np.array(proof["law"])
    low, high = S.region(law)
    nodes = [np.unique(np.concatenate([a, b])) for a, b in zip(low.T, high.T)]
    on = np.zeros([len(a) - 1 for a in nodes], bool)
    on[tuple(np.searchsorted(a, v) for a, v in zip(nodes, low.T))] = True
    if len(low) != proof["cells"]:
        raise ValueError("this is not the region of the proof")
    return dict(W=net["W"], b=net["b"], V=net["V"], c=net["c"], r=net["r"], o=net["d"][0], u=net["u"], terms=H.powers(len(nodes)), law=law.tolist(),
                Q=None, nodes=[a.tolist() for a in nodes], on=on.tolist(), E_terms=U.monomials(len(nodes), proof["degree"]), E=proof["E"],
                M=proof["M"], size=proof["box"], k=proof["k"], eps=.15, eta=ETA)


def spoiled(given, kind):
    out = json.loads(json.dumps(given))
    if kind == "a cell less":
        on = np.array(out["on"])
        cells = np.argwhere(on)
        on[tuple(cells[len(cells) // 2])] = False
        out["on"] = on.tolist()
    elif kind == "smaller box":
        out["size"] = [v * .3 for v in out["size"]]
    else:
        a = np.array(out[dict(zip(BROKEN[2:], ("V", "law", "E")))[kind]])
        i = np.unravel_index(abs(a).argmax(), a.shape)
        a[i] += .3 * np.sign(a[i])
        out[dict(zip(BROKEN[2:], ("V", "law", "E")))[kind]] = a.tolist()
    return out


def jobs():
    out = []
    for proofs, nets in (("whole_eval_proofs", "whole_eval_train"), ("sharp_pilot", "extremes_train")):
        of = {(r["task"], r["seed"]): r["net"] for r in read(nets)}
        out += [("finished " + proofs, of[r["task"], r["seed"]], r) for r in read(proofs) if r["proved"]]
        if proofs == "sharp_pilot":
            out += [(kind, of[r["task"], r["seed"]], r) for r in read(proofs) if r["proved"] for kind in BROKEN]
    for name in ("whole_eval", "extremes"):
        of = {(r["task"], r["seed"]): r["net"] for r in read(name + "_train")}
        out += [("wrong " + name, of[r["task"], r["seed"]], r) for r in read(name)["wrong"] if r["wrong"] and "M" in r]
    return out


def run(job):
    kind, net, proof = job
    given = certificate(net, proof)
    if kind in BROKEN:
        given = spoiled(given, kind)
    out = dict(kind=kind, task=proof["task"], seed=proof["seed"], k=proof["k"], law=given["law"]) | C.check(given, 1800., CORES)
    if kind == "finished sharp_pilot" and out["answer"] == "accepted":
        out["largest_eta"] = ETA
        for eta in LADDER:
            if C.check(given | dict(eta=eta), 250., CORES)["answer"] != "accepted":
                break
            out["largest_eta"] = eta
    print(f"{kind:26s} {out['task']:15s} {out['seed']} k {out['k']} {out['answer']:10s} | {out.get('why', '')} {out.get('where', '')} | regions {out.get('regions', 0)} | error of a run {out.get('run_error', 9):.1e} | largest eta {out.get('largest_eta')}", flush=True)
    return out


def bars(job):
    """Points in fractions against what the checker says of their region. Half of the regions are a single point: there the bar has only rounding."""
    seed, net, proof = job
    rng = np.random.default_rng([seed, 996])
    cert = C.Certificate(certificate(net, proof) | dict(eta=0.))
    outside, tried, least = 0, 0, 1.
    for i in range(100):
        cell = rng.integers(0, len(cert.low))
        low, high = np.concatenate([cert.low[cell], -np.ones(cert.k + cert.n)]), np.concatenate([cert.high[cell], np.ones(cert.k + cert.n)])
        a = low + (high - low) * rng.random(len(low))
        b = a if i % 2 else np.minimum(high, a + (high - low) * rng.random(len(low)) * 10. ** -rng.integers(0, 6))
        f, _ = cert.conditions(a[None], b[None], cert.k, False)
        bar = f.reach()[0][0] + f.s[0]
        for _ in range(1 if i % 2 else 20):
            point = np.clip(a + (b - a) * rng.random(len(a)), a, b)
            for value, c, r in zip(cert.exact(point, cert.k, False), f.c[0], bar):
                gap = abs(value - Fraction(float(c))) / Fraction(float(r))
                outside += gap > 1
                least = min(least, float(1 - gap))
                tried += 1
    print(f"bars {seed} {proof['task']} {proof['seed']}: {tried} values, {outside} outside, nearest to the edge {least:.3f}", flush=True)
    return dict(seed=seed, tried=tried, outside=int(outside), least=least)


def bar_jobs():
    of = {(r["task"], r["seed"]): r["net"] for r in read("extremes_train")}
    proofs = [r for r in read("sharp_pilot") if r["proved"]]
    return [(i, of[r["task"], r["seed"]], r) for i in range(20) for r in [proofs[i % len(proofs)]]]


def table(rows):
    for kind in dict.fromkeys(r["kind"] for r in rows):
        some = [r for r in rows if r["kind"] == kind]
        print(f"{kind:26s} {len(some):3d} | " + ", ".join(f"{a} {sum(r['answer'] == a for r in some)}" for a in ("accepted", "refuted", "don't know")))

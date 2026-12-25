"""INV-03 (HYBRID.md, section 15): sections 13 and 14 again, with new networks and everything fixed before.
Usage: modal_exploratory.py --what fresh_train, then fresh, then fresh_small, fresh_wrong, fresh_a and fresh_b (the proofs, in parts of less than one hour), then fresh_table (only reads)"""
import json
from pathlib import Path

import cells as K
import modes as M
import sturdy as S

TRAIN = [(memory, seed) for memory in (2, 4) for seed in range(20, 28)]
CELLS = {"2": S.SMALL[2], "4": S.FINE}                                # one try for each network
LIMITS = dict(fresh_small=700., fresh_wrong=500., fresh_a=1000., fresh_b=1000.)
RESULTS = Path(__file__).parent / "results"
train, run, table = S.train, S.run, S.table


def read(name):
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf8"))


def jobs():
    return read("fresh_train")


def proof_jobs(part, rows=None, nets=None):
    """Every network that passes, once. The wrong programs and the networks that the attack breaks, with the same cells as the right program."""
    rows, nets = rows or read("fresh"), nets or {(r["task"], r["seed"]): r["net"] for r in jobs()}
    rows = [r | dict(net=nets[r["task"], r["seed"]], config=CELLS[r["task"][-1]], limit=LIMITS[part]) for r in rows]
    good = [r for r in rows if r["passes"] and r.get("program")]
    small, big = ([r | dict(case="right") for r in good if r["task"].endswith(m)] for m in "24")
    wrong = lambda some: [r | dict(case=w, program=M.changed(r["program"], w)) for w in M.WRONG for r in some if r["right_table"]]
    if part == "fresh_small":
        lend = next((r["program"] for r in good if r["right_table"]), None)
        return small + wrong(small) + [r | dict(case="broken by the attack", program=lend) for r in rows if lend and r["attack"] > K.EPS]
    return wrong(big) if part == "fresh_wrong" else big[part == "fresh_b"::2]


prove, proof_table = S.prove, S.proof_table


def verdict(rows, proofs):
    """The criteria of section 15."""
    key = lambda r: (r["task"], r["seed"])
    passing = {key(r): r["attack"] for r in rows if r["passes"]}
    proved = {key(r) for r in proofs if r["case"] == "right" and r["proved"]}
    yes, no = ([a for k, a in passing.items() if (k in proved) == w] for w in (True, False))
    pairs = [(a < b) + (a == b) / 2 for a in yes for b in no]
    others = [r for r in proofs if r["case"] != "right"]
    bad = [r for r in others if r["proved"]] + [r for r in proofs if r["contradiction"]]
    missing = set(passing) - {key(r) for r in proofs if r["case"] == "right"}
    says = ("INVALID" if bad else "NOT DECIDED" if len(passing) < 4 else "SUCCESS" if 2 * len(proved) >= len(passing) else "HALF" if len(proved) > 1 else "FAILURE")
    return dict(says=says, trained=len(rows), passing=len(passing), proved=len(proved), bad=len(bad), missing=sorted(missing), smaller_attack=sum(pairs) / len(pairs) if pairs else None,
                undecided=sum(r["why"] == "time over" or r["why"].startswith("error") for r in others), controls=len(others))


def final():
    proofs = [r for part in LIMITS for r in read(part)]
    proof_table(proofs)
    print(verdict(read("fresh"), proofs))

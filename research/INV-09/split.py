"""The evaluation of run.py on more than one machine, with the same code, places and seconds; run.py is not touched.
python split.py part 57 73 : the places 57 to 72 of the 100, one line for each. python split.py merge log... : the lines of all the logs, each place once, as run.py writes them."""
import json, sys, time
from multiprocessing import get_context
import numpy as np
import run
from run import HERE, text
PLACES, SECONDS = 100, 240
def places(): return np.random.default_rng(909).integers(500, len(text.data()[2]), PLACES)
def part(a, b):
    with get_context("spawn").Pool(8, run.begin, ("test", SECONDS)) as pool:
        for q in pool.imap_unordered(run.one, places()[a:b]): print(json.dumps(q), flush=True)
    print("end", flush=True)
def merge(*logs):
    import hashlib
    rows = {}
    for f in logs:
        for l in open(f, encoding="utf8"):
            if l.startswith('{"at"'): q = json.JSONDecoder().raw_decode(l)[0]; rows.setdefault(q["at"], q)
    at = [int(i) for i in places()]; assert sorted(set(at)) == sorted(rows), (len(rows), sorted(set(at) - set(rows))); r = [rows[i] for i in sorted(at)]; got = [q for q in r if q["letters"]]
    with get_context("spawn").Pool(8, run.begin, ("test", SECONDS)) as pool: [q.update(u) for q, u in zip(got, pool.map(run.again, got, chunksize=1))]
    mid = lambda k: float(np.median([np.inf if q[k] is None else q[k] for q in r])); a = dict(which="test", places=len(r), budget=SECONDS, logs=len(logs), code={f: hashlib.sha256((HERE / f).read_bytes()).hexdigest()[:16] for f in ("rule.py", "dual.py", "attack.py", "run.py")}, **{k: mid(k) for k in ("letters", "suffix", "lines", "real", "box")}, no_rule=sum(q["letters"] is None for q in r), short=sum((q["letters"] or 99) <= 16 for q in r), **{k: sum(q[k] for q in got) for k in ("cases", "out", "attacked", "wrong_rules", "wrong_accepted", "needed", "uses", "other")}, used_10=sum(q["uses"] >= 10 for q in got), used_once=sum(q["uses"] >= 1 for q in got))
    a["criterion"] = [a["letters"] <= 16, a["out"] == 0 and a["attacked"] == 0, a["wrong_accepted"] == 0]; print(json.dumps(a)); (HERE / "results/test.json").write_text(json.dumps(a | dict(rules=r), indent=1))
if __name__ == "__main__": merge(*sys.argv[2:]) if sys.argv[1] == "merge" else part(*map(int, sys.argv[2:]))

"""The networks and their programs, small enough for the repository. python ball_save.py out.json name=b.pkl=log ...   (log: what ball_lean.py printed, for the bounds that Lean accepted)"""
import json, pickle, re, sys
import numpy as np
rows = []
for a in sys.argv[2:]:
    name, p, log = a.split("="); eps, rho = re.search(r" eps (\S+) rho (\[.*?\])", open(log).read()).groups(); b = pickle.load(open(p, "rb")); r20 = lambda v: np.round(np.asarray(v, float) * 2 ** 20) / 2 ** 20; N, C = (r20(v) for v in b["q"]["powers"]); rd = r20(b["q"]["read"][1:]); F, fm = r20(b["F"]), r20(b["fm"])
    u = F @ (np.array(b["net"][7]) - fm); m = lambda c: float(np.prod(u[list(c)])); z0 = [float(v) for v in r20([sum(w * m(c) for w, c in zip(r, b["mon"])) for r in rd])]
    rows.append(dict(name=name, seed=b["seed"], text=b["text"], flat=float(b["flat"]), eps=float(eps), rho=json.loads(rho), next=N.tolist(), out=C.tolist(), z0=z0, axes=F.tolist(), middle=fm.tolist(), read=rd.tolist(), terms=[list(c) for c in b["mon"]], classes=len(b["G"]["C"]), net=b["net"]))
json.dump(rows, open(sys.argv[1], "w"))

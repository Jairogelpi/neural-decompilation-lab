"""INV-01.07: harder rival programs on the five development networks (see DIAGNOSIS.md, section 5).

Usage: python rivals.py    (about 15 minutes, 8 processes)
"""
import json
from multiprocessing import Pool
from pathlib import Path

from diagnosis import DEV, MAIN, N, D, np, part_b

if __name__ == "__main__":
    names = [(layer, w) for layer in (0, 1) for w in D.RIVALS if (layer, w) != (1, "unused")]
    with Pool(8) as pool:
        nets = {"K1": N.hand_built("K1")[0], **{f"dev{s}": n for s, n in zip(DEV, pool.starmap(N.train, [("T1", s) for s in DEV]))}}
        rows = pool.map(part_b, [(n, net, layer, MAIN[layer], 4, w) for n, net in nets.items() for layer, w in names], chunksize=1)
    res = Path(__file__).resolve().parent / "results"
    right = [r for r in json.loads((res / "diagnosis.json").read_text(encoding="utf8"))["directions"] if r["net"].startswith("dev") and r["k"] == 4 and r["form"] == MAIN[r["layer"] - 1]]
    summary = []
    for layer in (1, 2):
        for w in (False, True, *D.RIVALS):
            v = [r for r in (right if isinstance(w, bool) else rows) if r["net"] != "K1" and r["layer"] == layer and r["wrong_program"] == w]
            if v:
                summary.append(dict(layer=layer, program={False: "right", True: "wrong, first version"}.get(w, w), **{f"{k} {f.__name__}": round(float(f([r[k]["balanced"] for r in v])), 3) for k in ("single", "pair") for f in (np.median, np.min, np.max)}))
    (res / "rivals.json").write_text(json.dumps(dict(summary=summary, rows=rows), indent=1), encoding="utf8", newline="\n")
    for r in summary + [dict(net=r["net"], layer=r["layer"], program=r["wrong_program"], single=round(r["single"]["balanced"], 2), pair=round(r["pair"]["balanced"], 2)) for r in rows]:
        print(*r.values())

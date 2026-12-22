"""Phase B arms, pinned sources and the integrity check of a table. Shared by gpt2_sweep.py (Modal) and analyze.py."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
AUTHORS_COMMIT = "6e3d06881344a180c1d893d3e1f79862942cd693"
GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
IOI = [(3, 0), (4, 11), (5, 5), (6, 9), (7, 3), (7, 9), (8, 6), (8, 10), (9, 9), (9, 6), (10, 7), (11, 10)]
RANDOM = [(0, 3), (1, 0), (1, 10), (3, 8), (3, 9), (3, 10), (4, 8), (6, 5), (6, 10), (7, 10), (8, 1), (8, 8)]
# arm: (heads, replacement, evaluator). "padded_mean" is the authors' mean, padding positions included.
ARMS = dict(B1=(IOI, "padded_mean", "authors"), B2=(IOI, "mean", "ours"), B3=(IOI, "zero", "ours"),
            B4=(RANDOM, "mean", "ours"), B5=(IOI, "padded_mean", "ours"))
CONFIGS, PROMPTS, INTACT_TOL, SAME_READ_TOL = 2 ** 12, 512, 1e-4, 1e-3


def version():
    h = hashlib.sha256()
    for p in ("gpt2_sweep.py", "phase_b_spec.py"):
        h.update((HERE / p).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def table_problems(folder, arm, commit):
    """Reasons not to accept results/tables/<arm>.npz as produced by this code at this clean commit."""
    import numpy as np
    npz, side = Path(folder) / f"{arm}.npz", Path(folder) / f"{arm}.json"
    if not npz.exists() or not side.exists():
        return [f"{arm}: table or provenance file missing"]
    info, bad = json.loads(side.read_text()), []
    want = dict(arm=arm, version=version(), commit=commit, dirty=False, authors_commit=AUTHORS_COMMIT, gpt2_revision=GPT2_REVISION,
                configs=CONFIGS, sha256=hashlib.sha256(npz.read_bytes()).hexdigest())
    bad += [f"{arm}: {k} is {info.get(k)!r}, expected {v!r}" for k, v in want.items() if info.get(k) != v]
    if any(b.startswith(f"{arm}: sha256") for b in bad):
        return bad                                          # do not open a file that is not the one recorded
    t = np.load(npz)
    if t["values"].shape != (CONFIGS, PROMPTS) or t["mean"].shape != (CONFIGS,) or not np.isfinite(t["values"]).all():
        return bad + [f"{arm}: wrong shape or non-finite values"]
    if not np.allclose(t["values"].mean(1, dtype=np.float64), t["mean"], atol=1e-5):
        bad.append(f"{arm}: means do not match the per-prompt values")
    if t["heads"].tolist() != [list(h) for h in ARMS[arm][0]]:
        bad.append(f"{arm}: other heads")
    if not abs(t["mean"][-1] - info.get("reference_mean", np.nan)) <= INTACT_TOL:
        bad.append(f"{arm}: all heads active does not reproduce the unmodified model")
    return bad


def cross_problems(tables):
    """Same prompts in every arm; B1 and B5 agree on the prompts without padding, where both read the same token."""
    import numpy as np
    b1 = tables["B1"]
    bad = [f"{a}: other prompts than B1" for a, t in tables.items() if t["texts"].tolist() != b1["texts"].tolist()]
    if bad:
        return bad
    full = b1["lengths"] == b1["lengths"].max()
    worst = np.abs(b1["values"][:, full] - tables["B5"]["values"][:, full]).max()
    return [f"B1 and B5 differ by {worst:.2g} on prompts without padding"] if worst > SAME_READ_TOL else []

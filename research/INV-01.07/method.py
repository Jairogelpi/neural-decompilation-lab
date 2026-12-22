"""INV-01.07: labels from zero ablations, program forms, and held-out interchange interventions."""
from itertools import combinations

import numpy as np

from nets import LIB, hidden, inputs, output, tail

GROUPS = ("pos", "neg", "gate", "shared", "none")
TOL = 0.15                                                         # agreement, and what counts as an observed change
CUT = dict(matters=1e-3, gate=1e-2, present=0.02, activation=0.5)

# What each group of units carries in one layer. g = [c > 0], f1 / f0 = operation for c > 0 / c < 0, d1 = f1 - f0, d0 = f0 - f1.
FORMS = {
    "select":      dict(pos="f1", neg="f0", gate="g"),
    "gated":       dict(pos="g*f1", neg="(1-g)*f0"),
    "correct0":    dict(shared="f0", pos="d1", gate="g"),
    "correct1":    dict(shared="f1", neg="d0", gate="g"),
    "correct0_gated": dict(shared="f0", pos="g*d1"),
    "correct1_gated": dict(shared="f1", neg="(1-g)*d0"),
    "opaque":      dict(),
}


def variables(x, ops):
    f1, f0 = (LIB[k](x[:, 0], x[:, 1]) for k in ops)
    g = (x[:, 2] > 0).astype(float)
    return {"g": g, "f1": f1, "f0": f0, "d1": f1 - f0, "d0": f0 - f1, "g*f1": g * f1, "(1-g)*f0": (1 - g) * f0, "g*d1": g * (f1 - f0), "(1-g)*d0": (1 - g) * (f0 - f1)}


def readout(form, v):
    g = v["g"]
    return {"select": lambda: g * v["f1"] + (1 - g) * v["f0"], "gated": lambda: v["g*f1"] + v["(1-g)*f0"],
            "correct0": lambda: v["f0"] + g * v["d1"], "correct1": lambda: v["f1"] + (1 - g) * v["d0"],
            "correct0_gated": lambda: v["f0"] + v["g*d1"], "correct1_gated": lambda: v["f1"] + v["(1-g)*d0"],
            "opaque": lambda: g * v["f1"] + (1 - g) * v["f0"]}[form]()


def find_ops(net, x):
    """Operation of each branch: the library function closest to the network's output for that sign of c."""
    y, pos = output(net, x), x[:, 2] > 0
    return tuple(min(LIB, key=lambda k: np.mean((LIB[k](x[s, 0], x[s, 1]) - y[s]) ** 2)) for s in (pos, ~pos))


# ---------------------------------------------------------------- discovery: ablation of units and of pairs

def singles(net, layer, h, fill):
    """Change of the output, v - v_i, when each unit is replaced by fill[i]: array (units, inputs)."""
    v, out = tail(net, layer, h), []
    for i in range(h.shape[1]):
        k = h.copy()
        k[:, i] = fill[i]
        out.append(v - tail(net, layer, k))
    return np.stack(out)


def pair_energy(net, layer, h, pos, fill):
    """Mean square of I(i,j) = v - v_i - v_j + v_ij, for c > 0 and for c < 0."""
    v, e, n = tail(net, layer, h), singles(net, layer, h, fill), h.shape[1]
    out = np.zeros((2, n, n))
    for i, j in combinations(range(n), 2):
        k = h.copy()
        k[:, [i, j]] = fill[[i, j]]
        inter = e[i] + e[j] - (v - tail(net, layer, k))
        out[:, i, j] = out[:, j, i] = np.mean(inter[pos] ** 2), np.mean(inter[~pos] ** 2)
    return out


def labels(net, layer, x, mode="pairs", cut=CUT):
    """Label of each unit and its single-ablation energy relative to the output variance, for c > 0 and c < 0.

    A unit matters for one sign of c if zeroing it changes the output by more than cut['matters'] of the variance there.
    mode 'pairs': the method of the pilot. 'pairs+max': also replaces units by their maximum (added in the diagnosis). 'single': no pair information. 'activation': gate units found by reading activations, without ablations.
    """
    h, pos = hidden(net, x)[layer], x[:, 2] > 0
    v = tail(net, layer, h)
    var = np.array([v[pos].var(), v[~pos].var()])[:, None]
    e = singles(net, layer, h, np.zeros(h.shape[1]))
    E = np.stack([np.mean(e[:, pos] ** 2, 1), np.mean(e[:, ~pos] ** 2, 1)]) / var
    m = E >= cut["matters"]
    lab = np.where(m[0] & m[1], "shared", np.where(m[0], "pos", np.where(m[1], "neg", "none"))).astype("<U6")
    if mode in ("pairs", "pairs+max"):                                            # ablating a gate unit wakes up units that matter only for the other sign of c
        gate = np.zeros(len(lab), bool)
        for fill in (np.zeros(h.shape[1]), h.mean(0), *([h.max(0)] if mode == "pairs+max" else [])):
            inter = pair_energy(net, layer, h, pos, fill) / var[:, :, None]
            ef = singles(net, layer, h, fill)
            asleep = np.stack([np.mean(ef[:, pos] ** 2, 1), np.mean(ef[:, ~pos] ** 2, 1)]) / var < cut["matters"]
            for s in (0, 1):
                gate |= inter[s][:, asleep[s] & m[1 - s]].sum(1) >= cut["gate"]
        lab[gate & (lab != "none")] = "gate"
    elif mode == "activation":
        s, sd = np.where(pos, 1.0, -1.0), np.maximum(h.std(0), 1e-300)
        r2 = (((h - h.mean(0)) * (s - s.mean())[:, None]).mean(0) / (sd * s.std())) ** 2
        lab[(r2 >= cut["activation"]) & (lab != "none")] = "gate"
    return lab, E.sum(0)


def choose_form(lab, energy, cut=CUT):
    """The form whose variables all have units and that covers the largest share of the single-unit effects; opaque below one half."""
    share = {g: energy[lab == g].sum() / energy.sum() for g in GROUPS}
    ok = [f for f, var in FORMS.items() if var and all(share[g] >= cut["present"] for g in var)]
    best = max(ok, key=lambda f: sum(share[g] for g in FORMS[f]), default="opaque")
    return best if sum(share[g] for g in FORMS[best]) >= 0.5 else "opaque"


# ---------------------------------------------------------------- validation: the same interchange battery for every form

BATTERY = [(g,) for g in GROUPS] + list(combinations(GROUPS[:4], 2))  # in the pairs, each group gets its own source input


def battery(net, layer, lab, ops, rng, m=2000, forms=tuple(FORMS)):
    """Runs every intervention once and scores all forms on it. A form says 'no change' for groups it has no variable for."""
    act, new, pred = [], [], {f: [] for f in forms}
    for groups in BATTERY:
        x = inputs(rng, m)
        h, var = hidden(net, x)[layer], variables(x, ops)
        act.append(tail(net, layer, h))
        patched, swapped = h.copy(), {f: dict(var) for f in forms}
        for g in groups:
            src = inputs(rng, m)
            hs, vs = hidden(net, src)[layer], variables(src, ops)
            patched[:, lab == g] = hs[:, lab == g]
            for f in forms:
                if g in FORMS[f]:
                    swapped[f][FORMS[f][g]] = vs[FORMS[f][g]]
        new.append(tail(net, layer, patched))
        for f in forms:                                            # predicted output = observed base output + predicted change
            pred[f].append(act[-1] + readout(f, swapped[f]) - readout(f, var))
    act, new = np.concatenate(act), np.concatenate(new)
    return {f: score(act, new, np.concatenate(p)) for f, p in pred.items()}


def score(base, actual, predicted):
    changed = np.abs(actual - base) > TOL
    hit = np.abs(predicted - actual) <= TOL
    parts = [float(hit[s].mean()) if s.any() else float("nan") for s in (changed, ~changed)]
    den = np.mean((actual - base) ** 2)
    return dict(balanced=float(np.mean(parts)), changed=parts[0], unchanged=parts[1], share_changed=float(changed.mean()),
                nrmse=float(np.sqrt(np.mean((predicted - actual) ** 2) / den)) if den > 0 else float("nan"))


def best_partition(net, layer, ops, form, rng, restarts=3, sweeps=4, m=200):
    """Diagnostic, not part of the method: hill climbing over assignments of whole units, on interchange interventions themselves.
    Its score on NEW inputs says how far whole units can go, whatever the labelling rule."""
    names, n = [*FORMS[form], "none"], hidden(net, inputs(rng, 1))[layer].shape[1]
    seed = int(rng.integers(2 ** 32))
    value = lambda lab: (lambda s: s["balanced"] - 0.1 * min(s["nrmse"], 3))(battery(net, layer, lab, ops, np.random.default_rng(seed), m, (form,))[form])
    best = (-np.inf, None)
    for _ in range(restarts):
        lab = rng.choice(names, n).astype("<U6")
        now = value(lab)
        for _ in range(sweeps):
            old = now
            for i in rng.permutation(n):
                for g in names:
                    if g != lab[i]:
                        trial = lab.copy()
                        trial[i] = g
                        s = value(trial)
                        if s > now:
                            lab, now = trial, s
            if now == old:
                break
        if now > best[0]:
            best = now, lab
    return best[1]

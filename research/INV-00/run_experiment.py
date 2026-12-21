"""Reproduce INV-00: train, single-neuron zero ablations, save results and figures."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from ndl.xor import X, Y, forward, train  # noqa: E402

SEED, EPOCHS, LR = 42, 5000, 0.1


def run():
    params, loss = train(SEED, EPOCHS, LR)
    h, p = forward(params)
    ablations = []
    for j in range(4):
        _, q = forward(params, ablate=[j])
        ablations.append({"neuron": j,
                          "accuracy": float(np.mean((q >= .5) == Y)),
                          "mean_abs_prob_change": float(np.mean(abs(q - p))),
                          "probabilities": q[:, 0].tolist()})
    return {"config": {"seed": SEED, "epochs": EPOCHS, "lr": LR, "architecture": "2-4-1 tanh/sigmoid",
                       "ablation": "zero", "numpy": np.__version__},
            "params": {k: v.tolist() for k, v in params.items()},
            "inputs": X.tolist(), "targets": Y[:, 0].tolist(),
            "probabilities": p[:, 0].tolist(),
            "accuracy": float(np.mean((p >= .5) == Y)),
            "hidden_activations": h.tolist(),
            "final_loss": float(loss[-1]),
            "ablations": ablations}, loss


if __name__ == "__main__":
    res, loss = run()
    out = HERE / "results"; out.mkdir(exist_ok=True)
    (out / "inv00_results.json").write_text(json.dumps(res, indent=2))
    np.savetxt(out / "loss.csv", loss, header="cross_entropy", comments="")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = HERE / "figures"; fig.mkdir(exist_ok=True)
    plt.plot(loss); plt.xlabel("Epoch"); plt.ylabel("Cross-entropy"); plt.yscale("log"); plt.grid(alpha=.2)
    plt.savefig(fig / "loss.png", dpi=120, bbox_inches="tight"); plt.close()
    plt.imshow(np.array(res["hidden_activations"]), cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
    plt.colorbar(label="tanh activation"); plt.xticks(range(4)); plt.yticks(range(4), ["(0,0)", "(0,1)", "(1,0)", "(1,1)"])
    plt.xlabel("Hidden neuron"); plt.ylabel("Input")
    plt.savefig(fig / "activations.png", dpi=120, bbox_inches="tight"); plt.close()
    print(json.dumps({k: res[k] for k in ("accuracy", "probabilities", "final_loss")}, indent=2))
    for a in res["ablations"]:
        print(f"neuron {a['neuron']}: accuracy {a['accuracy']:.0%}, mean |dp| {a['mean_abs_prob_change']:.3f}")

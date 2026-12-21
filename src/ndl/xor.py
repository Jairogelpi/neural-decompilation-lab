"""2-4-1 tanh/sigmoid network for XOR, extracted verbatim from research/INV-00/INV_00.ipynb."""
import numpy as np

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
Y = np.array([[0], [1], [1], [0]], dtype=float)


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -60, 60)))


def train(seed=42, epochs=5000, lr=0.1, X=X, y=Y):
    """Full-batch gradient descent on binary cross-entropy. Returns (params, loss per epoch)."""
    rng = np.random.default_rng(seed)
    W = rng.normal(size=(2, 4)); b = np.zeros((1, 4))
    V = rng.normal(size=(4, 1)); d = np.zeros((1, 1))
    loss = []
    for _ in range(epochs):
        h = np.tanh(X @ W + b); p = sigmoid(h @ V + d)
        e = (p - y) / len(X); dh = (e @ V.T) * (1 - h * h)
        V -= lr * h.T @ e; d -= lr * e.sum(axis=0, keepdims=True)
        W -= lr * X.T @ dh; b -= lr * dh.sum(axis=0, keepdims=True)
        loss.append(float(-np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))))
    return {"W": W, "b": b, "V": V, "d": d}, np.array(loss)


def masked_logits(params, masks, X=X, mean_ablation=False):
    """Output logits, one row per mask and one column per input; masks[:, j] = 0 ablates hidden neuron j."""
    h = np.tanh(X @ params["W"] + params["b"])
    fill = h.mean(axis=0) if mean_ablation else np.zeros(h.shape[1])
    m = np.asarray(masks)[:, None, :]
    return (m * h[None] + (1 - m) * fill) @ params["V"][:, 0] + params["d"][0, 0]


def forward(params, X=X, ablate=()):
    """Hidden activations and output probabilities; neurons in `ablate` are zero-ablated."""
    h = np.tanh(X @ params["W"] + params["b"])
    h[:, list(ablate)] = 0
    return h, sigmoid(h @ params["V"] + params["d"])

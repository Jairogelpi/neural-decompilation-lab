# INV-00 · Theory

The notation follows [src/ndl/xor.py](../../src/ndl/xor.py).

## Model

Input $x \in \{0,1\}^2$, hidden layer of 4 tanh units, sigmoid output:

$$h = \tanh(xW + b), \qquad p = \sigma(hV + d), \qquad \sigma(z) = \frac{1}{1+e^{-z}}$$

with $W \in \mathbb{R}^{2\times4}$, $b \in \mathbb{R}^{4}$, $V \in \mathbb{R}^{4\times1}$, $d \in \mathbb{R}$: $8+4+4+1 = 17$ parameters.

XOR is not linearly separable, so a model without a non-linear hidden layer cannot solve it. The tanh layer maps the four inputs to a representation where the output unit can separate them.

## Loss

Binary cross-entropy over the $N=4$ inputs:

$$L = -\frac{1}{N}\sum_i \big[y_i \log p_i + (1-y_i)\log(1-p_i)\big]$$

## Gradients (full-batch gradient descent, learning rate $\eta = 0.1$)

With $e = (p - y)/N$ (the sigmoid + cross-entropy gradient with respect to the output pre-activation):

$$\nabla_V = h^\top e, \quad \nabla_d = \textstyle\sum e, \quad \delta_h = (eV^\top) \odot (1 - h^2), \quad \nabla_W = x^\top \delta_h, \quad \nabla_b = \textstyle\sum \delta_h$$

Each parameter is updated as $\theta \leftarrow \theta - \eta\nabla_\theta$.

## Zero ablation

Neuron $j$ is ablated by setting $h_j = 0$ for every input and recomputing $p$. Since $\tanh(0)=0$, this equals a neuron that outputs its "neutral" value. It is **not** the same as mean ablation or resampling ablation, which can give different conclusions.

## Functional vs mechanistic equivalence

- **Functional:** two systems give the same output on every input of the domain. Here this can be checked exhaustively on the 4 inputs.
- **Mechanistic:** two systems compute the output by the same internal procedure, under an explicit and validated abstraction. INV-00 does not establish this.

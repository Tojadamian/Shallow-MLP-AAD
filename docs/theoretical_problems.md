# Theoretical Problems — Solutions (Lab 02, Slide 3)

This document solves the three manual problems from slide 3 of [Lab02-(MLPsentinel).pdf](../Lab02-%28MLPsentinel%29.pdf). The explanations use simple academic English and standard notation.

---

## Problem 1: Derivatives of Activation Functions and the Gain Parameter $g$

We differentiate three activation functions with respect to the input variable $v$, and examine the role of the gain parameter $g$. We assume $g > 0$ in the main analysis and briefly note $g \le 0$.

### 1.1 Sigmoid

$$
f(v) = \frac{1}{1 + \exp(-gv)}
$$

**Derivative:** Using the chain rule,

$$
f'(v) = \frac{g \exp(-gv)}{\bigl(1 + \exp(-gv)\bigr)^2} = g \cdot \frac{1}{1 + \exp(-gv)} \cdot \frac{\exp(-gv)}{1 + \exp(-gv)} = g \cdot f(v)\bigl(1 - f(v)\bigr).
$$

**Values at the origin ($v = 0$):**

$$
f(0) = \frac{1}{1 + 1} = \frac{1}{2}, \qquad f'(0) = g \cdot \frac{1}{2}\left(1 - \frac{1}{2}\right) = \frac{g}{4}.
$$

**Effect of $g$:**
- $f(0) = \frac{1}{2}$ does **not** depend on $g$.
- The slope at the origin $f'(0) = \frac{g}{4}$ increases linearly with $g$.
- For larger $g > 0$, the curve becomes steeper near $v = 0$ and approaches a step function from $0$ to $1$.
- For smaller $g > 0$, the curve becomes flatter and approaches the constant $0.5$.
- For $g < 0$, the curve flips horizontally and becomes decreasing.

---

### 1.2 Hyperbolic Tangent (`tanh`)

$$
f(v) = \tanh\left(\frac{gv}{2}\right) = \frac{1 - \exp(-gv)}{1 + \exp(-gv)}
$$

Note that both forms are equal (multiply numerator and denominator of $\frac{e^{gv/2} - e^{-gv/2}}{e^{gv/2} + e^{-gv/2}}$ by $e^{-gv/2}$).

**Derivative:**

$$
f'(v) = \frac{g}{2}\mathrm{sech}^2\left(\frac{gv}{2}\right) = \frac{g}{2}\bigl(1 - f(v)^2\bigr) = \frac{2g \exp(-gv)}{\bigl(1 + \exp(-gv)\bigr)^2}.
$$

**Values at the origin ($v = 0$):**

$$
f(0) = \tanh(0) = 0, \qquad f'(0) = \frac{g}{2}(1 - 0) = \frac{g}{2}.
$$

**Effect of $g$:**
- $f(0) = 0$ does **not** depend on $g$.
- The slope at the origin $f'(0) = \frac{g}{2}$ is twice the slope of sigmoid for the same $g$.
- For larger $g > 0$, the curve approaches the sign function ($-1$ for $v < 0$, $+1$ for $v > 0$).
- For smaller $g > 0$, the curve stays nearly linear over a wider range around $v = 0$.
- For $g < 0$, the curve flips horizontally.

---

### 1.3 ReLU (Piecewise)

```math
f(v) = \frac{g}{2}\bigl(v + |v|\bigr) = \begin{cases}
gv, & v > 0 \\
0, & v \le 0
\end{cases}
```

**Derivative (piecewise):**

```math
f'(v) = \begin{cases}
g, & v > 0 \\
0, & v < 0
\end{cases}
```

At $v = 0$, the function is **not differentiable** when $g \neq 0$, because the left derivative ($0$) and right derivative ($g$) are different. In numerical libraries, a fixed subgradient value (commonly $0$) is assigned at $v = 0$.

**Values at the origin ($v = 0$):**
- $f(0) = 0$ (does not depend on $g$).
- $f'(0)$ is undefined for $g \neq 0$ (subdifferential $[0, g]$ when $g > 0$).

**Effect of $g$:**
- $g$ scales the positive slope linearly and does **not** cause saturation.
- For $g = 1$, this is the standard ReLU. For $g > 1$, outputs and gradients on the positive side are larger; for $0 < g < 1$, they are smaller.

---

### 1.4 Summary Table

| Function | $f(0)$ | $f'(v)$ | $f'(0)$ | Range ($g > 0$) |
| :--- | :---: | :---: | :---: | :---: |
| Sigmoid | $1/2$ | $g \cdot f(v)(1 - f(v))$ | $g/4$ | $(0, 1)$ |
| `tanh(gv/2)` | $0$ | $\frac{g}{2}(1 - f(v)^2)$ | $g/2$ | $(-1, 1)$ |
| ReLU | $0$ | $g$ ($v > 0$), $0$ ($v < 0$) | undefined | $[0, +\infty)$ |

### 1.5 Can $g$ Be a Useful Meta-Parameter in Training?

**Short answer:** Yes, it can help in specific cases, but it is usually **not necessary** because its effect can be absorbed by the network weights and learning rate.

- **Possible benefits:**
  - For sigmoid and `tanh`, $g$ controls how sharp the transition is. Starting with a small $g$ avoids early saturation (vanishing gradients). Increasing $g$ slowly later makes decisions sharper.
  - It changes the gradient scale near zero, which changes the effective learning speed.
- **Main limitation (redundancy):**
  - For sigmoid and `tanh`, $g(w^\top x + b) = (gw)^\top x + (gb)$, so scaling the incoming weights and bias has the exact same effect.
  - For ReLU, $g$ can be moved into the weights of the next layer ($W_{\text{next}} \cdot g$).
  - Because of this, proper input scaling, weight initialization, and learning-rate tuning usually replace a separate gain parameter $g$.

---

## Problem 2: Perceptron Weights for OR, AND, and XOR

We use a perceptron with two inputs $(x_1, x_2) \in \lbrace 0, 1 \rbrace^2$, a constant bias input $x_0 = 1$, weights $w = (w_0, w_1, w_2)$, linear combination $v = w_0 + w_1 x_1 + w_2 x_2$, and the step activation function:

```math
y = \begin{cases}
1, & v \ge 0 \\
0, & v < 0
\end{cases}
```

### 2.1 OR Gate

Desired outputs: $(0,0)\to 0$, $(1,0)\to 1$, $(0,1)\to 1$, $(1,1)\to 1$.

Inequalities:
- $w_0 < 0$
- $w_0 + w_1 \ge 0$
- $w_0 + w_2 \ge 0$
- $w_0 + w_1 + w_2 \ge 0$

One simple solution is:

$$
w_{\text{OR}} = (-0.5, 1, 1)
$$

| $(x_1, x_2)$ | $v = -0.5 + x_1 + x_2$ | Output $y$ | Target |
| :---: | :---: | :---: | :---: |
| $(0, 0)$ | $-0.5$ | $0$ | $0$ |
| $(1, 0)$ | $+0.5$ | $1$ | $1$ |
| $(0, 1)$ | $+0.5$ | $1$ | $1$ |
| $(1, 1)$ | $+1.5$ | $1$ | $1$ |

### 2.2 AND Gate

Desired outputs: $(0,0)\to 0$, $(1,0)\to 0$, $(0,1)\to 0$, $(1,1)\to 1$.

Inequalities:
- $w_0 < 0$
- $w_0 + w_1 < 0$
- $w_0 + w_2 < 0$
- $w_0 + w_1 + w_2 \ge 0$

One simple solution is:

$$
w_{\text{AND}} = (-1.5, 1, 1)
$$

| $(x_1, x_2)$ | $v = -1.5 + x_1 + x_2$ | Output $y$ | Target |
| :---: | :---: | :---: | :---: |
| $(0, 0)$ | $-1.5$ | $0$ | $0$ |
| $(1, 0)$ | $-0.5$ | $0$ | $0$ |
| $(0, 1)$ | $-0.5$ | $0$ | $0$ |
| $(1, 1)$ | $+0.5$ | $1$ | $1$ |

### 2.3 XOR Gate (Two Operative Layers)

A single perceptron cannot implement XOR because the classes $\lbrace (1,0), (0,1) \rbrace$ and $\lbrace (0,0), (1,1) \rbrace$ are **not linearly separable**.

We add a hidden layer with two neurons:
- Hidden neuron 1 ($h_1$): computes `OR` with $w_1^{(1)} = (-0.5, 1, 1)$.
- Hidden neuron 2 ($h_2$): computes `AND` with $w_2^{(1)} = (-1.5, 1, 1)$.
- Output neuron ($y$): computes $h_1 \text{ AND NOT } h_2$ with $w^{(2)} = (-0.5, 1, -1)$.

Verification:

| $(x_1, x_2)$ | $h_1$ (OR) | $h_2$ (AND) | $v^{(2)} = -0.5 + h_1 - h_2$ | Output $y$ | Target |
| :---: | :---: | :---: | :---: | :---: | :---: |
| $(0, 0)$ | $0$ | $0$ | $-0.5$ | $0$ | $0$ |
| $(1, 0)$ | $1$ | $0$ | $+0.5$ | $1$ | $1$ |
| $(0, 1)$ | $1$ | $0$ | $+0.5$ | $1$ | $1$ |
| $(1, 1)$ | $1$ | $1$ | $-0.5$ | $0$ | $0$ |

*(Other weight choices also work, such as hidden neurons computing `OR` and `NAND`, followed by an `AND` output neuron.)*

---

## Problem 3: Conditions for Linear Behavior in a Two-Layer Network

Consider a two-layer network (input / hidden / output) using the saturating piecewise-linear activation function:

```math
f(v) = \begin{cases}
1, & v > 1 \\
v, & -1 < v < 1 \\
-1, & v < -1
\end{cases}
```

*(By continuity, $f(\pm 1) = \pm 1$.)*

Let $x \in \mathbb{R}^d$ be the input vector, $W^{(1)} \in \mathbb{R}^{H \times d}$ and $b^{(1)} \in \mathbb{R}^H$ the hidden-layer parameters, and $W^{(2)} \in \mathbb{R}^{m \times H}$ and $b^{(2)} \in \mathbb{R}^m$ the output-layer parameters:

$$
v^{(1)} = W^{(1)} x + b^{(1)}, \qquad h = f\left(v^{(1)}\right), \qquad v^{(2)} = W^{(2)} h + b^{(2)}, \qquad y = f\left(v^{(2)}\right).
$$

### 3.1 Exact Conditions (No Saturation)

For the network to stay inside the linear region of $f$ for every input $x$ in the operating domain $\mathcal{X}$, **no neuron in either layer may saturate**:

1. **Hidden layer:** for every hidden neuron $j = 1, \dots, H$ and every $x \in \mathcal{X}$,

   $$
   \left|v_j^{(1)}\right| = \left|\sum_{i=1}^{d} W_{ji}^{(1)} x_i + b_j^{(1)}\right| \le 1.
   $$

2. **Output layer:** for every output neuron $k = 1, \dots, m$ and every $x \in \mathcal{X}$,

   $$
   \left|v_k^{(2)}\right| = \left|\sum_{j=1}^{H} W_{kj}^{(2)} \left(\sum_{i=1}^{d} W_{ji}^{(1)} x_i + b_j^{(1)}\right) + b_k^{(2)}\right| \le 1.
   $$

When both conditions hold, $f(v) = v$ everywhere in the forward pass, so:

$$
y = W^{(2)} W^{(1)} x + \bigl(W^{(2)} b^{(1)} + b^{(2)}\bigr).
$$

- In general, this is an **affine filter** (linear map plus constant offset).
- For a **strictly linear filter** (no offset, $y = W_{\text{eq}} x$), we also require the total bias term to be zero:

  $$
  W^{(2)} b^{(1)} + b^{(2)} = 0
  $$

  (most simply, $b^{(1)} = 0$ and $b^{(2)} = 0$).

### 3.2 Simple Sufficient Conditions (Matrix Norms)

With zero biases ($b^{(1)} = 0$, $b^{(2)} = 0$), a sufficient condition using the $\ell_\infty$ norm (largest absolute component / largest row sum of absolute values) is:

$$
\left\lVert W^{(1)} \right\rVert_\infty \lVert x \rVert_\infty \le 1 \qquad \text{and} \qquad \left\lVert W^{(2)} W^{(1)} \right\rVert_\infty \lVert x \rVert_\infty \le 1
$$

for all $x \in \mathcal{X}$. An even simpler (stronger) pair of conditions is:

$$
\left\lVert W^{(1)} \right\rVert_\infty \lVert x \rVert_\infty \le 1 \qquad \text{and} \qquad \left\lVert W^{(2)} \right\rVert_\infty \le 1.
$$

**Interpretation:** Keep the input magnitude and weight magnitudes small enough so that every pre-activation remains within $[-1, 1]$. Note that in this regime the two layers collapse into a single matrix $W_{\text{eq}} = W^{(2)} W^{(1)}$, so the network loses its non-linear capability and behaves no differently from a single linear layer.

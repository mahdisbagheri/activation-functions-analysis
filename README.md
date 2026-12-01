# Activation Functions Analysis

A numerical study of 16 neural network activation functions implemented from scratch in NumPy and verified against PyTorch automatic differentiation.

## Implementations

Sigmoid, Tanh, PLTanh, SoftSign, Softmax, ReLU, Leaky ReLU, PReLU, ELU, TeLU, SELU, Maxout, GELU, SiLU, Swish and Mish.

## Methodology

- Evaluate forward functions and analytical derivatives over [-5, 5].
- Compare against PyTorch references and central finite differences.
- Exclude undefined classical derivatives at non-differentiable points.
- Verify the full Softmax Jacobian and parameter gradients of PLTanh, PReLU and Swish.
- Generate comparative function and derivative plots.

## Experimental results

| Verification | Maximum discrepancy |
|---|---:|
| Forward values | 8.88e-16 |
| Analytical vs. autograd input gradients | 9.55e-15 |
| Softmax Jacobian | 2.78e-17 |

All 16 functions and the three parameter-gradient checks passed in the original experiment.

## Getting started

```bash
pip install numpy matplotlib torch jupyter
jupyter notebook activation_functions.ipynb
```

Run all cells to reproduce the plots and checks. Exact numerical discrepancies may vary by environment.

## Recorded results visualization

![Recorded experiment comparison](figures/recorded_results.svg)

## Validation checks

```bash
pip install -r requirements.txt
python -m pytest -q
```

The tests check notebook syntax and selected numerical/model behavior without retraining on the full dataset.

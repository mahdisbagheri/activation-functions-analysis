# Activation Functions Analysis

NumPy implementations of 16 neural network activation functions with analytical derivatives, PyTorch autograd verification, and finite-difference checks.

## Highlights
- Forward and gradient comparisons, including non-smooth points.
- Full Softmax Jacobian and trainable activation parameter checks.
- Function and derivative visualizations over [-5, 5].

## Recorded results
All 16 functions passed the original numerical checks. Maximum forward discrepancy: `8.88e-16`; maximum input-gradient discrepancy: `9.55e-15`.

## Run
```bash
pip install numpy matplotlib torch jupyter
jupyter notebook activation_functions.ipynb
```

Run all cells to reproduce the plots and checks. Results may vary by environment.

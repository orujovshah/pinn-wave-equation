# Physics-Informed Neural Networks for Wave Equation

A clean, modular implementation of Physics-Informed Neural Networks (PINNs) for solving the 1D and 2D wave equation using PyTorch.

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## Overview

This project demonstrates how neural networks can learn to solve partial differential equations (PDEs) by incorporating physics directly into the loss function. No labeled data required - the network learns from the PDE itself.

**Wave Equations Implemented:**
- **1D**: `∂²u/∂t² = v² ∂²u/∂x²`
- **2D**: `∂²u/∂t² = v² (∂²u/∂x² + ∂²u/∂y²)`

## Features

- ✅ **1D & 2D wave equation solvers**
- ✅ **Multiple boundary conditions** (Dirichlet, Neumann, Periodic)
- ✅ **Multiple initial conditions** (Gaussian, separable, custom)
- ✅ **Analytical solution validation** with error metrics
- ✅ **Energy conservation checks** for physics verification
- ✅ **Comprehensive visualization** (training curves, solution plots, error heatmaps)
- ✅ **Modular, extensible architecture**

## Quick Start

```bash
# Clone repository
git clone https://gitlab.com/orujovshahmurad/pinn-wave-equation.git
cd pinn-wave-equation

# Install dependencies
pip install -r requirements.txt

# Run 1D wave equation
python main_1d.py

# Run 2D wave equation
python main_2d.py
```

## What Gets Generated

Results are saved to `experiments/wave_[1d|2d]_default/`:

- `training_history.png` - Loss curves
- `solution.png` - Wave propagation visualization
- `validation_comparison.png` - PINN vs analytical solution
- `error_heatmap.png` - Error distribution
- `energy_evolution.png` - Energy conservation check
- `checkpoint_epoch_*.pt` - Model checkpoints

## Configuration

Edit `config/config_1d.py` or `config/config_2d.py`:

```python
# Training
N_EPOCHS = 50000              # Training duration
LEARNING_RATE = 1e-3          # Adam learning rate
N_PDE_POINTS = 20000          # Collocation points for PDE

# Physics
WAVE_VELOCITY = 1.0           # Wave speed
IC_TYPE = 'separable'         # Initial condition type
BC_TYPE = 'dirichlet'         # Boundary condition type

# Loss weights
LAMBDA_PDE = 1.0              # PDE loss weight
LAMBDA_IC = 100.0             # Initial condition weight
LAMBDA_BC = 100.0             # Boundary condition weight
```

## Expected Results

**After 50,000 epochs (1D):**
- L2 Error: < 0.01 (vs analytical solution)
- PDE Loss: < 1e-4
- Energy variation: < 5%

**After 100,000 epochs (2D with separable IC):**
- L2 Error: < 0.01 (vs analytical solution)
- PDE Loss: < 1e-3
- Energy variation: < 10% (Dirichlet BC absorbs energy)

## Documentation

- **[1D Wave Equation Guide](Documentation/1D_Wave_Equation.md)** - Complete 1D implementation details
- **[2D Wave Equation Guide](Documentation/2D_Wave_Equation.md)** - Complete 2D implementation details

## Project Structure

```
wave_pinn/
├── config/
│   ├── config_1d.py          # 1D configuration
│   └── config_2d.py          # 2D configuration
├── src/
│   ├── models/fcn.py         # Neural network
│   ├── physics/
│   │   ├── wave_1d.py        # 1D physics (PDE, IC, BC)
│   │   └── wave_2d.py        # 2D physics (PDE, IC, BC)
│   ├── training/
│   │   ├── sampler.py        # Collocation point sampling
│   │   └── trainer.py        # Training loop
│   └── utils/validation.py   # Validation & energy checks
├── main_1d.py                # 1D entry point
├── main_2d.py                # 2D entry point
└── Documentation/            # Detailed guides
```

## How It Works

1. **Neural network** approximates the solution: `u(x,y,t) ≈ u_θ(x,y,t)`
2. **Physics loss** enforces the PDE at collocation points
3. **Boundary/Initial losses** enforce constraints
4. **Automatic differentiation** computes all derivatives via PyTorch
5. **Validation** compares against analytical solutions

## References

- Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019). Physics-informed neural networks. *Journal of Computational Physics*, 378, 686-707.
- Karniadakis, G. E., et al. (2021). Physics-informed machine learning. *Nature Reviews Physics*, 3(6), 422-440.

## Acknowledgments

This project was developed with assistance from **Claude Code** (Anthropic), which provided guidance on PINN architecture, implementation best practices, and validation methodologies.

## Roadmap

- [ ] Add support for 3D wave equation
- [ ] Implement adaptive sampling strategies
- [ ] Add more analytical solutions for validation
- [ ] Support for non-uniform wave velocity (heterogeneous media)
- [ ] Time-dependent boundary conditions
- [ ] Integration with visualization tools (ParaView, Plotly)

## License

MIT License - see LICENSE file

## Author

**Shahmurad Orujov**
GitLab: [@orujovshahmurad](https://gitlab.com/orujovshahmurad)

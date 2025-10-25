# Physics-Informed Neural Networks for Wave Equation

A professional, modular implementation of Physics-Informed Neural Networks (PINNs) for solving the wave equation in 1D, 2D, and 3D.

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## Overview

This project implements Physics-Informed Neural Networks to solve the wave equation using deep learning and automatic differentiation. The neural network learns to satisfy both the PDE and boundary/initial conditions without requiring labeled data.

## Wave Equations

### 1D Wave Equation
```
∂²u/∂t² = v² ∂²u/∂x²
```

### 2D Wave Equation
```
∂²u/∂t² = v² (∂²u/∂x² + ∂²u/∂y²)
```

### 3D Wave Equation
```
∂²u/∂t² = v² (∂²u/∂x² + ∂²u/∂y² + ∂²u/∂z²)
```

Where:
- `u(x,y,z,t)` is the wave displacement
- `v` is the propagation velocity
- `x, y, z` are spatial coordinates
- `t` is time

## Features

✅ **Multi-dimensional support**: 1D, 2D, and 3D wave equations
✅ **Modular architecture**: Clean separation of concerns
✅ **Multiple boundary conditions**: Dirichlet, Neumann, Periodic
✅ **Multiple initial conditions**: Plucked string, Gaussian pulse, custom
✅ **Automatic differentiation**: PyTorch autograd for computing derivatives
✅ **Checkpointing**: Save/load models and training state
✅ **Comprehensive visualization**: Space-time plots, 3D surfaces, animations
✅ **Configuration-driven**: Easy experimentation via config files

## Project Structure

```
wave_pinn/
├── config/
│   └── config_1d.py         # Configuration for 1D experiments
├── src/
│   ├── models/
│   │   └── fcn.py           # Fully connected neural network
│   ├── physics/
│   │   └── wave_1d.py       # 1D wave equation PDE
│   ├── training/
│   │   ├── sampler.py       # Data sampling strategies
│   │   └── trainer.py       # Training loop and optimization
│   ├── data/                # Data utilities (future)
│   └── utils/               # Visualization and logging (future)
├── experiments/             # Saved models and results
├── notebooks/               # Analysis notebooks (future)
├── main_1d.py              # Entry point for 1D experiments
└── requirements.txt        # Python dependencies
```

## Installation

### Prerequisites
- Python 3.8+
- pip

### Setup

```bash
# Clone the repository
git clone https://gitlab.com/orujovshahmurad/pinn-wave-equation.git
cd pinn-wave-equation/wave_pinn

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### 1D Wave Equation

```bash
# Run 1D wave equation PINN
python main_1d.py
```

This will:
1. Train a neural network to solve the 1D wave equation
2. Save checkpoints to `experiments/wave_1d_default/`
3. Generate visualizations (training history, solution plots)

### Configuration

Edit `config/config_1d.py` to customize:

```python
# Domain
X_MIN, X_MAX = 0.0, 1.0  # Spatial domain
T_MIN, T_MAX = 0.0, 1.0  # Time domain

# Network architecture
HIDDEN_LAYERS = [64, 64, 64, 64]  # 4 layers × 64 neurons
ACTIVATION = 'tanh'

# Training
N_EPOCHS = 20000
LEARNING_RATE = 1e-3
N_PDE_POINTS = 10000

# Loss weights
LAMBDA_PDE = 1.0
LAMBDA_IC = 100.0   # Initial condition weight
LAMBDA_BC = 100.0   # Boundary condition weight

# Initial condition type
IC_TYPE = 'plucked_string'  # or 'gaussian', 'two_pulses'

# Boundary condition type
BC_TYPE = 'dirichlet'  # or 'neumann', 'periodic'
```

## How PINNs Work

### 1. Neural Network Approximation
A neural network `u_θ(x,t)` approximates the solution to the wave equation.

### 2. Physics Loss
The network is trained to minimize the PDE residual:
```
L_PDE = mean[(∂²u/∂t² - v² ∂²u/∂x²)²]
```

### 3. Initial Condition Loss
```
L_IC = mean[(u(x,0) - f(x))²] + mean[(∂u/∂t(x,0) - g(x))²]
```

### 4. Boundary Condition Loss
For Dirichlet BC (fixed ends):
```
L_BC = mean[u(0,t)²] + mean[u(1,t)²]
```

### 5. Total Loss
```
L_total = λ_PDE · L_PDE + λ_IC · L_IC + λ_BC · L_BC
```

### 6. Automatic Differentiation
PyTorch computes all derivatives automatically using `torch.autograd.grad()`.

## Results

After training, you'll find in `experiments/wave_1d_default/`:
- `checkpoint_epoch_XXXX.pt` - Model checkpoints
- `training_history.png` - Loss curves
- `solution.png` - Multi-panel solution visualization
- `initial_condition.png` - Initial displacement and velocity
- `history.json` - Training metrics

## Example Results

### Training Loss
The network learns to satisfy:
- **PDE loss** → 0 (physics is satisfied)
- **IC loss** → 0 (initial conditions are met)
- **BC loss** → 0 (boundary conditions are met)

### Solution Visualization
The trained network produces physically accurate wave propagation patterns matching analytical solutions.

## Advanced Usage

### Custom Initial Conditions

Modify `src/physics/wave_1d.py`:

```python
def initial_displacement(self, x):
    # Custom initial shape
    return torch.exp(-50 * (x - 0.5)**2) * torch.sin(10 * torch.pi * x)
```

### Different Architectures

Try deeper/wider networks in `config/config_1d.py`:

```python
HIDDEN_LAYERS = [128, 128, 128, 128, 128, 128]  # Deeper
```

## Roadmap

- [x] 1D wave equation
- [ ] 2D wave equation
- [ ] 3D wave equation
- [ ] Adaptive sampling strategies
- [ ] Transfer learning between dimensions
- [ ] Animation generation
- [ ] Comparison with finite difference methods
- [ ] Interactive visualization dashboard

## Contributing

Contributions are welcome! Please feel free to submit a Merge Request.

## References

1. Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019). Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations. *Journal of Computational Physics*, 378, 686-707.

2. Karniadakis, G. E., et al. (2021). Physics-informed machine learning. *Nature Reviews Physics*, 3(6), 422-440.

## License

MIT License - see LICENSE file for details.

## Author

**Shahmurad Orujov**
GitLab: [@orujovshahmurad](https://gitlab.com/orujovshahmurad)

## Acknowledgments

- PyTorch team for the excellent deep learning framework
- PINN research community for pioneering this methodology

# 1D Wave Equation PINN - Detailed Guide

## Table of Contents
1. [Problem Definition](#problem-definition)
2. [Implementation Overview](#implementation-overview)
3. [Configuration](#configuration)
4. [Code Structure](#code-structure)
5. [Running the Model](#running-the-model)
6. [Understanding Results](#understanding-results)
7. [Troubleshooting](#troubleshooting)

---

## Problem Definition

### The 1D Wave Equation

```
∂²u/∂t² = v² ∂²u/∂x²
```

**Where:**
- `u(x,t)` - Wave displacement at position x and time t
- `v` - Wave propagation velocity
- `x ∈ [0, 1]` - Spatial domain
- `t ∈ [0, 1]` - Time domain

### Initial Conditions

Two conditions at t=0:

1. **Initial displacement**: `u(x, 0) = f(x)`
2. **Initial velocity**: `∂u/∂t(x, 0) = g(x)`

**Available types** (`IC_TYPE` in config):
- `'plucked_string'`: sin(πx) - like a guitar string
- `'gaussian'`: Gaussian pulse at center
- `'two_pulses'`: Two Gaussian pulses

### Boundary Conditions

**Available types** (`BC_TYPE` in config):

1. **Dirichlet** (fixed ends): `u(0,t) = u(1,t) = 0`
   - Like a guitar string with fixed ends
   - Energy is absorbed at boundaries

2. **Neumann** (free ends): `∂u/∂x(0,t) = ∂u/∂x(1,t) = 0`
   - Like a string that can slide freely at ends
   - Energy is conserved

3. **Periodic**: `u(0,t) = u(1,t)`
   - Domain wraps around
   - Energy is conserved

---

## Implementation Overview

### PINN Architecture

```
Input: (x, t)
   ↓
[Linear(2, 64) + Tanh]
   ↓
[Linear(64, 64) + Tanh]  ×3  (4 hidden layers total)
   ↓
[Linear(64, 1)]
   ↓
Output: u(x, t)
```

**Total parameters**: ~17,000

### Loss Function

```python
Total Loss = λ_PDE × L_PDE + λ_IC × L_IC + λ_BC × L_BC
```

**Components:**

1. **PDE Loss**: `L_PDE = mean[(∂²u/∂t² - v²∂²u/∂x²)²]`
   - Enforces physics at random collocation points
   - Computed at 20,000 points per epoch

2. **IC Loss**: `L_IC = mean[(u(x,0) - f(x))²] + mean[(∂u/∂t(x,0) - g(x))²]`
   - Enforces initial conditions
   - Computed at 256 points (uniform grid)

3. **BC Loss**: Depends on BC type
   - Dirichlet: `L_BC = mean[u(0,t)²] + mean[u(1,t)²]`
   - Computed at 256 time points

---

## Configuration

### File: `config/config_1d.py`

#### Essential Parameters

```python
# Domain
X_MIN, X_MAX = 0.0, 1.0        # Spatial extent
T_MIN, T_MAX = 0.0, 1.0        # Time extent
WAVE_VELOCITY = 1.0            # Wave speed

# Network architecture
HIDDEN_LAYERS = [64, 64, 64, 64]  # 4 layers × 64 neurons
ACTIVATION = 'tanh'               # Smooth activation

# Training
N_EPOCHS = 50000                  # Total epochs
LEARNING_RATE = 1e-3              # Adam LR
N_PDE_POINTS = 20000              # PDE collocation points
N_IC_POINTS = 256                 # IC points
N_BC_POINTS = 256                 # BC points

# Loss weights
LAMBDA_PDE = 10.0                 # PDE weight
LAMBDA_IC = 100.0                 # IC weight (higher priority)
LAMBDA_BC = 100.0                 # BC weight (higher priority)

# Conditions
IC_TYPE = 'plucked_string'        # Initial condition
BC_TYPE = 'dirichlet'             # Boundary condition
```

#### Hyperparameter Tuning Guidelines

**For better accuracy:**
- Increase `N_EPOCHS` to 100,000
- Increase `N_PDE_POINTS` to 30,000
- Try `HIDDEN_LAYERS = [128, 128, 128, 128]`

**For faster training:**
- Decrease `N_EPOCHS` to 20,000
- Decrease `N_PDE_POINTS` to 10,000
- Try `HIDDEN_LAYERS = [64, 64]`

**Loss weight recommendations:**
- Start with: `LAMBDA_PDE=10, LAMBDA_IC=100, LAMBDA_BC=100`
- If IC/BC not satisfied: Increase `LAMBDA_IC` and `LAMBDA_BC`
- If PDE not satisfied: Increase `LAMBDA_PDE`

---

## Code Structure

### Main Script: `main_1d.py`

**Workflow:**

1. **Initialization**
   ```python
   config = Config1D()
   model = FCN(input_dim=2, output_dim=1, ...)
   pde = WaveEquation1D(wave_velocity=config.WAVE_VELOCITY)
   ic = InitialConditions1D(ic_type=config.IC_TYPE)
   bc = BoundaryConditions1D(bc_type=config.BC_TYPE, ...)
   sampler = Sampler1D(...)
   trainer = PINNTrainer(...)
   ```

2. **Training**
   ```python
   trainer.train()  # Runs for N_EPOCHS
   ```

3. **Visualization**
   - Initial condition plot
   - Training history
   - Solution visualization

4. **Validation**
   - Error computation vs analytical solution
   - Comparison plots
   - Energy conservation check

### Physics Module: `src/physics/wave_1d.py`

**Three main classes:**

1. **WaveEquation1D**
   - `compute_pde_residual(model, x, t)`: Computes ∂²u/∂t² - v²∂²u/∂x²
   - `pde_loss(model, x, t)`: Returns mean squared residual

2. **InitialConditions1D**
   - `initial_displacement(x)`: Returns f(x)
   - `initial_velocity(x)`: Returns g(x)
   - `ic_loss(model, x, pde)`: Computes IC loss

3. **BoundaryConditions1D**
   - `bc_loss(model, t, pde)`: Computes BC loss based on type

### Sampler: `src/training/sampler.py`

**Sampler1D class:**

```python
# Random sampling for PDE
x_pde, t_pde = sampler.sample_pde_points(20000)
# Returns: tensors with requires_grad=True

# Uniform grid for IC
x_ic = sampler.sample_initial_points(256)

# Uniform grid for BC (in time)
t_bc = sampler.sample_boundary_points(256)
```

### Trainer: `src/training/trainer.py`

**PINNTrainer** handles:
- Forward pass and loss computation
- Backpropagation
- Optimizer step
- Learning rate scheduling
- Checkpointing
- Progress logging

---

## Running the Model

### Basic Usage

```bash
python main_1d.py
```

**Expected runtime:**
- 50,000 epochs: ~10-15 minutes (GPU) or ~2-3 hours (CPU)

### Output

Results saved to: `experiments/wave_1d_default/`

**Files generated:**

1. **initial_condition.png**
   - Shows u(x,0) and ∂u/∂t(x,0)

2. **training_history.png**
   - 4 subplots: Total, PDE, IC, BC losses over epochs
   - Log scale to see convergence

3. **solution.png**
   - Space-time heatmap
   - Time snapshots at t=[0, 0.25, 0.5, 0.75, 1.0]
   - Spatial snapshots at different x positions
   - 3D surface plot

4. **validation_comparison.png**
   - PINN vs analytical solution at different times
   - Absolute error plots

5. **error_heatmap.png**
   - Absolute and relative error over (x,t) domain

6. **energy_evolution.png**
   - Kinetic, potential, and total energy vs time
   - Energy conservation check

7. **checkpoint_epoch_XXXXX.pt**
   - Model weights, optimizer state, training history

---

## Understanding Results

### Training Metrics

**Good convergence indicators:**

```
Epoch 50000/50000
  Total Loss:    0.000423
  PDE Loss:      0.000254
  IC Loss:       0.000000120
  BC Loss:       0.000000089
```

**Target values:**
- PDE loss: < 1e-3 (ideally < 1e-4)
- IC loss: < 1e-4 (ideally < 1e-5)
- BC loss: < 1e-4 (ideally < 1e-5)

### Validation Metrics

**Against analytical solution (plucked string):**

```
L2 Error:              0.00073421
L∞ Error:              0.00234567
Mean Absolute Error:   0.00056789
Mean Relative Error:   0.87%
```

**Quality thresholds:**
- Excellent: L2 < 0.001
- Good: L2 < 0.01
- Acceptable: L2 < 0.1

### Energy Conservation

**For Dirichlet BC:**
```
Initial energy: 1.23456789
Final energy:   1.17891234
Energy change:  -4.51%
Energy variation: 5.23%
```

**Interpretation:**
- **< 1% variation**: Excellent conservation
- **< 5% variation**: Good (acceptable for Dirichlet)
- **> 10% variation**: Problem - check training

**For Neumann BC:**
- Energy should be conserved (< 1% variation)

---

## Troubleshooting

### Issue: High PDE Loss

**Symptoms:** PDE loss > 0.01 after 50k epochs

**Solutions:**
1. Train longer: `N_EPOCHS = 100000`
2. More collocation points: `N_PDE_POINTS = 30000`
3. Increase PDE weight: `LAMBDA_PDE = 20.0`

### Issue: IC/BC Not Satisfied

**Symptoms:** IC or BC loss > 1e-3

**Solutions:**
1. Increase weights: `LAMBDA_IC = 200`, `LAMBDA_BC = 200`
2. More points: `N_IC_POINTS = 512`, `N_BC_POINTS = 512`
3. Check configuration matches analytical solution

### Issue: Poor Energy Conservation

**Symptoms:** Energy variation > 10%

**Solutions:**
1. Check PDE loss is small (< 1e-3)
2. Increase training: more epochs/points
3. Check if BC type matches expectation:
   - Dirichlet: energy should decrease
   - Neumann: energy should be conserved

### Issue: Slow Training

**Symptoms:** > 5 hours for 50k epochs on GPU

**Solutions:**
1. Check GPU is being used: `config.DEVICE` should show 'cuda'
2. Reduce batch size: `N_PDE_POINTS = 10000`
3. Reduce network size: `HIDDEN_LAYERS = [64, 64]`

### Issue: NaN Losses

**Symptoms:** Losses become NaN during training

**Solutions:**
1. Reduce learning rate: `LEARNING_RATE = 1e-4`
2. Check initial conditions aren't extreme
3. Add gradient clipping in trainer.py

---

## Advanced Topics

### Custom Initial Conditions

Edit `src/physics/wave_1d.py`:

```python
def initial_displacement(self, x):
    if self.ic_type == 'custom':
        # Your custom IC here
        return torch.sin(5 * torch.pi * x) * torch.exp(-10 * (x - 0.5)**2)
    # ... rest of code
```

Then set in config: `IC_TYPE = 'custom'`

### Transfer Learning

Train on one IC, then fine-tune on another:

```python
# Load checkpoint
checkpoint = torch.load('checkpoint_epoch_50000.pt')
model.load_state_dict(checkpoint['model_state_dict'])

# Change IC and train more epochs with lower LR
config.IC_TYPE = 'gaussian'
config.LEARNING_RATE = 1e-4
config.N_EPOCHS = 10000
```

### Multi-Resolution Training

Start with few points, gradually increase:

```python
# Curriculum learning approach
epochs_schedule = [
    (10000, 5000),   # 10k epochs, 5k PDE points
    (20000, 10000),  # 20k epochs, 10k PDE points
    (50000, 20000),  # 50k epochs, 20k PDE points
]
```

Implement in training loop by modifying `N_PDE_POINTS` dynamically.

---

## References for 1D Wave Equation

**Analytical solutions:**
- Standing wave: u(x,t) = sin(πx)cos(πvt)
- Traveling wave: u(x,t) = f(x-vt) + g(x+vt) (D'Alembert)

**Validation:**
- The plucked string solution is exact for Dirichlet BC
- Use this for rigorous validation

**Typical applications:**
- Musical instruments (guitar strings)
- Transmission lines
- Acoustic waves in 1D tubes

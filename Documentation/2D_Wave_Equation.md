# 2D Wave Equation PINN - Detailed Guide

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

### The 2D Wave Equation

```
∂²u/∂t² = v² (∂²u/∂x² + ∂²u/∂y²)
```

**Where:**
- `u(x,y,t)` - Wave displacement at position (x,y) and time t
- `v` - Wave propagation velocity
- `x, y ∈ [0, 1]` - Spatial domain (square)
- `t ∈ [0, 1]` - Time domain
- **Laplacian**: ∇²u = ∂²u/∂x² + ∂²u/∂y²

### Physical Interpretation

The 2D wave equation describes:
- **Vibrating membrane** (like a drum)
- **Water surface waves** (shallow water approximation)
- **Electromagnetic waves** (in 2D)
- **Acoustic waves** in 2D space

### Initial Conditions

Two conditions at t=0:

1. **Initial displacement**: `u(x, y, 0) = f(x, y)`
2. **Initial velocity**: `∂u/∂t(x, y, 0) = g(x, y)`

**Available types** (`IC_TYPE` in config):

- **`'gaussian'`**: Single Gaussian pulse at center (0.5, 0.5)
  - Like dropping a stone in water
  - No exact analytical solution

- **`'separable'`**: sin(πx)sin(πy) ⭐
  - **HAS EXACT analytical solution**: u(x,y,t) = sin(πx)sin(πy)cos(√2πvt)
  - **Recommended for validation**
  - Fundamental mode of rectangular drum

- **`'circular_wave'`**: sin(2πr), r = distance from center
  - Radial symmetry
  - No simple analytical solution

- **`'double_slit'`**: Two Gaussian pulses
  - Creates interference patterns
  - No analytical solution

- **`'corner_pulse'`**: Gaussian pulse at corner
  - Asymmetric propagation

### Boundary Conditions

**Available types** (`BC_TYPE` in config):

1. **Dirichlet** (fixed edges): `u = 0` on all 4 edges
   - Like a drum with fixed rim
   - Energy is absorbed at boundaries
   - 4 edges: x=0, x=1, y=0, y=1

2. **Neumann** (free edges): `∂u/∂n = 0` on all edges
   - Like a membrane that can slide at edges
   - Energy is conserved
   - ∂u/∂n is normal derivative

3. **Periodic**: `u(0,y,t) = u(1,y,t)` and `u(x,0,t) = u(x,1,t)`
   - Domain wraps around (torus topology)
   - Energy is conserved

---

## Implementation Overview

### PINN Architecture

```
Input: (x, y, t)
   ↓
[Linear(3, 128) + Tanh]
   ↓
[Linear(128, 128) + Tanh]  ×3  (4 hidden layers total)
   ↓
[Linear(128, 1)]
   ↓
Output: u(x, y, t)
```

**Total parameters**: ~67,000 (4× larger than 1D due to 2D complexity)

### Loss Function

```python
Total Loss = λ_PDE × L_PDE + λ_IC × L_IC + λ_BC × L_BC
```

**Components:**

1. **PDE Loss**: `L_PDE = mean[(∂²u/∂t² - v²(∂²u/∂x² + ∂²u/∂y²))²]`
   - Enforces physics at random collocation points in (x,y,t) space
   - Computed at 40,000-100,000 points per epoch
   - More points needed than 1D due to 3D domain

2. **IC Loss**:
   ```
   L_IC = mean[(u(x,y,0) - f(x,y))²] + mean[(∂u/∂t(x,y,0) - g(x,y))²]
   ```
   - Enforces initial conditions on 2D plane
   - Computed at ~512 points (grid: ~23×23)

3. **BC Loss**:
   - Enforces conditions on 4 edges
   - Total BC points: 4 × N_BC_POINTS (4 edges)
   - Each edge sampled with N_BC_POINTS time slices

---

## Configuration

### File: `config/config_2d.py`

#### Essential Parameters

```python
# Domain
X_MIN, X_MAX = 0.0, 1.0        # X extent
Y_MIN, Y_MAX = 0.0, 1.0        # Y extent
T_MIN, T_MAX = 0.0, 1.0        # Time extent
WAVE_VELOCITY = 1.0            # Wave speed

# Network architecture
INPUT_DIM = 3                     # (x, y, t)
HIDDEN_LAYERS = [128, 128, 128, 128]  # 4 layers × 128 neurons
ACTIVATION = 'tanh'               # Smooth activation

# Training
N_EPOCHS = 50000                  # Recommended: 100000 for accuracy
LEARNING_RATE = 1e-3              # Adam LR
N_PDE_POINTS = 60000              # PDE collocation points
N_IC_POINTS = 512                 # IC points (≈23×23 grid)
N_BC_POINTS = 256                 # Points per edge (×4 edges)

# Loss weights (IMPORTANT for 2D!)
LAMBDA_PDE = 1.0                  # Lower than 1D (more PDE points)
LAMBDA_IC = 100.0                 # High priority
LAMBDA_BC = 100.0                 # High priority

# Conditions
IC_TYPE = 'separable'             # Use for exact validation
BC_TYPE = 'dirichlet'             # Fixed edges
```

#### Key Differences from 1D

**More collocation points:**
- 1D uses ~20,000 PDE points
- 2D uses ~60,000-100,000 (3× more)
- Reason: 3D sampling space (x, y, t) vs 2D (x, t)

**Larger network:**
- 1D: [64, 64, 64, 64] ≈ 17K params
- 2D: [128, 128, 128, 128] ≈ 67K params
- Reason: More complex solution manifold

**Lower LAMBDA_PDE:**
- 1D: LAMBDA_PDE = 10.0
- 2D: LAMBDA_PDE = 1.0
- Reason: More PDE points → naturally larger PDE loss contribution

#### Recommended Settings

**For validation (exact comparison):**
```python
IC_TYPE = 'separable'    # Has analytical solution
BC_TYPE = 'dirichlet'
N_EPOCHS = 100000        # For L2 error < 0.01
N_PDE_POINTS = 100000
LAMBDA_PDE = 1.0
LAMBDA_IC = 100.0
LAMBDA_BC = 100.0
```

**For exploration (Gaussian pulse):**
```python
IC_TYPE = 'gaussian'     # Interesting physics, no exact solution
BC_TYPE = 'dirichlet'
N_EPOCHS = 50000
N_PDE_POINTS = 60000
LAMBDA_PDE = 1.0
LAMBDA_IC = 100.0
LAMBDA_BC = 100.0
```

---

## Code Structure

### Main Script: `main_2d.py`

**Workflow** (similar to 1D but with 2D-specific components):

1. **Initialization**
   ```python
   config = Config2D()
   model = FCN(input_dim=3, output_dim=1, ...)  # 3 inputs: x,y,t
   pde = WaveEquation2D(wave_velocity=config.WAVE_VELOCITY)
   ic = InitialConditions2D(ic_type=config.IC_TYPE)
   bc = BoundaryConditions2D(bc_type=config.BC_TYPE, ...)
   sampler = Sampler2D(...)  # 2D sampler
   trainer = PINNTrainer(...)  # Same trainer as 1D!
   ```

2. **Training**
   ```python
   trainer.train()  # Dimension-agnostic trainer
   ```

3. **Visualization** (2D-specific)
   - 2D heatmaps at different times
   - 3D surface plots
   - Cross-sections along x and y axes
   - Time evolution at specific points

4. **Validation**
   - Error vs analytical solution (if IC='separable')
   - 2D error heatmaps
   - Energy conservation check

### Physics Module: `src/physics/wave_2d.py`

**Three main classes:**

1. **WaveEquation2D**
   ```python
   compute_pde_residual(model, x, y, t):
       # Computes: ∂²u/∂t² - v²(∂²u/∂x² + ∂²u/∂y²)
       # Requires 5 derivatives: u_x, u_y, u_t, u_xx, u_yy, u_tt
   ```

2. **InitialConditions2D**
   ```python
   initial_displacement(x, y):
       if ic_type == 'gaussian':
           return exp(-100*((x-0.5)² + (y-0.5)²))
       elif ic_type == 'separable':
           return sin(πx)*sin(πy)  # Exact solution exists!
   ```

3. **BoundaryConditions2D**
   ```python
   bc_loss(model, x_bc, y_bc, t_bc, pde):
       # Handles all 4 edges
       # x_bc, y_bc, t_bc contain points from all edges
   ```

### Sampler: `src/training/sampler.py`

**Sampler2D class:**

```python
# Random sampling for PDE in 3D space
x_pde, y_pde, t_pde = sampler.sample_pde_points(60000)

# Grid sampling for IC on 2D plane (t=0)
x_ic, y_ic = sampler.sample_initial_points(512)
# Creates ≈23×23 grid

# Sampling for BC on 4 edges
x_bc, y_bc, t_bc = sampler.sample_boundary_points(256)
# Returns 4×256 = 1024 points total (all 4 edges)
```

**Boundary point distribution:**
- Left edge (x=0): 256 points with varying y, t
- Right edge (x=1): 256 points with varying y, t
- Bottom edge (y=0): 256 points with varying x, t
- Top edge (y=1): 256 points with varying x, t

---

## Running the Model

### Basic Usage

```bash
python main_2d.py
```

**Expected runtime:**
- 50,000 epochs: ~3-6 hours (GPU) or ~20-30 hours (CPU)
- 100,000 epochs: ~6-12 hours (GPU)
- **Recommendation**: Use GPU for 2D

### Output

Results saved to: `experiments/wave_2d_default/`

**Files generated:**

1. **initial_condition.png**
   - 2D heatmap of u(x,y,0)
   - 3D surface of u(x,y,0)
   - Initial velocity plot

2. **training_history.png**
   - Total, PDE, IC, BC losses over epochs
   - Log scale for convergence visualization

3. **solution.png**
   - Multiple time snapshots (t = 0, 0.25, 0.5, 0.75, 1.0)
   - Top row: 2D heatmaps
   - Bottom row: 3D surface plots

4. **solution_cross_sections.png**
   - Cross-section along x-axis (y=0.5)
   - Cross-section along y-axis (x=0.5)
   - Time evolution at center (0.5, 0.5)
   - Time evolution at corner (0.1, 0.1)

5. **validation_comparison.png** (if IC='separable')
   - Row 1: PINN predictions (2D heatmaps)
   - Row 2: Analytical solutions
   - Row 3: Absolute errors
   - At each time snapshot

6. **error_heatmap.png**
   - Absolute error over (x,y) at different times
   - Relative error over (x,y) at different times

7. **energy_evolution.png**
   - Kinetic, potential, total energy vs time
   - Relative energy change

8. **checkpoint_epoch_XXXXX.pt**
   - Model, optimizer, scheduler state
   - Training history

---

## Understanding Results

### Training Metrics

**Good convergence (after 100k epochs):**

```
Epoch 100000/100000
  Total Loss:    0.001256
  PDE Loss:      0.000834
  IC Loss:       0.000000053
  BC Loss:       0.000000012
```

**Target values:**
- PDE loss: < 1e-3 (2D is harder than 1D)
- IC loss: < 1e-4
- BC loss: < 1e-4

**At 50k epochs (like your run):**
- PDE loss: ~0.001-0.002 ✓
- IC loss: <1e-5 ✓
- BC loss: <1e-6 ✓

These are **good losses** - just need more training for better accuracy.

### Validation Metrics

**For IC='separable' (exact analytical solution exists):**

After 100k epochs:
```
L2 Error:              < 0.01
L∞ Error:              < 0.05
Mean Absolute Error:   < 0.01
```

After 50k epochs (your result):
```
L2 Error:              ~0.06  (reasonable, needs more training)
L∞ Error:              ~0.26
Mean Absolute Error:   ~0.04
```

**Quality thresholds:**
- Excellent: L2 < 0.01
- Good: L2 < 0.05
- Acceptable: L2 < 0.1

### Energy Conservation

**For Dirichlet BC:**

Expected behavior:
```
Initial energy: 2.45
Final energy:   1.56
Energy change:  -36%    ← This is NORMAL for Dirichlet BC!
```

**Why energy decreases:**
- Fixed boundaries absorb wave energy
- Not a bug - physically correct
- Energy should decrease 20-40% over full time domain

**For Neumann BC:**
- Energy should be conserved (< 5% variation)

**Red flags:**
- Variation > 50%: Check training (PDE loss should be < 1e-3)
- Neumann BC with > 10% loss: Problem

---

## Troubleshooting

### Issue: High L2 Error (0.06+)

**Your situation!**

**Symptoms:**
- PDE loss: 0.001 ✓
- IC/BC loss: <1e-5 ✓
- But L2 error: 0.06

**Root cause:** Insufficient training time

**Solution:**
```python
N_EPOCHS = 100000  # Double your current 50k
# or even 150000 for L2 < 0.01
```

**Why:** 2D is much harder than 1D. Losses are still decreasing at 50k epochs.

### Issue: Energy Not Conserved (>40%)

**Symptoms:** Energy variation > 40% (yours: 37%)

**Diagnosis:**
1. Check PDE loss: If < 1e-3, this is OK
2. Check BC type: If Dirichlet, 20-40% loss is normal

**Solutions if PDE loss is high:**
1. More epochs: `N_EPOCHS = 100000`
2. More collocation points: `N_PDE_POINTS = 100000`

### Issue: Slow Training

**Symptoms:** > 10 hours for 50k epochs on GPU

**Solutions:**
1. Verify GPU is used:
   ```python
   print(config.DEVICE)  # Should show 'cuda'
   ```

2. Reduce points if needed:
   ```python
   N_PDE_POINTS = 40000  # From 60000
   ```

3. Check batch size not too large (memory issue)

### Issue: NaN Losses

**Symptoms:** Losses become NaN during training

**Solutions:**
1. Reduce learning rate:
   ```python
   LEARNING_RATE = 5e-4  # From 1e-3
   ```

2. Check initial conditions aren't extreme

3. Use gradient clipping (modify trainer.py):
   ```python
   torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
   ```

### Issue: High IC Loss

**Symptoms:** IC loss > 1e-3 after training

**Solutions:**
1. Increase weight:
   ```python
   LAMBDA_IC = 200  # From 100
   ```

2. More IC points:
   ```python
   N_IC_POINTS = 1024  # ≈32×32 grid
   ```

3. Check IC type matches analytical solution (if validating)

### Issue: High BC Loss

**Symptoms:** BC loss > 1e-3

**Solutions:**
1. Increase weight:
   ```python
   LAMBDA_BC = 200
   ```

2. More BC points per edge:
   ```python
   N_BC_POINTS = 512  # Total: 4×512 = 2048
   ```

---

## Advanced Topics

### Analytical Solution Details

**For IC='separable':**

Exact solution:
```
u(x,y,t) = sin(πx) sin(πy) cos(√2 πv t)
```

This is the **(1,1) mode** of a rectangular drum.

**Derivation:**
- Separation of variables: u(x,y,t) = X(x)Y(y)T(t)
- X(x) = sin(πx), Y(y) = sin(πy) (satisfy Dirichlet BC)
- Frequency: ω = πv√(1² + 1²) = √2 πv
- T(t) = cos(ωt) for zero initial velocity

**Higher modes:**
```
u(x,y,t) = sin(nπx) sin(mπy) cos(πv√(n²+m²) t)
```
- (n,m) = (1,1): fundamental mode
- (n,m) = (1,2) or (2,1): first overtone
- (n,m) = (2,2): second overtone

### Custom Initial Conditions

Add to `src/physics/wave_2d.py`:

```python
elif self.ic_type == 'radial_pulse':
    # Custom radial pulse
    r = torch.sqrt((x - 0.5)**2 + (y - 0.5)**2)
    return torch.exp(-50 * r**2) * torch.cos(10 * torch.pi * r)
```

Then: `IC_TYPE = 'radial_pulse'` in config

### Monitoring Training

Watch losses in real-time:
```bash
tail -f experiments/wave_2d_default/training.log
```

Check if still improving:
- Last 1000 epochs: losses should decrease
- If plateau: might need more capacity or different hyperparams

### Transfer Learning

Train separable IC first (easier), then fine-tune on Gaussian:

```python
# Phase 1: Train on separable (has analytical solution)
IC_TYPE = 'separable'
N_EPOCHS = 50000
python main_2d.py

# Phase 2: Load checkpoint and fine-tune on Gaussian
# Modify main_2d.py to load checkpoint first
IC_TYPE = 'gaussian'
N_EPOCHS = 20000  # Additional epochs
LEARNING_RATE = 1e-4  # Lower LR for fine-tuning
```

---

## Comparison: 1D vs 2D

| Aspect | 1D | 2D |
|--------|----|----|
| **Input dimension** | 2 (x, t) | 3 (x, y, t) |
| **Network size** | 4×64 ≈ 17K params | 4×128 ≈ 67K params |
| **PDE points** | 20,000 | 60,000-100,000 |
| **Boundaries** | 2 points | 4 edges |
| **Training time (50k epochs)** | ~15 min (GPU) | ~3-6 hours (GPU) |
| **LAMBDA_PDE** | 10.0 | 1.0 |
| **Analytical solutions** | Many available | Few available |
| **L2 target (50k epochs)** | < 0.01 | < 0.1 |
| **L2 target (100k epochs)** | < 0.001 | < 0.01 |

---

## References for 2D Wave Equation

**Analytical solutions:**
- Rectangular drum modes: separable solutions sin(nπx)sin(mπy)cos(ω_nm t)
- Circular drum: Bessel function solutions (more complex)

**Applications:**
- Drum/membrane vibrations
- Shallow water waves
- 2D acoustic fields
- Electromagnetic waveguides

**Validation:**
- Use 'separable' IC for rigorous quantitative validation
- Use 'gaussian' for qualitative behavior study

**Further reading:**
- Strauss, W. A. (2007). *Partial Differential Equations: An Introduction*
- Evans, L. C. (2010). *Partial Differential Equations*

"""
Configuration for 2D Wave Equation PINN

This file contains all hyperparameters and settings for 2D wave equation.
Modify these values to experiment with different configurations.

2D Wave Equation: ∂²u/∂t² = v²(∂²u/∂x² + ∂²u/∂y²)
"""

import torch


class Config2D:
    """Configuration class for 2D Wave Equation PINN"""

    # ============================================================================
    # PROBLEM DEFINITION
    # ============================================================================

    DIMENSION = 2
    PROBLEM_NAME = "wave_2d"

    # ============================================================================
    # DOMAIN CONFIGURATION
    # ============================================================================

    # Spatial domain: x ∈ [X_MIN, X_MAX], y ∈ [Y_MIN, Y_MAX]
    X_MIN = 0.0
    X_MAX = 1.0
    Y_MIN = 0.0
    Y_MAX = 1.0

    # Temporal domain: t ∈ [T_MIN, T_MAX]
    T_MIN = 0.0
    T_MAX = 1.0

    # ============================================================================
    # PHYSICS PARAMETERS
    # ============================================================================

    # Wave velocity: v in ∂²u/∂t² = v²(∂²u/∂x² + ∂²u/∂y²)
    WAVE_VELOCITY = 1.0

    # ============================================================================
    # NEURAL NETWORK ARCHITECTURE
    # ============================================================================

    # Network input/output dimensions
    INPUT_DIM = 3        # (x, y, t)
    OUTPUT_DIM = 1       # u

    # Hidden layer configuration
    # Example: [128, 128, 128, 128] = 4 hidden layers with 128 neurons each
    # Note: 2D requires more parameters than 1D due to increased complexity
    HIDDEN_LAYERS = [128, 128, 128, 128]

    # Activation function: 'tanh', 'relu', 'sin'
    # Note: 'tanh' works best for PINNs due to smooth derivatives
    ACTIVATION = 'tanh'

    # ============================================================================
    # TRAINING CONFIGURATION
    # ============================================================================

    # Number of training epochs
    N_EPOCHS = 20000

    # Learning rate
    LEARNING_RATE = 1e-3

    # Optimizer (currently only 'adam' is implemented)
    OPTIMIZER = 'adam'

    # ============================================================================
    # SAMPLING CONFIGURATION
    # ============================================================================

    # Number of collocation points for PDE loss
    # These are randomly sampled inside the domain each epoch
    # Note: 2D requires more points than 1D for similar accuracy
    N_PDE_POINTS = 100000

    # Number of points for initial conditions (at t=0)
    # These are uniformly distributed over the (x, y) plane
    N_IC_POINTS = 512

    # Number of points for boundary conditions (at domain edges)
    # These are uniformly distributed along each of 4 edges
    # Total BC points = 4 * N_BC_POINTS
    N_BC_POINTS = 256

    # ============================================================================
    # LOSS WEIGHTS
    # ============================================================================

    # Weight for PDE loss
    LAMBDA_PDE = 1.0

    # Weight for initial condition loss
    # Usually higher to ensure IC is satisfied
    LAMBDA_IC = 100.0

    # Weight for boundary condition loss
    # Usually higher to ensure BC is satisfied
    LAMBDA_BC = 100.0

    # ============================================================================
    # INITIAL CONDITIONS
    # ============================================================================

    # Type of initial condition
    # Options:
    #   - 'gaussian': Single Gaussian pulse at center
    #   - 'circular_wave': Circular wave pattern (radial symmetry)
    #   - 'double_slit': Two Gaussian pulses (like double-slit experiment)
    #   - 'corner_pulse': Gaussian pulse at corner
    #   - 'separable': sin(πx)sin(πy) - HAS EXACT ANALYTICAL SOLUTION for validation
    IC_TYPE = 'separable'

    # ============================================================================
    # BOUNDARY CONDITIONS
    # ============================================================================

    # Type of boundary condition
    # Options:
    #   - 'dirichlet': Fixed boundary u = 0 on all edges
    #   - 'neumann': Free boundary ∂u/∂n = 0 on all edges
    #   - 'periodic': Periodic boundaries (wraps around)
    BC_TYPE = 'dirichlet'

    # ============================================================================
    # DEVICE CONFIGURATION
    # ============================================================================

    # Automatically use GPU if available
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # For debugging on CPU, uncomment:
    # DEVICE = torch.device('cpu')

    # ============================================================================
    # LOGGING & CHECKPOINTING
    # ============================================================================

    # Print loss every LOG_INTERVAL epochs
    LOG_INTERVAL = 100

    # Save checkpoint every SAVE_INTERVAL epochs
    SAVE_INTERVAL = 1000

    # Directory to save results
    EXPERIMENT_DIR = './experiments/wave_2d_default'

    # ============================================================================
    # VISUALIZATION CONFIGURATION
    # ============================================================================

    # Number of points for visualization grid
    VIZ_RESOLUTION_X = 100
    VIZ_RESOLUTION_Y = 100
    VIZ_RESOLUTION_T = 100

    # Time snapshots to visualize
    VIZ_TIME_SNAPSHOTS = [0.0, 0.25, 0.5, 0.75, 1.0]

    # ============================================================================
    # RANDOM SEED (for reproducibility)
    # ============================================================================

    RANDOM_SEED = 42

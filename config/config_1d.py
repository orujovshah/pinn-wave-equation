"""
Configuration for 1D Wave Equation PINN

This file contains all hyperparameters and settings.
Modify these values to experiment with different configurations.
"""

import torch


class Config1D:
    """Configuration class for 1D Wave Equation PINN"""

    # ============================================================================
    # PROBLEM DEFINITION
    # ============================================================================

    DIMENSION = 1
    PROBLEM_NAME = "wave_1d"

    # ============================================================================
    # DOMAIN CONFIGURATION
    # ============================================================================

    # Spatial domain: x ∈ [X_MIN, X_MAX]
    X_MIN = 0.0
    X_MAX = 1.0

    # Temporal domain: t ∈ [T_MIN, T_MAX]
    T_MIN = 0.0
    T_MAX = 1.0

    # ============================================================================
    # PHYSICS PARAMETERS
    # ============================================================================

    # Wave velocity: v in ∂²u/∂t² = v² ∂²u/∂x²
    WAVE_VELOCITY = 1.0

    # ============================================================================
    # NEURAL NETWORK ARCHITECTURE
    # ============================================================================

    # Network input/output dimensions
    INPUT_DIM = 2        # (x, t)
    OUTPUT_DIM = 1       # u

    # Hidden layer configuration
    # Example: [64, 64, 64, 64] = 4 hidden layers with 64 neurons each
    HIDDEN_LAYERS = [64, 64, 64, 64]

    # Activation function: 'tanh', 'relu', 'sin'
    # Note: 'tanh' works best for PINNs due to smooth derivatives
    ACTIVATION = 'tanh'

    # ============================================================================
    # TRAINING CONFIGURATION
    # ============================================================================

    # Number of training epochs
    N_EPOCHS = 50000

    # Learning rate
    LEARNING_RATE = 1e-3

    # Optimizer (currently only 'adam' is implemented)
    OPTIMIZER = 'adam'

    # ============================================================================
    # SAMPLING CONFIGURATION
    # ============================================================================

    # Number of collocation points for PDE loss
    # These are randomly sampled inside the domain each epoch
    N_PDE_POINTS = 20000

    # Number of points for initial conditions (at t=0)
    # These are uniformly distributed along x-axis
    N_IC_POINTS = 256

    # Number of points for boundary conditions (at x=0 and x=1)
    # These are uniformly distributed along t-axis
    N_BC_POINTS = 256

    # ============================================================================
    # LOSS WEIGHTS
    # ============================================================================

    # Weight for PDE loss
    LAMBDA_PDE = 10.0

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
    #   - 'plucked_string': sin(π*x) - like a guitar string
    #   - 'gaussian': Gaussian pulse at center
    #   - 'two_pulses': Two Gaussian pulses
    IC_TYPE = 'plucked_string'

    # ============================================================================
    # BOUNDARY CONDITIONS
    # ============================================================================

    # Type of boundary condition
    # Options:
    #   - 'dirichlet': Fixed ends u(0,t) = u(1,t) = 0
    #   - 'neumann': Free ends ∂u/∂x(0,t) = ∂u/∂x(1,t) = 0
    #   - 'periodic': Periodic u(0,t) = u(1,t)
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
    EXPERIMENT_DIR = './experiments/wave_1d_default'

    # ============================================================================
    # VISUALIZATION CONFIGURATION (for later)
    # ============================================================================

    # Number of points for visualization
    VIZ_RESOLUTION_X = 200
    VIZ_RESOLUTION_T = 200

    # Time snapshots to visualize
    VIZ_TIME_SNAPSHOTS = [0.0, 0.25, 0.5, 0.75, 1.0]

    # ============================================================================
    # RANDOM SEED (for reproducibility)
    # ============================================================================

    RANDOM_SEED = 42
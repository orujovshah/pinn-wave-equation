"""
  Main script for 1D Wave Equation PINN

  Usage:
      python main_1d.py
  """

import torch
import numpy as np
import matplotlib.pyplot as plt
import os
import sys

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

# Import configuration
from config.config_1d import Config1D

# Create config instance
config = Config1D()

# Import components
from src.models.fcn import FCN
from src.physics.wave_1d import WaveEquation1D, InitialConditions1D, BoundaryConditions1D
from src.training.sampler import Sampler1D
from src.training.trainer import PINNTrainer
from src.utils.validation import (
        AnalyticalSolution1D,
        compute_errors,
        plot_comparison,
        plot_error_heatmap,
        check_energy_conservation,
        plot_energy_evolution
    )

def set_seed(seed):
    """
    Set random seeds for reproducibility

    Args:
        seed: Random seed value
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def print_config():
    """Print configuration summary"""
    print("\n" + "=" * 70)
    print("1D WAVE EQUATION PINN - CONFIGURATION")
    print("=" * 70)
    print(f"Domain:           x ∈ [{config.X_MIN}, {config.X_MAX}], t ∈ [{config.T_MIN}, {config.T_MAX}]")
    print(f"Wave velocity:    v = {config.WAVE_VELOCITY}")
    print(f"Initial condition: {config.IC_TYPE}")
    print(f"Boundary condition: {config.BC_TYPE}")
    print("-" * 70)
    print(f"Network:          {config.INPUT_DIM} → {config.HIDDEN_LAYERS} → {config.OUTPUT_DIM}")
    print(f"Activation:       {config.ACTIVATION}")
    # Parameter count will be printed during initialization
    print("-" * 70)
    print(f"Epochs:           {config.N_EPOCHS}")
    print(f"Learning rate:    {config.LEARNING_RATE}")
    print(f"PDE points:       {config.N_PDE_POINTS}")
    print(f"IC points:        {config.N_IC_POINTS}")
    print(f"BC points:        {config.N_BC_POINTS}")
    print("-" * 70)
    print(f"Loss weights:     PDE={config.LAMBDA_PDE}, IC={config.LAMBDA_IC}, BC={config.LAMBDA_BC}")
    print(f"Device:           {config.DEVICE}")
    print(f"Experiment dir:   {config.EXPERIMENT_DIR}")
    print("=" * 70 + "\n")


def count_parameters(model):
    """Count total trainable parameters in model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def initialize_components():
    """
    Initialize all PINN components

    Returns:
        model, pde, ic, bc, sampler, trainer
    """
    print("Initializing components...")

    # Neural network
    model = FCN(
        input_dim=config.INPUT_DIM,
        output_dim=config.OUTPUT_DIM,
        hidden_layers=config.HIDDEN_LAYERS,
        activation=config.ACTIVATION
    )
    print(f"✓ Model created: {count_parameters(model):,} parameters")

    # Physics
    pde = WaveEquation1D(wave_velocity=config.WAVE_VELOCITY)
    print(f"✓ PDE initialized: 1D wave equation with v={config.WAVE_VELOCITY}")

    # Initial conditions
    ic = InitialConditions1D(ic_type=config.IC_TYPE)
    print(f"✓ Initial conditions: {config.IC_TYPE}")

    # Boundary conditions
    bc = BoundaryConditions1D(
        bc_type=config.BC_TYPE,
        x_min=config.X_MIN,
        x_max=config.X_MAX
    )
    print(f"✓ Boundary conditions: {config.BC_TYPE}")

    # Sampler
    sampler = Sampler1D(
        x_min=config.X_MIN,
        x_max=config.X_MAX,
        t_min=config.T_MIN,
        t_max=config.T_MAX,
        device=config.DEVICE
    )
    print(f"✓ Sampler initialized")

    # Trainer
    trainer = PINNTrainer(
        model=model,
        pde=pde,
        ic=ic,
        bc=bc,
        sampler=sampler,
        config=config
    )
    print(f"✓ Trainer initialized\n")

    return model, pde, ic, bc, sampler, trainer


def plot_initial_condition(ic, save_path):
    """
    Plot the initial condition

    Args:
        ic: InitialConditions1D instance
        save_path: Where to save the plot
    """
    x = torch.linspace(config.X_MIN, config.X_MAX, 200).reshape(-1, 1)
    u0 = ic.initial_displacement(x).detach().numpy()
    v0 = ic.initial_velocity(x).detach().numpy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(x.numpy(), u0, 'b-', linewidth=2)
    ax1.set_xlabel('x')
    ax1.set_ylabel('u(x, 0)')
    ax1.set_title('Initial Displacement')
    ax1.grid(True, alpha=0.3)

    ax2.plot(x.numpy(), v0, 'r-', linewidth=2)
    ax2.set_xlabel('x')
    ax2.set_ylabel('∂u/∂t(x, 0)')
    ax2.set_title('Initial Velocity')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Initial condition plot saved to: {save_path}")
    plt.close()


def plot_training_history(history, save_path):
    """
    Plot training loss curves

    Args:
        history: Dictionary with loss history
        save_path: Where to save the plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Total loss
    axes[0, 0].plot(history['total_loss'], 'k-', linewidth=1.5)
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Total Loss')
    axes[0, 0].set_title('Total Loss')
    axes[0, 0].set_yscale('log')
    axes[0, 0].grid(True, alpha=0.3)

    # PDE loss
    axes[0, 1].plot(history['pde_loss'], 'b-', linewidth=1.5)
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('PDE Loss')
    axes[0, 1].set_title('PDE Loss (Physics Residual)')
    axes[0, 1].set_yscale('log')
    axes[0, 1].grid(True, alpha=0.3)

    # IC loss
    axes[1, 0].plot(history['ic_loss'], 'g-', linewidth=1.5)
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('IC Loss')
    axes[1, 0].set_title('Initial Condition Loss')
    axes[1, 0].set_yscale('log')
    axes[1, 0].grid(True, alpha=0.3)

    # BC loss
    axes[1, 1].plot(history['bc_loss'], 'r-', linewidth=1.5)
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('BC Loss')
    axes[1, 1].set_title('Boundary Condition Loss')
    axes[1, 1].set_yscale('log')
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Training history plot saved to: {save_path}")
    plt.close()


def visualize_solution(model, save_path):
    """
    Visualize the learned solution

    Args:
        model: Trained neural network
        save_path: Where to save the plot
    """
    model.eval()

    # Create grid
    x = torch.linspace(config.X_MIN, config.X_MAX, config.VIZ_RESOLUTION_X)
    t = torch.linspace(config.T_MIN, config.T_MAX, config.VIZ_RESOLUTION_T)
    X, T = torch.meshgrid(x, t, indexing='ij')

    # Flatten for model input
    x_flat = X.flatten().reshape(-1, 1)
    t_flat = T.flatten().reshape(-1, 1)

    # Predict
    with torch.no_grad():
        u_flat = model(x_flat, t_flat)

    # Reshape to grid
    U = u_flat.reshape(config.VIZ_RESOLUTION_X, config.VIZ_RESOLUTION_T).numpy()

    # Create figure
    fig = plt.figure(figsize=(16, 10))

    # 1. Space-time heatmap
    ax1 = plt.subplot(2, 3, (1, 4))
    im = ax1.contourf(T.numpy(), X.numpy(), U, levels=50, cmap='RdBu_r')
    ax1.set_xlabel('Time (t)', fontsize=12)
    ax1.set_ylabel('Space (x)', fontsize=12)
    ax1.set_title('Solution u(x, t) - Space-Time View', fontsize=14, fontweight='bold')
    plt.colorbar(im, ax=ax1, label='u(x, t)')

    # 2. Time snapshots
    ax2 = plt.subplot(2, 3, 2)
    for t_snap in config.VIZ_TIME_SNAPSHOTS:
        t_idx = int(t_snap * (config.VIZ_RESOLUTION_T - 1))
        ax2.plot(x.numpy(), U[:, t_idx], label=f't={t_snap:.2f}', linewidth=2)
    ax2.set_xlabel('Space (x)', fontsize=12)
    ax2.set_ylabel('u(x, t)', fontsize=12)
    ax2.set_title('Solution at Different Times', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 3. Spatial snapshots
    ax3 = plt.subplot(2, 3, 3)
    x_positions = [0.25, 0.5, 0.75]
    for x_pos in x_positions:
        x_idx = int(x_pos * (config.VIZ_RESOLUTION_X - 1))
        ax3.plot(t.numpy(), U[x_idx, :], label=f'x={x_pos:.2f}', linewidth=2)
    ax3.set_xlabel('Time (t)', fontsize=12)
    ax3.set_ylabel('u(x, t)', fontsize=12)
    ax3.set_title('Time Evolution at Different Positions', fontsize=14, fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # 4. 3D surface plot
    ax4 = plt.subplot(2, 3, (5, 6), projection='3d')
    surf = ax4.plot_surface(T.numpy(), X.numpy(), U, cmap='viridis', alpha=0.8)
    ax4.set_xlabel('Time (t)', fontsize=10)
    ax4.set_ylabel('Space (x)', fontsize=10)
    ax4.set_zlabel('u(x, t)', fontsize=10)
    ax4.set_title('3D Surface Plot', fontsize=14, fontweight='bold')
    plt.colorbar(surf, ax=ax4, shrink=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Solution visualization saved to: {save_path}")
    plt.close()

    model.train()


def main():
    """Main training pipeline"""

    # Set random seed for reproducibility
    set_seed(config.RANDOM_SEED)

    # Print configuration
    print_config()

    # Initialize components
    model, pde, ic, bc, sampler, trainer = initialize_components()

    # Create experiment directory
    os.makedirs(config.EXPERIMENT_DIR, exist_ok=True)

    # Plot initial condition
    plot_initial_condition(
        ic,
        os.path.join(config.EXPERIMENT_DIR, 'initial_condition.png')
    )

    # Train the model
    print("\nStarting training...\n")
    trainer.train()

    # Plot training history
    print("\nGenerating training history plots...")
    plot_training_history(
        trainer.history,
        os.path.join(config.EXPERIMENT_DIR, 'training_history.png')
    )

    # Visualize solution
    print("\nGenerating solution visualization...")
    visualize_solution(
        model,
        os.path.join(config.EXPERIMENT_DIR, 'solution.png')
    )

    print("\n" + "=" * 70)
    print("TRAINING COMPLETE!")
    print("=" * 70)
    print(f"All results saved to: {config.EXPERIMENT_DIR}")
    print(f"  - Model checkpoint: checkpoint_epoch_{config.N_EPOCHS}.pt")
    print(f"  - Training history: training_history.png")
    print(f"  - Solution: solution.png")
    print(f"  - Initial condition: initial_condition.png")
    print("=" * 70 + "\n")
    print("\n" + "=" * 70)
    print("VALIDATING SOLUTION")
    print("=" * 70)

    # Create analytical solution
    analytical = AnalyticalSolution1D(wave_velocity=config.WAVE_VELOCITY)

    # Compute errors
    errors = compute_errors(
        model,
        analytical.plucked_string,
        config.X_MIN, config.X_MAX,
        config.T_MIN, config.T_MAX
    )

    print("\nError Metrics:")
    print(f"  L2 Error:              {errors['L2_error']:.8f}")
    print(f"  L∞ Error:              {errors['L_inf_error']:.8f}")
    print(f"  Mean Absolute Error:   {errors['mean_absolute_error']:.8f}")
    print(f"  Mean Relative Error:   {errors['mean_relative_error']:.4%}")
    print(f"  Max Relative Error:    {errors['max_relative_error']:.4%}")

    # Expected: L2 error < 0.01 for good solution
    if errors['L2_error'] < 0.01:
        print("\n✅ Solution is ACCURATE!")
    else:
        print("\n⚠️  Solution may need more training or tuning")

    # Plot comparison
    plot_comparison(
        model,
        analytical.plucked_string,
        os.path.join(config.EXPERIMENT_DIR, 'validation_comparison.png'),
        config.X_MIN, config.X_MAX,
        config.T_MIN, config.T_MAX,
        config.VIZ_TIME_SNAPSHOTS
    )

    # Plot error heatmap
    plot_error_heatmap(
        model,
        analytical.plucked_string,
        os.path.join(config.EXPERIMENT_DIR, 'error_heatmap.png'),
        config.X_MIN, config.X_MAX,
        config.T_MIN, config.T_MAX
    )

    # Energy conservation check
    energies = check_energy_conservation(
        model,
        dimension=1,
        x_min=config.X_MIN,
        x_max=config.X_MAX,
        t_min=config.T_MIN,
        t_max=config.T_MAX,
        wave_velocity=config.WAVE_VELOCITY,
        n_time_points=10
    )

    # Plot energy evolution
    plot_energy_evolution(
        energies,
        os.path.join(config.EXPERIMENT_DIR, 'energy_evolution.png')
    )

    print("=" * 70)

if __name__ == "__main__":
    main()
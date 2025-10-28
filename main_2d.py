"""
Main script for 2D Wave Equation PINN

Usage:
    python main_2d.py
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os
import sys

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

# Import configuration
from config.config_2d import Config2D

# Create config instance
config = Config2D()

# Import components
from src.models.fcn import FCN
from src.physics.wave_2d import WaveEquation2D, InitialConditions2D, BoundaryConditions2D
from src.training.sampler import Sampler2D
from src.training.trainer import PINNTrainer
from src.utils.validation import (
    AnalyticalSolution2D,
    compute_errors_2d,
    plot_comparison_2d,
    plot_error_heatmap_2d,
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
    print("2D WAVE EQUATION PINN - CONFIGURATION")
    print("=" * 70)
    print(f"Domain:           x ∈ [{config.X_MIN}, {config.X_MAX}], y ∈ [{config.Y_MIN}, {config.Y_MAX}], t ∈ [{config.T_MIN}, {config.T_MAX}]")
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
    print(f"BC points:        {config.N_BC_POINTS} per edge (total: {4 * config.N_BC_POINTS})")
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
    pde = WaveEquation2D(wave_velocity=config.WAVE_VELOCITY)
    print(f"✓ PDE initialized: 2D wave equation with v={config.WAVE_VELOCITY}")

    # Initial conditions
    ic = InitialConditions2D(ic_type=config.IC_TYPE)
    print(f"✓ Initial conditions: {config.IC_TYPE}")

    # Boundary conditions
    bc = BoundaryConditions2D(
        bc_type=config.BC_TYPE,
        x_min=config.X_MIN,
        x_max=config.X_MAX,
        y_min=config.Y_MIN,
        y_max=config.Y_MAX
    )
    print(f"✓ Boundary conditions: {config.BC_TYPE}")

    # Sampler
    sampler = Sampler2D(
        x_min=config.X_MIN,
        x_max=config.X_MAX,
        y_min=config.Y_MIN,
        y_max=config.Y_MAX,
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
    Plot the initial condition in 2D

    Args:
        ic: InitialConditions2D instance
        save_path: Where to save the plot
    """
    # Create 2D grid
    x = torch.linspace(config.X_MIN, config.X_MAX, 100)
    y = torch.linspace(config.Y_MIN, config.Y_MAX, 100)
    X, Y = torch.meshgrid(x, y, indexing='ij')

    # Flatten for evaluation
    x_flat = X.flatten().reshape(-1, 1)
    y_flat = Y.flatten().reshape(-1, 1)

    # Get initial displacement and velocity
    u0 = ic.initial_displacement(x_flat, y_flat).detach().numpy().reshape(100, 100)
    v0 = ic.initial_velocity(x_flat, y_flat).detach().numpy().reshape(100, 100)

    # Create figure
    fig = plt.figure(figsize=(16, 6))

    # 1. Initial displacement - 2D heatmap
    ax1 = plt.subplot(1, 3, 1)
    im1 = ax1.contourf(X.numpy(), Y.numpy(), u0, levels=50, cmap='RdBu_r')
    ax1.set_xlabel('x')
    ax1.set_ylabel('y')
    ax1.set_title('Initial Displacement u(x, y, 0)', fontweight='bold')
    ax1.set_aspect('equal')
    plt.colorbar(im1, ax=ax1)

    # 2. Initial displacement - 3D surface
    ax2 = plt.subplot(1, 3, 2, projection='3d')
    surf = ax2.plot_surface(X.numpy(), Y.numpy(), u0, cmap='viridis', alpha=0.8)
    ax2.set_xlabel('x')
    ax2.set_ylabel('y')
    ax2.set_zlabel('u(x, y, 0)')
    ax2.set_title('Initial Displacement (3D)', fontweight='bold')
    plt.colorbar(surf, ax=ax2, shrink=0.5)

    # 3. Initial velocity
    ax3 = plt.subplot(1, 3, 3)
    im3 = ax3.contourf(X.numpy(), Y.numpy(), v0, levels=50, cmap='RdBu_r')
    ax3.set_xlabel('x')
    ax3.set_ylabel('y')
    ax3.set_title('Initial Velocity ∂u/∂t(x, y, 0)', fontweight='bold')
    ax3.set_aspect('equal')
    plt.colorbar(im3, ax=ax3)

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
    Visualize the learned 2D wave solution

    Args:
        model: Trained neural network
        save_path: Where to save the plot
    """
    model.eval()

    # Create spatial grid
    x = torch.linspace(config.X_MIN, config.X_MAX, config.VIZ_RESOLUTION_X)
    y = torch.linspace(config.Y_MIN, config.Y_MAX, config.VIZ_RESOLUTION_Y)
    X, Y = torch.meshgrid(x, y, indexing='ij')

    # Get snapshots at different times
    n_snapshots = len(config.VIZ_TIME_SNAPSHOTS)

    # Create figure for time snapshots (2D heatmaps)
    fig1, axes1 = plt.subplots(2, n_snapshots, figsize=(4*n_snapshots, 8))
    if n_snapshots == 1:
        axes1 = axes1.reshape(-1, 1)

    for idx, t_val in enumerate(config.VIZ_TIME_SNAPSHOTS):
        # Flatten grid
        x_flat = X.flatten().reshape(-1, 1)
        y_flat = Y.flatten().reshape(-1, 1)
        t_flat = torch.full_like(x_flat, t_val)

        # Predict
        with torch.no_grad():
            u_flat = model(x_flat, y_flat, t_flat)

        # Reshape to grid
        U = u_flat.reshape(config.VIZ_RESOLUTION_X, config.VIZ_RESOLUTION_Y).numpy()

        # 2D heatmap
        im1 = axes1[0, idx].contourf(X.numpy(), Y.numpy(), U, levels=50, cmap='RdBu_r')
        axes1[0, idx].set_xlabel('x')
        axes1[0, idx].set_ylabel('y')
        axes1[0, idx].set_title(f't = {t_val:.2f}', fontweight='bold')
        axes1[0, idx].set_aspect('equal')
        plt.colorbar(im1, ax=axes1[0, idx])

        # 3D surface (in second row)
        ax_3d = plt.subplot(2, n_snapshots, n_snapshots + idx + 1, projection='3d')
        surf = ax_3d.plot_surface(X.numpy(), Y.numpy(), U, cmap='viridis', alpha=0.8)
        ax_3d.set_xlabel('x')
        ax_3d.set_ylabel('y')
        ax_3d.set_zlabel('u(x, y, t)')
        ax_3d.set_title(f't = {t_val:.2f}', fontweight='bold')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Solution visualization saved to: {save_path}")
    plt.close()

    # Create figure for cross-sections
    fig2, axes2 = plt.subplots(2, 2, figsize=(14, 10))

    # Cross-section along x-axis (at y=0.5)
    y_cross = 0.5
    x_line = torch.linspace(config.X_MIN, config.X_MAX, 200).reshape(-1, 1)
    y_line = torch.full_like(x_line, y_cross)

    for t_val in config.VIZ_TIME_SNAPSHOTS:
        t_line = torch.full_like(x_line, t_val)
        with torch.no_grad():
            u_line = model(x_line, y_line, t_line)
        axes2[0, 0].plot(x_line.numpy(), u_line.numpy(), label=f't={t_val:.2f}', linewidth=2)

    axes2[0, 0].set_xlabel('x')
    axes2[0, 0].set_ylabel(f'u(x, {y_cross}, t)')
    axes2[0, 0].set_title(f'Cross-section along x-axis (y={y_cross})', fontweight='bold')
    axes2[0, 0].legend()
    axes2[0, 0].grid(True, alpha=0.3)

    # Cross-section along y-axis (at x=0.5)
    x_cross = 0.5
    y_line = torch.linspace(config.Y_MIN, config.Y_MAX, 200).reshape(-1, 1)
    x_line = torch.full_like(y_line, x_cross)

    for t_val in config.VIZ_TIME_SNAPSHOTS:
        t_line = torch.full_like(y_line, t_val)
        with torch.no_grad():
            u_line = model(x_line, y_line, t_line)
        axes2[0, 1].plot(y_line.numpy(), u_line.numpy(), label=f't={t_val:.2f}', linewidth=2)

    axes2[0, 1].set_xlabel('y')
    axes2[0, 1].set_ylabel(f'u({x_cross}, y, t)')
    axes2[0, 1].set_title(f'Cross-section along y-axis (x={x_cross})', fontweight='bold')
    axes2[0, 1].legend()
    axes2[0, 1].grid(True, alpha=0.3)

    # Time evolution at center point
    x_center = torch.tensor([[0.5]])
    y_center = torch.tensor([[0.5]])
    t_evolution = torch.linspace(config.T_MIN, config.T_MAX, 200).reshape(-1, 1)
    x_evolution = torch.full_like(t_evolution, 0.5)
    y_evolution = torch.full_like(t_evolution, 0.5)

    with torch.no_grad():
        u_evolution = model(x_evolution, y_evolution, t_evolution)

    axes2[1, 0].plot(t_evolution.numpy(), u_evolution.numpy(), 'b-', linewidth=2)
    axes2[1, 0].set_xlabel('Time (t)')
    axes2[1, 0].set_ylabel('u(0.5, 0.5, t)')
    axes2[1, 0].set_title('Time Evolution at Center (0.5, 0.5)', fontweight='bold')
    axes2[1, 0].grid(True, alpha=0.3)

    # Time evolution at corner
    x_corner = torch.full_like(t_evolution, 0.1)
    y_corner = torch.full_like(t_evolution, 0.1)

    with torch.no_grad():
        u_corner = model(x_corner, y_corner, t_evolution)

    axes2[1, 1].plot(t_evolution.numpy(), u_corner.numpy(), 'r-', linewidth=2)
    axes2[1, 1].set_xlabel('Time (t)')
    axes2[1, 1].set_ylabel('u(0.1, 0.1, t)')
    axes2[1, 1].set_title('Time Evolution at Corner (0.1, 0.1)', fontweight='bold')
    axes2[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    cross_section_path = save_path.replace('.png', '_cross_sections.png')
    plt.savefig(cross_section_path, dpi=150, bbox_inches='tight')
    print(f"Cross-section plots saved to: {cross_section_path}")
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
    print(f"  - Cross-sections: solution_cross_sections.png")
    print(f"  - Initial condition: initial_condition.png")
    print("=" * 70 + "\n")

    # Validation section
    validate_solution(model)


def validate_solution(model):
    """
    Validate the trained model against analytical solutions

    Note: This validation works best when the initial condition matches
    the analytical solution. The separable solution requires:
    IC: u(x,y,0) = sin(πx)sin(πy)
    """
    print("\n" + "=" * 70)
    print("VALIDATING SOLUTION")
    print("=" * 70)

    # Check if IC matches a known analytical solution
    analytical = AnalyticalSolution2D(wave_velocity=config.WAVE_VELOCITY)

    # Determine which analytical solution to use based on IC type
    if config.IC_TYPE == 'separable':
        print("\n✓ Using EXACT separable analytical solution for validation.")
        print("  IC matches: u(x,y,0) = sin(πx)sin(πy)")
        analytical_fn = analytical.separable_solution
        note = "✓ EXACT analytical comparison"
        is_exact = True
    elif config.IC_TYPE == 'gaussian':
        print("\nNote: Gaussian IC doesn't have exact analytical solution.")
        print("Using approximate radial solution for qualitative comparison.")
        analytical_fn = analytical.radial_approximation
        note = "⚠️  This is an APPROXIMATE comparison (no exact solution exists)"
        is_exact = False
    else:
        print("\nNote: No matching analytical solution for this IC type.")
        print("Using separable solution for rough comparison only.")
        analytical_fn = analytical.separable_solution
        note = "⚠️  IC doesn't match analytical solution - errors will be large"
        is_exact = False

    print(note)

    # Compute errors (use lower resolution for 3D grid to save memory)
    print("\nComputing error metrics (this may take a moment)...")
    errors = compute_errors_2d(
        model,
        analytical_fn,
        config.X_MIN, config.X_MAX,
        config.Y_MIN, config.Y_MAX,
        config.T_MIN, config.T_MAX,
        n_points=30  # Lower resolution for 3D grid (30x30x30 = 27,000 points)
    )

    print("\nError Metrics:")
    print(f"  L2 Error:              {errors['L2_error']:.8f}")
    print(f"  L∞ Error:              {errors['L_inf_error']:.8f}")
    print(f"  Mean Absolute Error:   {errors['mean_absolute_error']:.8f}")
    print(f"  Mean Relative Error:   {errors['mean_relative_error']:.4%}")
    print(f"  Max Relative Error:    {errors['max_relative_error']:.4%}")

    # Interpretation
    if not is_exact:
        print("\n⚠️  Note: These errors are NOT against the true solution.")
        print("   The 'analytical' solution used is approximate or doesn't match IC.")
        print("   To validate properly:")
        print("   1. Set IC_TYPE = 'separable' in config_2d.py")
        print("   2. Re-run training and validation")
        print("\n   For now, check these instead:")
        print("   - Training losses (should be < 1e-3 for PDE, < 1e-4 for IC/BC)")
        print("   - Visual inspection of solution.png")
        print("   - Physical behavior (wave propagation, reflections)")
    else:
        if errors['L2_error'] < 0.01:
            print("\n✅ Solution is ACCURATE! (L2 error < 0.01)")
            print("   The PINN successfully learned the 2D wave equation.")
        elif errors['L2_error'] < 0.1:
            print("\n⚠️  Solution is reasonable but could be improved")
            print("   Suggestions:")
            print("   - Increase N_EPOCHS (currently: {})".format(config.N_EPOCHS))
            print("   - Increase N_PDE_POINTS (currently: {})".format(config.N_PDE_POINTS))
            print("   - Try different loss weights")
        else:
            print("\n❌ Solution needs improvement (L2 error = {:.4f})".format(errors['L2_error']))
            print("   Suggestions:")
            print("   - Increase N_EPOCHS significantly (try 50000+)")
            print("   - Increase N_PDE_POINTS (try 60000+)")
            print("   - Check if losses are still decreasing")
            print("   - Adjust LAMBDA weights (PDE, IC, BC)")
            print("   - Try larger network (more layers or neurons)")

    # Plot comparison
    print("\nGenerating validation comparison plots...")
    plot_comparison_2d(
        model,
        analytical_fn,
        os.path.join(config.EXPERIMENT_DIR, 'validation_comparison.png'),
        config.X_MIN, config.X_MAX,
        config.Y_MIN, config.Y_MAX,
        config.T_MIN, config.T_MAX,
        config.VIZ_TIME_SNAPSHOTS
    )

    # Plot error heatmaps
    print("Generating error heatmaps...")
    plot_error_heatmap_2d(
        model,
        analytical_fn,
        os.path.join(config.EXPERIMENT_DIR, 'error_heatmap.png'),
        config.X_MIN, config.X_MAX,
        config.Y_MIN, config.Y_MAX,
        config.T_MIN, config.T_MAX,
        time_snapshots=[0.0, 0.5, 1.0]
    )

    # Energy conservation check
    print("\nChecking energy conservation...")
    energies = check_energy_conservation(
        model,
        dimension=2,
        x_min=config.X_MIN,
        x_max=config.X_MAX,
        y_min=config.Y_MIN,
        y_max=config.Y_MAX,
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

    print("\n" + "=" * 70)
    print("VALIDATION COMPLETE!")
    print("=" * 70)
    print(f"Validation results saved to: {config.EXPERIMENT_DIR}")
    print(f"  - Comparison: validation_comparison.png")
    print(f"  - Error heatmaps: error_heatmap.png")
    print(f"  - Energy evolution: energy_evolution.png")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()

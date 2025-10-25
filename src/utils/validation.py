"""
  Validation utilities for comparing PINN solutions with analytical solutions
  """

import torch
import numpy as np
import matplotlib.pyplot as plt


class AnalyticalSolution1D:
    """
    Analytical solutions for 1D wave equation
    """

    def __init__(self, wave_velocity=1.0):
        self.v = wave_velocity

    def plucked_string(self, x, t):
        """
        Analytical solution for plucked string:
        - IC: u(x,0) = sin(πx)
        - IV: ∂u/∂t(x,0) = 0
        - BC: u(0,t) = u(1,t) = 0

        Solution: u(x,t) = sin(πx) cos(πvt)
        """
        return np.sin(np.pi * x) * np.cos(np.pi * self.v * t)

    def traveling_wave(self, x, t):
        """
        Analytical solution for traveling wave:
        - IC: u(x,0) = exp(-100(x-0.5)²)
        - IV: ∂u/∂t(x,0) = 0

        Solution: u(x,t) = 0.5[f(x-vt) + f(x+vt)]
        """

        # D'Alembert's formula
        def f(z):
            return np.exp(-100 * (z - 0.5) ** 2)

        return 0.5 * (f(x - self.v * t) + f(x + self.v * t))


def compute_errors(model, analytical_solution_fn, x_min=0.0, x_max=1.0,
                   t_min=0.0, t_max=1.0, n_points=100):
    """
    Compute error metrics between PINN and analytical solution

    Args:
        model: Trained PINN model
        analytical_solution_fn: Function that computes analytical solution
        x_min, x_max: Spatial domain
        t_min, t_max: Time domain
        n_points: Number of test points

    Returns:
        Dictionary with error metrics
    """
    model.eval()

    # Create test grid
    x = np.linspace(x_min, x_max, n_points)
    t = np.linspace(t_min, t_max, n_points)
    X, T = np.meshgrid(x, t)

    # Flatten
    x_flat = torch.tensor(X.flatten(), dtype=torch.float32).reshape(-1, 1)
    t_flat = torch.tensor(T.flatten(), dtype=torch.float32).reshape(-1, 1)

    # PINN prediction
    with torch.no_grad():
        u_pred = model(x_flat, t_flat).numpy()

    # Analytical solution
    u_true = analytical_solution_fn(X.flatten(), T.flatten())

    # Compute errors
    absolute_error = np.abs(u_pred.flatten() - u_true)

    # Better relative error: only compute where |u_true| > threshold
    threshold = 1e-3  # Only compute relative error where signal is significant
    significant_mask = np.abs(u_true) > threshold

    if np.any(significant_mask):
        relative_error_significant = absolute_error[significant_mask] / np.abs(u_true[significant_mask])
        mean_rel_err = np.mean(relative_error_significant)
        max_rel_err = np.max(relative_error_significant)
    else:
        mean_rel_err = 0.0
        max_rel_err = 0.0

    errors = {
        'L2_error': np.sqrt(np.mean(absolute_error ** 2)),
        'L_inf_error': np.max(absolute_error),
        'mean_absolute_error': np.mean(absolute_error),
        'mean_relative_error': mean_rel_err,
        'max_relative_error': max_rel_err,
    }

    model.train()
    return errors


def plot_comparison(model, analytical_solution_fn, save_path,
                    x_min=0.0, x_max=1.0, t_min=0.0, t_max=1.0,
                    time_snapshots=[0.0, 0.25, 0.5, 0.75, 1.0]):
    """
    Plot PINN vs analytical solution comparison
    """
    model.eval()

    fig, axes = plt.subplots(2, len(time_snapshots), figsize=(20, 8))

    x = np.linspace(x_min, x_max, 200)

    for i, t_snap in enumerate(time_snapshots):
        # PINN prediction
        x_torch = torch.tensor(x, dtype=torch.float32).reshape(-1, 1)
        t_torch = torch.full_like(x_torch, t_snap)

        with torch.no_grad():
            u_pred = model(x_torch, t_torch).numpy().flatten()

        # Analytical solution
        u_true = analytical_solution_fn(x, np.full_like(x, t_snap))

        # Plot PINN
        axes[0, i].plot(x, u_pred, 'b-', linewidth=2, label='PINN')
        axes[0, i].plot(x, u_true, 'r--', linewidth=2, label='Analytical')
        axes[0, i].set_title(f't = {t_snap:.2f}', fontsize=12, fontweight='bold')
        axes[0, i].set_xlabel('x')
        axes[0, i].set_ylabel('u(x,t)')
        axes[0, i].legend()
        axes[0, i].grid(True, alpha=0.3)

        # Plot error
        error = np.abs(u_pred - u_true)
        axes[1, i].plot(x, error, 'g-', linewidth=2)
        axes[1, i].set_title(f'Absolute Error (max={np.max(error):.6f})', fontsize=10)
        axes[1, i].set_xlabel('x')
        axes[1, i].set_ylabel('|u_PINN - u_true|')
        axes[1, i].grid(True, alpha=0.3)
        axes[1, i].set_yscale('log')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Comparison plot saved to: {save_path}")
    plt.close()

    model.train()


def plot_error_heatmap(model, analytical_solution_fn, save_path,
                       x_min=0.0, x_max=1.0, t_min=0.0, t_max=1.0,
                       resolution=200):
    """
    Plot 2D heatmap of error over space-time domain
    """
    model.eval()

    # Create grid
    x = np.linspace(x_min, x_max, resolution)
    t = np.linspace(t_min, t_max, resolution)
    X, T = np.meshgrid(x, t)

    # Flatten
    x_flat = torch.tensor(X.flatten(), dtype=torch.float32).reshape(-1, 1)
    t_flat = torch.tensor(T.flatten(), dtype=torch.float32).reshape(-1, 1)

    # PINN prediction
    with torch.no_grad():
        u_pred = model(x_flat, t_flat).numpy().flatten()

    # Analytical solution
    u_true = analytical_solution_fn(X.flatten(), T.flatten())

    # Compute error
    error = np.abs(u_pred - u_true).reshape(resolution, resolution)

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Error heatmap
    im1 = ax1.contourf(X, T, error, levels=50, cmap='hot')
    ax1.set_xlabel('Space (x)', fontsize=12)
    ax1.set_ylabel('Time (t)', fontsize=12)
    ax1.set_title('Absolute Error: |u_PINN - u_analytical|', fontsize=14, fontweight='bold')
    plt.colorbar(im1, ax=ax1)

    # Relative error
    relative_error = error / (np.abs(u_true.reshape(resolution, resolution)) + 1e-8)
    im2 = ax2.contourf(X, T, relative_error, levels=50, cmap='hot')
    ax2.set_xlabel('Space (x)', fontsize=12)
    ax2.set_ylabel('Time (t)', fontsize=12)
    ax2.set_title('Relative Error', fontsize=14, fontweight='bold')
    plt.colorbar(im2, ax=ax2)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Error heatmap saved to: {save_path}")
    plt.close()

    model.train()
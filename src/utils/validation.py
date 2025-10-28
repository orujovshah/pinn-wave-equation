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


class AnalyticalSolution2D:
    """
    Analytical solutions for 2D wave equation

    Note: Analytical solutions for 2D wave equation are more limited than 1D.
    Most realistic scenarios don't have closed-form solutions.
    """

    def __init__(self, wave_velocity=1.0):
        self.v = wave_velocity

    def separable_solution(self, x, y, t):
        """
        Separable solution for 2D wave equation with Dirichlet BC:
        - IC: u(x,y,0) = sin(πx)sin(πy)
        - IV: ∂u/∂t(x,y,0) = 0
        - BC: u = 0 on all boundaries

        Solution: u(x,y,t) = sin(πx)sin(πy)cos(√2πvt)

        This is the fundamental mode of a rectangular drum with fixed edges.
        """
        # Frequency for (1,1) mode: ω = πv√(n² + m²) where n=m=1
        omega = np.pi * self.v * np.sqrt(2)
        return np.sin(np.pi * x) * np.sin(np.pi * y) * np.cos(omega * t)

    def higher_mode_solution(self, x, y, t, n=1, m=2):
        """
        Higher mode solution for rectangular drum:
        - IC: u(x,y,0) = sin(nπx)sin(mπy)
        - IV: ∂u/∂t(x,y,0) = 0
        - BC: u = 0 on all boundaries

        Solution: u(x,y,t) = sin(nπx)sin(mπy)cos(πv√(n²+m²)t)

        Args:
            n, m: Mode numbers (positive integers)
                  (n,m) = (1,1): fundamental mode
                  (n,m) = (1,2) or (2,1): first overtone
                  (n,m) = (2,2): second overtone
        """
        omega = np.pi * self.v * np.sqrt(n**2 + m**2)
        return np.sin(n * np.pi * x) * np.sin(m * np.pi * y) * np.cos(omega * t)

    def radial_approximation(self, x, y, t):
        """
        Approximate solution for Gaussian initial condition (radial symmetry)

        For small amplitude Gaussian pulse: u(x,y,0) = exp(-100[(x-0.5)² + (y-0.5)²])
        This doesn't have a closed-form solution, but we can approximate it
        using the method of images or numerical integration.

        For now, this returns a simplified approximation that captures
        the spreading behavior.

        Note: This is an APPROXIMATION, not an exact analytical solution.
        """
        # Distance from center
        r = np.sqrt((x - 0.5)**2 + (y - 0.5)**2)

        # Approximate spreading with time (simplified model)
        # Real solution would require Bessel functions and is much more complex
        sigma_0 = 0.1  # Initial width
        sigma_t = sigma_0 + self.v * t  # Spreading rate (simplified)

        # Amplitude decreases as wave spreads (energy conservation in 2D)
        amplitude = sigma_0 / sigma_t

        return amplitude * np.exp(-100 * r**2 / (1 + 10*t))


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


def compute_errors_2d(model, analytical_solution_fn, x_min=0.0, x_max=1.0,
                      y_min=0.0, y_max=1.0, t_min=0.0, t_max=1.0, n_points=50):
    """
    Compute error metrics between 2D PINN and analytical solution

    Args:
        model: Trained 2D PINN model
        analytical_solution_fn: Function that computes analytical solution (takes x, y, t)
        x_min, x_max: X domain
        y_min, y_max: Y domain
        t_min, t_max: Time domain
        n_points: Number of test points per dimension

    Returns:
        Dictionary with error metrics
    """
    model.eval()

    # Create test grid (3D: x, y, t)
    x = np.linspace(x_min, x_max, n_points)
    y = np.linspace(y_min, y_max, n_points)
    t = np.linspace(t_min, t_max, n_points)

    # Create meshgrid
    X, Y, T = np.meshgrid(x, y, t, indexing='ij')

    # Flatten
    x_flat = torch.tensor(X.flatten(), dtype=torch.float32).reshape(-1, 1)
    y_flat = torch.tensor(Y.flatten(), dtype=torch.float32).reshape(-1, 1)
    t_flat = torch.tensor(T.flatten(), dtype=torch.float32).reshape(-1, 1)

    # PINN prediction
    with torch.no_grad():
        u_pred = model(x_flat, y_flat, t_flat).numpy()

    # Analytical solution
    u_true = analytical_solution_fn(X.flatten(), Y.flatten(), T.flatten())

    # Compute errors
    absolute_error = np.abs(u_pred.flatten() - u_true)

    # Better relative error: only compute where |u_true| > threshold
    threshold = 1e-3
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


def plot_comparison_2d(model, analytical_solution_fn, save_path,
                       x_min=0.0, x_max=1.0, y_min=0.0, y_max=1.0,
                       t_min=0.0, t_max=1.0,
                       time_snapshots=[0.0, 0.25, 0.5, 0.75, 1.0]):
    """
    Plot 2D PINN vs analytical solution comparison at different times

    Creates heatmaps showing PINN, analytical, and error at each time snapshot
    """
    model.eval()

    n_snapshots = len(time_snapshots)
    fig, axes = plt.subplots(3, n_snapshots, figsize=(4*n_snapshots, 12))

    if n_snapshots == 1:
        axes = axes.reshape(-1, 1)

    # Create spatial grid
    n_grid = 100
    x = np.linspace(x_min, x_max, n_grid)
    y = np.linspace(y_min, y_max, n_grid)
    X, Y = np.meshgrid(x, y)

    for i, t_snap in enumerate(time_snapshots):
        # Flatten grid
        x_flat = torch.tensor(X.flatten(), dtype=torch.float32).reshape(-1, 1)
        y_flat = torch.tensor(Y.flatten(), dtype=torch.float32).reshape(-1, 1)
        t_flat = torch.full_like(x_flat, t_snap)

        # PINN prediction
        with torch.no_grad():
            u_pred = model(x_flat, y_flat, t_flat).numpy().reshape(n_grid, n_grid)

        # Analytical solution
        u_true = analytical_solution_fn(X.flatten(), Y.flatten(), np.full_like(X.flatten(), t_snap))
        u_true = u_true.reshape(n_grid, n_grid)

        # Error
        error = np.abs(u_pred - u_true)

        # Plot PINN
        im1 = axes[0, i].contourf(X, Y, u_pred, levels=50, cmap='RdBu_r')
        axes[0, i].set_title(f'PINN: t = {t_snap:.2f}', fontsize=12, fontweight='bold')
        axes[0, i].set_xlabel('x')
        axes[0, i].set_ylabel('y')
        axes[0, i].set_aspect('equal')
        plt.colorbar(im1, ax=axes[0, i])

        # Plot analytical
        im2 = axes[1, i].contourf(X, Y, u_true, levels=50, cmap='RdBu_r')
        axes[1, i].set_title(f'Analytical: t = {t_snap:.2f}', fontsize=12, fontweight='bold')
        axes[1, i].set_xlabel('x')
        axes[1, i].set_ylabel('y')
        axes[1, i].set_aspect('equal')
        plt.colorbar(im2, ax=axes[1, i])

        # Plot error
        im3 = axes[2, i].contourf(X, Y, error, levels=50, cmap='hot')
        axes[2, i].set_title(f'Error (max={np.max(error):.6f})', fontsize=10)
        axes[2, i].set_xlabel('x')
        axes[2, i].set_ylabel('y')
        axes[2, i].set_aspect('equal')
        plt.colorbar(im3, ax=axes[2, i])

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"2D comparison plot saved to: {save_path}")
    plt.close()

    model.train()


def plot_error_heatmap_2d(model, analytical_solution_fn, save_path,
                          x_min=0.0, x_max=1.0, y_min=0.0, y_max=1.0,
                          t_min=0.0, t_max=1.0,
                          time_snapshots=[0.0, 0.5, 1.0]):
    """
    Plot error heatmaps for 2D wave equation at different times

    Shows both absolute and relative errors
    """
    model.eval()

    n_snapshots = len(time_snapshots)
    fig, axes = plt.subplots(2, n_snapshots, figsize=(6*n_snapshots, 10))

    if n_snapshots == 1:
        axes = axes.reshape(-1, 1)

    # Create spatial grid
    n_grid = 100
    x = np.linspace(x_min, x_max, n_grid)
    y = np.linspace(y_min, y_max, n_grid)
    X, Y = np.meshgrid(x, y)

    for i, t_snap in enumerate(time_snapshots):
        # Flatten grid
        x_flat = torch.tensor(X.flatten(), dtype=torch.float32).reshape(-1, 1)
        y_flat = torch.tensor(Y.flatten(), dtype=torch.float32).reshape(-1, 1)
        t_flat = torch.full_like(x_flat, t_snap)

        # PINN prediction
        with torch.no_grad():
            u_pred = model(x_flat, y_flat, t_flat).numpy().reshape(n_grid, n_grid)

        # Analytical solution
        u_true = analytical_solution_fn(X.flatten(), Y.flatten(), np.full_like(X.flatten(), t_snap))
        u_true = u_true.reshape(n_grid, n_grid)

        # Compute errors
        absolute_error = np.abs(u_pred - u_true)
        relative_error = absolute_error / (np.abs(u_true) + 1e-8)

        # Plot absolute error
        im1 = axes[0, i].contourf(X, Y, absolute_error, levels=50, cmap='hot')
        axes[0, i].set_title(f'Absolute Error: t = {t_snap:.2f}\n(max={np.max(absolute_error):.6f})',
                            fontsize=11, fontweight='bold')
        axes[0, i].set_xlabel('x', fontsize=10)
        axes[0, i].set_ylabel('y', fontsize=10)
        axes[0, i].set_aspect('equal')
        plt.colorbar(im1, ax=axes[0, i])

        # Plot relative error
        im2 = axes[1, i].contourf(X, Y, relative_error, levels=50, cmap='hot')
        axes[1, i].set_title(f'Relative Error: t = {t_snap:.2f}\n(max={np.max(relative_error):.4f})',
                            fontsize=11, fontweight='bold')
        axes[1, i].set_xlabel('x', fontsize=10)
        axes[1, i].set_ylabel('y', fontsize=10)
        axes[1, i].set_aspect('equal')
        plt.colorbar(im2, ax=axes[1, i])

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"2D error heatmap saved to: {save_path}")
    plt.close()

    model.train()


def compute_energy_1d(model, x_min=0.0, x_max=1.0, t_val=0.0, wave_velocity=1.0, n_points=200):
    """
    Compute total energy for 1D wave equation at given time

    Energy = Kinetic Energy + Potential Energy
           = (1/2)∫[(∂u/∂t)²]dx + (1/2)v²∫[(∂u/∂x)²]dx

    Args:
        model: Trained PINN model
        x_min, x_max: Spatial domain
        t_val: Time at which to compute energy
        wave_velocity: Wave speed v
        n_points: Number of integration points

    Returns:
        Dictionary with energy components
    """
    model.eval()

    # Create spatial grid at given time
    x = torch.linspace(x_min, x_max, n_points, dtype=torch.float32).reshape(-1, 1)
    x.requires_grad = True
    t = torch.full_like(x, t_val)
    t.requires_grad = True

    # Forward pass
    u = model(x, t)

    # Compute spatial derivative ∂u/∂x
    u_x = torch.autograd.grad(
        outputs=u,
        inputs=x,
        grad_outputs=torch.ones_like(u),
        create_graph=True,
        retain_graph=True
    )[0]

    # Compute time derivative ∂u/∂t
    u_t = torch.autograd.grad(
        outputs=u,
        inputs=t,
        grad_outputs=torch.ones_like(u),
        create_graph=True,
        retain_graph=True
    )[0]

    # Compute energy components using trapezoidal rule
    dx = (x_max - x_min) / (n_points - 1)

    # Kinetic energy: (1/2)∫[(∂u/∂t)²]dx
    kinetic = 0.5 * torch.trapz(u_t.squeeze()**2, dx=dx).item()

    # Potential energy: (1/2)v²∫[(∂u/∂x)²]dx
    potential = 0.5 * (wave_velocity**2) * torch.trapz(u_x.squeeze()**2, dx=dx).item()

    # Total energy
    total = kinetic + potential

    model.train()

    return {
        'kinetic': kinetic,
        'potential': potential,
        'total': total,
        'time': t_val
    }


def compute_energy_2d(model, x_min=0.0, x_max=1.0, y_min=0.0, y_max=1.0,
                     t_val=0.0, wave_velocity=1.0, n_points=50):
    """
    Compute total energy for 2D wave equation at given time

    Energy = Kinetic Energy + Potential Energy
           = (1/2)∫∫[(∂u/∂t)²]dxdy + (1/2)v²∫∫[(∂u/∂x)² + (∂u/∂y)²]dxdy

    Args:
        model: Trained 2D PINN model
        x_min, x_max: X domain
        y_min, y_max: Y domain
        t_val: Time at which to compute energy
        wave_velocity: Wave speed v
        n_points: Number of integration points per dimension

    Returns:
        Dictionary with energy components
    """
    model.eval()

    # Create spatial grid at given time
    x_1d = torch.linspace(x_min, x_max, n_points, dtype=torch.float32)
    y_1d = torch.linspace(y_min, y_max, n_points, dtype=torch.float32)
    X, Y = torch.meshgrid(x_1d, y_1d, indexing='ij')

    x = X.flatten().reshape(-1, 1)
    y = Y.flatten().reshape(-1, 1)
    x.requires_grad = True
    y.requires_grad = True

    t = torch.full_like(x, t_val)
    t.requires_grad = True

    # Forward pass
    u = model(x, y, t)

    # Compute spatial derivatives
    u_x = torch.autograd.grad(
        outputs=u,
        inputs=x,
        grad_outputs=torch.ones_like(u),
        create_graph=True,
        retain_graph=True
    )[0]

    u_y = torch.autograd.grad(
        outputs=u,
        inputs=y,
        grad_outputs=torch.ones_like(u),
        create_graph=True,
        retain_graph=True
    )[0]

    # Compute time derivative
    u_t = torch.autograd.grad(
        outputs=u,
        inputs=t,
        grad_outputs=torch.ones_like(u),
        create_graph=True,
        retain_graph=True
    )[0]

    # Reshape to grid for integration
    u_t_grid = u_t.reshape(n_points, n_points).detach().numpy()
    u_x_grid = u_x.reshape(n_points, n_points).detach().numpy()
    u_y_grid = u_y.reshape(n_points, n_points).detach().numpy()

    # Compute energy using trapezoidal rule (2D)
    dx = (x_max - x_min) / (n_points - 1)
    dy = (y_max - y_min) / (n_points - 1)
    dA = dx * dy

    # Kinetic energy: (1/2)∫∫[(∂u/∂t)²]dxdy
    kinetic = 0.5 * np.trapz(np.trapz(u_t_grid**2, dx=dx, axis=0), dx=dy)

    # Potential energy: (1/2)v²∫∫[(∂u/∂x)² + (∂u/∂y)²]dxdy
    potential = 0.5 * (wave_velocity**2) * np.trapz(
        np.trapz(u_x_grid**2 + u_y_grid**2, dx=dx, axis=0), dx=dy
    )

    # Total energy
    total = kinetic + potential

    model.train()

    return {
        'kinetic': kinetic,
        'potential': potential,
        'total': total,
        'time': t_val
    }


def check_energy_conservation(model, dimension=1, x_min=0.0, x_max=1.0,
                              y_min=0.0, y_max=1.0, t_min=0.0, t_max=1.0,
                              wave_velocity=1.0, n_time_points=10):
    """
    Check energy conservation over time

    For wave equation, energy should be conserved (constant) for free boundaries,
    or decrease for fixed (Dirichlet) boundaries due to energy absorption.

    Args:
        model: Trained PINN model
        dimension: 1 or 2
        x_min, x_max: X domain
        y_min, y_max: Y domain (only for 2D)
        t_min, t_max: Time domain
        wave_velocity: Wave speed
        n_time_points: Number of time snapshots to check

    Returns:
        List of energy dictionaries at different times
    """
    time_points = np.linspace(t_min, t_max, n_time_points)
    energies = []

    print(f"\nComputing energy at {n_time_points} time points...")

    for t_val in time_points:
        if dimension == 1:
            energy = compute_energy_1d(model, x_min, x_max, t_val, wave_velocity)
        elif dimension == 2:
            energy = compute_energy_2d(model, x_min, x_max, y_min, y_max,
                                      t_val, wave_velocity, n_points=40)
        else:
            raise ValueError("Dimension must be 1 or 2")

        energies.append(energy)

    # Analyze energy conservation
    total_energies = [e['total'] for e in energies]
    initial_energy = total_energies[0]
    final_energy = total_energies[-1]
    max_energy = max(total_energies)
    min_energy = min(total_energies)

    energy_variation = (max_energy - min_energy) / initial_energy * 100
    energy_change = (final_energy - initial_energy) / initial_energy * 100

    print("\n" + "=" * 70)
    print("ENERGY CONSERVATION ANALYSIS")
    print("=" * 70)
    print(f"Initial energy (t={t_min:.2f}): {initial_energy:.8f}")
    print(f"Final energy (t={t_max:.2f}):   {final_energy:.8f}")
    print(f"Energy change: {energy_change:+.4f}%")
    print(f"Energy variation (max-min): {energy_variation:.4f}%")
    print("-" * 70)

    if abs(energy_variation) < 1.0:
        print("✅ Energy is well conserved (variation < 1%)")
    elif abs(energy_variation) < 5.0:
        print("⚠️  Energy is approximately conserved (variation < 5%)")
        print("   This is acceptable for Dirichlet BC (energy absorbed at boundaries)")
    else:
        print("❌ Energy is NOT well conserved (variation > 5%)")
        print("   Possible issues:")
        print("   - Insufficient training (increase N_EPOCHS)")
        print("   - Too few PDE points (increase N_PDE_POINTS)")
        print("   - Numerical integration error (try more points)")

    print("=" * 70)

    return energies


def plot_energy_evolution(energies, save_path):
    """
    Plot energy evolution over time

    Args:
        energies: List of energy dictionaries from check_energy_conservation
        save_path: Where to save the plot
    """
    times = [e['time'] for e in energies]
    kinetic = [e['kinetic'] for e in energies]
    potential = [e['potential'] for e in energies]
    total = [e['total'] for e in energies]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

    # Plot all energy components
    ax1.plot(times, kinetic, 'b-', linewidth=2, label='Kinetic Energy')
    ax1.plot(times, potential, 'r-', linewidth=2, label='Potential Energy')
    ax1.plot(times, total, 'k--', linewidth=2, label='Total Energy')
    ax1.set_xlabel('Time (t)', fontsize=12)
    ax1.set_ylabel('Energy', fontsize=12)
    ax1.set_title('Energy Evolution', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    # Plot relative energy change
    initial_total = total[0]
    relative_change = [(e - initial_total) / initial_total * 100 for e in total]

    ax2.plot(times, relative_change, 'g-', linewidth=2)
    ax2.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    ax2.set_xlabel('Time (t)', fontsize=12)
    ax2.set_ylabel('Relative Change (%)', fontsize=12)
    ax2.set_title('Total Energy Relative Change', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Energy evolution plot saved to: {save_path}")
    plt.close()
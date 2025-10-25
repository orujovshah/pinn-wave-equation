"""
  Data sampling for PINN training
  Generates collocation points for PDE, initial conditions, and boundary conditions
  """

import torch


class Sampler1D:
    """
    Sample training points in 1D space-time domain

    Domain: x ∈ [x_min, x_max], t ∈ [t_min, t_max]
    """

    def __init__(self, x_min, x_max, t_min, t_max, device):
        """
        Args:
            x_min: Minimum spatial coordinate
            x_max: Maximum spatial coordinate
            t_min: Minimum time (usually 0)
            t_max: Maximum time
            device: 'cpu' or 'cuda'
        """
        self.x_min = x_min
        self.x_max = x_max
        self.t_min = t_min
        self.t_max = t_max
        self.device = device

    def sample_pde_points(self, n_points):
        """
        Sample random collocation points inside the domain for PDE loss

        These are the points where we enforce: ∂²u/∂t² - v² ∂²u/∂x² = 0

        Args:
            n_points: Number of points to sample

        Returns:
            x: (n_points, 1) tensor with requires_grad=True
            t: (n_points, 1) tensor with requires_grad=True
        """
        # Random sampling in [x_min, x_max] × [t_min, t_max]
        x = self.x_min + (self.x_max - self.x_min) * torch.rand(n_points, 1, device=self.device)
        t = self.t_min + (self.t_max - self.t_min) * torch.rand(n_points, 1, device=self.device)

        # CRITICAL: Enable gradients for automatic differentiation
        x.requires_grad = True
        t.requires_grad = True

        return x, t

    def sample_initial_points(self, n_points):
        """
        Sample points at t=0 for initial conditions

        These enforce:
        - u(x, 0) = f(x)
        - ∂u/∂t(x, 0) = g(x)

        Args:
            n_points: Number of points to sample

        Returns:
            x: (n_points, 1) tensor with requires_grad=True
        """
        # Uniform sampling along x-axis at t=0
        # Using linspace for better coverage of initial condition
        x = torch.linspace(self.x_min, self.x_max, n_points, device=self.device).reshape(-1, 1)

        # Enable gradients (needed for ∂u/∂t computation)
        x.requires_grad = True

        return x

    def sample_boundary_points(self, n_points):
        """
        Sample points at spatial boundaries (x=x_min and x=x_max) for boundary conditions

        These enforce boundary conditions like:
        - Dirichlet: u(0, t) = u(1, t) = 0
        - Neumann: ∂u/∂x(0, t) = ∂u/∂x(1, t) = 0
        - Periodic: u(0, t) = u(1, t)

        Args:
            n_points: Number of time points to sample

        Returns:
            t: (n_points, 1) tensor with requires_grad=True
        """
        # Uniform sampling along time axis
        # We'll evaluate at x=x_min and x=x_max in the BC loss function
        t = torch.linspace(self.t_min, self.t_max, n_points, device=self.device).reshape(-1, 1)

        # Enable gradients
        t.requires_grad = True

        return t
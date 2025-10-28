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

class Sampler2D:
    """
    Sample training points in 2D space-time domain

    Domain: x ∈ [x_min, x_max], y ∈ [y_min, y_max], t ∈ [t_min, t_max]
    """

    def __init__(self, x_min, x_max, y_min, y_max, t_min, t_max, device):
        """
        Args:
            x_min: Minimum X coordinate
            x_max: Maximum X coordinate
            y_min: Minimum Y coordinate
            y_max: Maximum Y coordinate
            t_min: Minimum time (usually 0)
            t_max: Maximum time
            device: 'cpu' or 'cuda'
        """
        self.x_min = x_min
        self.x_max = x_max
        self.y_min = y_min
        self.y_max = y_max
        self.t_min = t_min
        self.t_max = t_max
        self.device = device

    def sample_pde_points(self, n_points):
        """
        Sample random collocation points inside the 2D domain for PDE loss

        These are the points where we enforce: ∂²u/∂t² - v²(∂²u/∂x² + ∂²u/∂y²) = 0

        Args:
            n_points: Number of points to sample

        Returns:
            x: (n_points, 1) tensor with requires_grad=True
            y: (n_points, 1) tensor with requires_grad=True
            t: (n_points, 1) tensor with requires_grad=True
        """
        # Random sampling in [x_min, x_max] × [y_min, y_max] × [t_min, t_max]
        x = self.x_min + (self.x_max - self.x_min) * torch.rand(n_points, 1, device=self.device)
        y = self.y_min + (self.y_max - self.y_min) * torch.rand(n_points, 1, device=self.device)
        t = self.t_min + (self.t_max - self.t_min) * torch.rand(n_points, 1, device=self.device)

        # CRITICAL: Enable gradients for automatic differentiation
        x.requires_grad = True
        y.requires_grad = True
        t.requires_grad = True

        return x, y, t

    def sample_initial_points(self, n_points):
        """
        Sample points at t=0 for initial conditions over 2D plane

        These enforce:
        - u(x, y, 0) = f(x, y)
        - ∂u/∂t(x, y, 0) = g(x, y)

        Args:
            n_points: Total number of points to sample
                      Will be distributed over 2D grid (approximately sqrt(n_points) × sqrt(n_points))

        Returns:
            x: (n_points, 1) tensor with requires_grad=True
            y: (n_points, 1) tensor with requires_grad=True
        """
        # Create a grid over the (x, y) plane at t=0
        # Use approximately square grid: n_per_dim × n_per_dim ≈ n_points
        n_per_dim = int(torch.sqrt(torch.tensor(n_points, dtype=torch.float32)).item())

        # Create uniform grid
        x_1d = torch.linspace(self.x_min, self.x_max, n_per_dim, device=self.device)
        y_1d = torch.linspace(self.y_min, self.y_max, n_per_dim, device=self.device)

        # Create meshgrid and flatten
        X, Y = torch.meshgrid(x_1d, y_1d, indexing='ij')
        x = X.flatten().reshape(-1, 1)
        y = Y.flatten().reshape(-1, 1)

        # Enable gradients (needed for ∂u/∂t computation)
        x.requires_grad = True
        y.requires_grad = True

        return x, y

    def sample_boundary_points(self, n_points):
        """
        Sample points on the 4 edges of the 2D rectangular domain

        In 2D, we have 4 edges:
        - Left edge:   x = x_min, y ∈ [y_min, y_max]
        - Right edge:  x = x_max, y ∈ [y_min, y_max]
        - Bottom edge: y = y_min, x ∈ [x_min, x_max]
        - Top edge:    y = y_max, x ∈ [x_min, x_max]

        Args:
            n_points: Number of time points to sample
                      Each edge will have n_points samples
                      Total points returned: 4 * n_points

        Returns:
            x_bc: (4*n_points, 1) tensor with requires_grad=True
            y_bc: (4*n_points, 1) tensor with requires_grad=True
            t_bc: (4*n_points, 1) tensor with requires_grad=True
        """
        # Sample time points (same for all edges)
        t = torch.linspace(self.t_min, self.t_max, n_points, device=self.device)

        # Left edge: x = x_min, y varies uniformly
        x_left = torch.full((n_points,), self.x_min, device=self.device)
        y_left = torch.linspace(self.y_min, self.y_max, n_points, device=self.device)
        t_left = t.clone()

        # Right edge: x = x_max, y varies uniformly
        x_right = torch.full((n_points,), self.x_max, device=self.device)
        y_right = torch.linspace(self.y_min, self.y_max, n_points, device=self.device)
        t_right = t.clone()

        # Bottom edge: y = y_min, x varies uniformly
        x_bottom = torch.linspace(self.x_min, self.x_max, n_points, device=self.device)
        y_bottom = torch.full((n_points,), self.y_min, device=self.device)
        t_bottom = t.clone()

        # Top edge: y = y_max, x varies uniformly
        x_top = torch.linspace(self.x_min, self.x_max, n_points, device=self.device)
        y_top = torch.full((n_points,), self.y_max, device=self.device)
        t_top = t.clone()

        # Concatenate all edges
        x_bc = torch.cat([x_left, x_right, x_bottom, x_top]).reshape(-1, 1)
        y_bc = torch.cat([y_left, y_right, y_bottom, y_top]).reshape(-1, 1)
        t_bc = torch.cat([t_left, t_right, t_bottom, t_top]).reshape(-1, 1)

        # Enable gradients
        x_bc.requires_grad = True
        y_bc.requires_grad = True
        t_bc.requires_grad = True

        return x_bc, y_bc, t_bc
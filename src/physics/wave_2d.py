"""
2D Wave Equation Physics
Equation: ∂²u/∂t² = v²(∂²u/∂x² + ∂²u/∂y²)
"""

import torch


class WaveEquation2D:
    """
    2D Wave Equation: ∂²u/∂t² = v²(∂²u/∂x² + ∂²u/∂y²)

    This represents wave propagation in 2D space (like ripples on water surface)
    """

    def __init__(self, wave_velocity):
        """
        Args:
            wave_velocity: Wave propagation speed v
        """
        self.v = wave_velocity
        self.v2 = wave_velocity ** 2

    def compute_pde_residual(self, model, x, y, t):
        """
        Compute PDE residual: ∂²u/∂t² - v²(∂²u/∂x² + ∂²u/∂y²)

        Args:
            model: Neural network
            x: X coordinates (N, 1) with requires_grad=True
            y: Y coordinates (N, 1) with requires_grad=True
            t: Time coordinates (N, 1) with requires_grad=True

        Returns:
            residual: (N, 1) tensor - should be close to 0 if PDE is satisfied
        """

        # Step 1: Forward pass
        u = model(x, y, t)

        # Step 2: First spatial derivatives
        # ∂u/∂x
        u_x = torch.autograd.grad(
            outputs=u,
            inputs=x,
            grad_outputs=torch.ones_like(u),
            create_graph=True,  # CRITICAL: enables second derivatives
            retain_graph=True   # CRITICAL: keeps computation graph
        )[0]

        # ∂u/∂y
        u_y = torch.autograd.grad(
            outputs=u,
            inputs=y,
            grad_outputs=torch.ones_like(u),
            create_graph=True,
            retain_graph=True
        )[0]

        # Step 3: Second spatial derivatives
        # ∂²u/∂x²
        u_xx = torch.autograd.grad(
            outputs=u_x,
            inputs=x,
            grad_outputs=torch.ones_like(u_x),
            create_graph=True,
            retain_graph=True
        )[0]

        # ∂²u/∂y²
        u_yy = torch.autograd.grad(
            outputs=u_y,
            inputs=y,
            grad_outputs=torch.ones_like(u_y),
            create_graph=True,
            retain_graph=True
        )[0]

        # Step 4: First time derivative ∂u/∂t
        u_t = torch.autograd.grad(
            outputs=u,
            inputs=t,
            grad_outputs=torch.ones_like(u),
            create_graph=True,
            retain_graph=True
        )[0]

        # Step 5: Second time derivative ∂²u/∂t²
        u_tt = torch.autograd.grad(
            outputs=u_t,
            inputs=t,
            grad_outputs=torch.ones_like(u_t),
            create_graph=True,
            retain_graph=True
        )[0]

        # Step 6: 2D Wave equation residual
        # PDE: u_tt - v²(u_xx + u_yy) = 0
        # The Laplacian in 2D: ∇²u = ∂²u/∂x² + ∂²u/∂y²
        residual = u_tt - self.v2 * (u_xx + u_yy)

        return residual

    def pde_loss(self, model, x, y, t):
        """
        Mean squared PDE residual (the loss to minimize)

        Args:
            model: Neural network
            x: X coordinates
            y: Y coordinates
            t: Time coordinates

        Returns:
            loss: Scalar tensor (mean squared residual)
        """
        residual = self.compute_pde_residual(model, x, y, t)
        loss = torch.mean(residual ** 2)
        return loss


class InitialConditions2D:
    """
    Initial conditions for 2D wave:
    - u(x, y, 0) = f(x, y)      Initial displacement
    - ∂u/∂t(x, y, 0) = g(x, y)  Initial velocity
    """

    def __init__(self, ic_type='gaussian'):
        """
        Args:
            ic_type: Type of initial condition
                - 'gaussian': Single Gaussian pulse at center
                - 'circular_wave': Circular wave pattern
                - 'double_slit': Two Gaussian pulses
                - 'corner_pulse': Gaussian pulse at corner
        """
        self.ic_type = ic_type

    def initial_displacement(self, x, y):
        """
        u(x, y, 0) = f(x, y)

        Examples of initial 2D wave patterns:

        Args:
            x: X coordinates (N, 1)
            y: Y coordinates (N, 1)

        Returns:
            Initial displacement values (N, 1)
        """
        if self.ic_type == 'gaussian':
            # Single Gaussian pulse at center (0.5, 0.5)
            # Like dropping a stone in water
            return torch.exp(-100 * ((x - 0.5) ** 2 + (y - 0.5) ** 2))

        elif self.ic_type == 'circular_wave':
            # Circular wave pattern (radial mode)
            # sin(2πr) where r is distance from center
            r = torch.sqrt((x - 0.5) ** 2 + (y - 0.5) ** 2)
            return torch.sin(2 * torch.pi * r)

        elif self.ic_type == 'double_slit':
            # Two Gaussian pulses (like double-slit experiment)
            # Creates interference patterns
            pulse1 = torch.exp(-100 * ((x - 0.3) ** 2 + (y - 0.5) ** 2))
            pulse2 = torch.exp(-100 * ((x - 0.7) ** 2 + (y - 0.5) ** 2))
            return pulse1 + pulse2

        elif self.ic_type == 'corner_pulse':
            # Gaussian pulse starting from corner
            return torch.exp(-100 * ((x - 0.2) ** 2 + (y - 0.2) ** 2))

        elif self.ic_type == 'separable':
            # Separable solution - has exact analytical solution!
            # u(x,y,0) = sin(πx)sin(πy)
            # Analytical: u(x,y,t) = sin(πx)sin(πy)cos(√2πvt)
            return torch.sin(torch.pi * x) * torch.sin(torch.pi * y)

        else:
            # Default: Gaussian at center
            return torch.exp(-100 * ((x - 0.5) ** 2 + (y - 0.5) ** 2))

    def initial_velocity(self, x, y):
        """
        ∂u/∂t(x, y, 0) = g(x, y)

        Usually 0 (starts from rest)
        Could be non-zero for moving waves

        Args:
            x: X coordinates (N, 1)
            y: Y coordinates (N, 1)

        Returns:
            Initial velocity values (N, 1)
        """
        return torch.zeros_like(x)

    def ic_loss(self, model, x, y, pde):
        """
        Compute initial condition loss

        Args:
            model: Neural network
            x: Spatial X points (N, 1) with requires_grad=True
            y: Spatial Y points (N, 1) with requires_grad=True
            pde: WaveEquation2D instance (to compute ∂u/∂t)

        Returns:
            loss: Scalar tensor
        """
        # Create t=0 for all (x, y) points
        t = torch.zeros_like(x, requires_grad=True)

        # Loss 1: Initial displacement u(x, y, 0) = f(x, y)
        u_pred = model(x, y, t)
        u_true = self.initial_displacement(x, y)
        loss_displacement = torch.mean((u_pred - u_true) ** 2)

        # Loss 2: Initial velocity ∂u/∂t(x, y, 0) = g(x, y)
        # Need to compute ∂u/∂t
        u = model(x, y, t)
        u_t = torch.autograd.grad(
            outputs=u,
            inputs=t,
            grad_outputs=torch.ones_like(u),
            create_graph=True,
            retain_graph=True
        )[0]

        u_t_true = self.initial_velocity(x, y)
        loss_velocity = torch.mean((u_t - u_t_true) ** 2)

        # Total IC loss
        loss = loss_displacement + loss_velocity

        return loss


class BoundaryConditions2D:
    """
    Boundary conditions for 2D wave on rectangular domain

    In 2D, we have 4 edges:
    - Left edge:   x = x_min
    - Right edge:  x = x_max
    - Bottom edge: y = y_min
    - Top edge:    y = y_max

    Types:
    - Dirichlet: u = 0 on all edges (fixed boundaries)
    - Neumann: ∂u/∂n = 0 on all edges (free boundaries, no flux)
    - Periodic: u wraps around (torus topology)
    """

    def __init__(self, bc_type='dirichlet', x_min=0.0, x_max=1.0, y_min=0.0, y_max=1.0):
        """
        Args:
            bc_type: Type of boundary condition
            x_min, x_max: X domain bounds
            y_min, y_max: Y domain bounds
        """
        self.bc_type = bc_type
        self.x_min = x_min
        self.x_max = x_max
        self.y_min = y_min
        self.y_max = y_max

    def bc_loss(self, model, x_bc, y_bc, t_bc, pde):
        """
        Compute boundary condition loss on all 4 edges

        Args:
            model: Neural network
            x_bc: X coordinates on boundaries (N, 1) with requires_grad=True
            y_bc: Y coordinates on boundaries (N, 1) with requires_grad=True
            t_bc: Time points (N, 1) with requires_grad=True
            pde: WaveEquation2D instance (for computing derivatives if needed)

        Returns:
            loss: Scalar tensor
        """

        if self.bc_type == 'dirichlet':
            # Fixed boundaries: u = 0 on all edges
            # Simply enforce u(x_bc, y_bc, t_bc) = 0
            u_bc = model(x_bc, y_bc, t_bc)
            loss = torch.mean(u_bc ** 2)

        elif self.bc_type == 'neumann':
            # Free boundaries: ∂u/∂n = 0 on all edges
            # n is the outward normal direction

            # For efficient implementation, we compute loss for all BC points together
            u_bc = model(x_bc, y_bc, t_bc)

            # Compute spatial derivatives
            u_x = torch.autograd.grad(
                outputs=u_bc,
                inputs=x_bc,
                grad_outputs=torch.ones_like(u_bc),
                create_graph=True,
                retain_graph=True
            )[0]

            u_y = torch.autograd.grad(
                outputs=u_bc,
                inputs=y_bc,
                grad_outputs=torch.ones_like(u_bc),
                create_graph=True,
                retain_graph=True
            )[0]

            # For Neumann BC on each edge:
            # Left/Right edges (x = x_min/x_max): ∂u/∂x = 0
            # Bottom/Top edges (y = y_min/y_max): ∂u/∂y = 0
            #
            # The sampler will provide points on edges, and we enforce:
            # - Normal derivative = 0
            # Since we don't know which edge each point is on, we can either:
            # 1. Penalize both derivatives (conservative approach)
            # 2. Let the sampler tag each point with its edge
            #
            # Here we use approach 1 for simplicity:
            loss = torch.mean(u_x ** 2) + torch.mean(u_y ** 2)

        elif self.bc_type == 'periodic':
            # Periodic boundaries: u(x_min, y, t) = u(x_max, y, t)
            #                      u(x, y_min, t) = u(x, y_max, t)
            # This makes the domain wrap around like a torus

            # This requires the sampler to provide matching pairs of points
            # For simplicity, we'll compute loss between opposite edges
            # The sampler will need to provide corresponding points

            # For now, we use a simplified version where we just enforce
            # that boundary values are consistent (actual periodic BC
            # requires careful pairing of points, which the sampler will handle)
            u_bc = model(x_bc, y_bc, t_bc)

            # Simplified periodic loss: minimize variance on boundaries
            # A more sophisticated version would match opposite edges explicitly
            loss = torch.var(u_bc)

        else:
            raise ValueError(f"Unknown boundary condition type: {self.bc_type}")

        return loss
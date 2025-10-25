"""
  1D Wave Equation Physics
  Equation: ∂²u/∂t² = v² ∂²u/∂x²
  """

import torch

class WaveEquation1D:
    def __init__(self, wave_velocity):
        self.v = wave_velocity
        self.v2 = wave_velocity ** 2

    def compute_pde_residual(self, model, x, t):
        """
        Compute PDE residual: ∂²u/∂t² - v² ∂²u/∂x²

        Args:
            model: Neural network
            x: Spatial coordinates (N, 1) with requires_grad=True
            t: Time coordinates (N, 1) with requires_grad=True

        Returns:
            residual: (N, 1) tensor - should be close to 0 if PDE is satisfied
        """

        # Step 1: Forward pass
        u = model(x, t)

        # Step 2: First spatial derivative ∂u/∂x
        u_x = torch.autograd.grad(
            outputs=u,
            inputs=x,
            grad_outputs=torch.ones_like(u),
            create_graph=True,  # CRITICAL: enables second derivatives
            retain_graph=True  # CRITICAL: keeps computation graph
        )[0]

        # Step 3: Second spatial derivative ∂²u/∂x²
        u_xx = torch.autograd.grad(
            outputs=u_x,
            inputs=x,
            grad_outputs=torch.ones_like(u_x),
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

        # Step 6: Wave equation residual
        # PDE: u_tt - v² * u_xx = 0
        residual = u_tt - self.v2 * u_xx

        return residual

    def pde_loss(self, model, x, t):
        """
        Mean squared PDE residual (the loss to minimize)

        Args:
            model: Neural network
            x: Spatial coordinates
            t: Time coordinates

        Returns:
            loss: Scalar tensor (mean squared residual)
        """
        residual = self.compute_pde_residual(model, x, t)
        loss = torch.mean(residual ** 2)
        return loss


class InitialConditions1D:
    """
    Initial conditions for 1D wave:
    - u(x, 0) = f(x)      Initial displacement
    - ∂u/∂t(x, 0) = g(x)  Initial velocity
    """

    def __init__(self, ic_type='plucked_string'):
        self.ic_type = ic_type

    def initial_displacement(self, x):
        """
        u(x, 0) = f(x)

        Examples of initial shapes:
        """
        if self.ic_type == 'plucked_string':
            # Plucked string: sin(π*x)
            return torch.sin(torch.pi * x)

        elif self.ic_type == 'gaussian':
            # Gaussian pulse at center
            return torch.exp(-100 * (x - 0.5) ** 2)

        elif self.ic_type == 'two_pulses':
            # Two Gaussian pulses
            return (torch.exp(-100 * (x - 0.3) ** 2) +
                    torch.exp(-100 * (x - 0.7) ** 2))

        else:
            # Default: sine wave
            return torch.sin(torch.pi * x)

    def initial_velocity(self, x):
        """
        ∂u/∂t(x, 0) = g(x)

        Usually 0 (starts from rest)
        Could also be non-zero for moving waves
        """
        return torch.zeros_like(x)

    def ic_loss(self, model, x, pde):
        """
        Compute initial condition loss

        Args:
            model: Neural network
            x: Spatial points (N, 1) with requires_grad=True
            pde: WaveEquation1D instance (to compute ∂u/∂t)

        Returns:
            loss: Scalar tensor
        """
        # Create t=0 for all x points
        t = torch.zeros_like(x, requires_grad=True)

        # Loss 1: Initial displacement u(x, 0) = f(x)
        u_pred = model(x, t)
        u_true = self.initial_displacement(x)
        loss_displacement = torch.mean((u_pred - u_true) ** 2)

        # Loss 2: Initial velocity ∂u/∂t(x, 0) = g(x)
        # Need to compute ∂u/∂t
        u = model(x, t)
        u_t = torch.autograd.grad(
            outputs=u,
            inputs=t,
            grad_outputs=torch.ones_like(u),
            create_graph=True,
            retain_graph=True
        )[0]

        u_t_true = self.initial_velocity(x)
        loss_velocity = torch.mean((u_t - u_t_true) ** 2)

        # Total IC loss
        loss = loss_displacement + loss_velocity

        return loss


class BoundaryConditions1D:
    """
    Boundary conditions for 1D wave at x=0 and x=1

    Types:
    - Dirichlet: u(0,t) = u(1,t) = 0         (fixed ends, like guitar string)
    - Neumann: ∂u/∂x(0,t) = ∂u/∂x(1,t) = 0  (free ends)
    - Periodic: u(0,t) = u(1,t)              (wraps around)
    """

    def __init__(self, bc_type='dirichlet', x_min=0.0, x_max=1.0):
        self.bc_type = bc_type
        self.x_min = x_min
        self.x_max = x_max

    def bc_loss(self, model, t, pde):
        """
        Compute boundary condition loss

        Args:
            model: Neural network
            t: Time points (N, 1) with requires_grad=True
            pde: WaveEquation1D instance (to compute ∂u/∂x if needed)

        Returns:
            loss: Scalar tensor
        """
        # Create boundary coordinates
        x_left = torch.full_like(t, self.x_min, requires_grad=True)
        x_right = torch.full_like(t, self.x_max, requires_grad=True)

        if self.bc_type == 'dirichlet':
            # Fixed ends: u(0, t) = 0 and u(1, t) = 0
            u_left = model(x_left, t)
            u_right = model(x_right, t)
            loss = torch.mean(u_left ** 2) + torch.mean(u_right ** 2)

        elif self.bc_type == 'neumann':
            # Free ends: ∂u/∂x(0, t) = 0 and ∂u/∂x(1, t) = 0

            # Left boundary
            u_left = model(x_left, t)
            u_x_left = torch.autograd.grad(
                outputs=u_left,
                inputs=x_left,
                grad_outputs=torch.ones_like(u_left),
                create_graph=True,
                retain_graph=True
            )[0]

            # Right boundary
            u_right = model(x_right, t)
            u_x_right = torch.autograd.grad(
                outputs=u_right,
                inputs=x_right,
                grad_outputs=torch.ones_like(u_right),
                create_graph=True,
                retain_graph=True
            )[0]

            loss = torch.mean(u_x_left ** 2) + torch.mean(u_x_right ** 2)

        elif self.bc_type == 'periodic':
            # Periodic: u(0, t) = u(1, t)
            u_left = model(x_left, t)
            u_right = model(x_right, t)
            loss = torch.mean((u_left - u_right) ** 2)

        else:
            raise ValueError(f"Unknown boundary condition type: {self.bc_type}")

        return loss

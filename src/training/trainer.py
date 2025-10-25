"""
  PINN Trainer - Generic training loop for Physics-Informed Neural Networks
  """

import torch
import torch.optim as optim
from tqdm import tqdm
import os
import json


class PINNTrainer:
    """
    Generic trainer for Physics-Informed Neural Networks

    Handles:
    - Training loop with multiple loss terms (PDE + IC + BC)
    - Loss weighting and balancing
    - Logging and checkpointing
    - Progress tracking
    """

    def __init__(self, model, pde, ic, bc, sampler, config):
        """
        Args:
            model: Neural network (FCN)
            pde: PDE class (e.g., WaveEquation1D)
            ic: Initial conditions class
            bc: Boundary conditions class
            sampler: Data sampler
            config: Configuration object/module with all hyperparameters
        """
        self.model = model.to(config.DEVICE)
        self.pde = pde
        self.ic = ic
        self.bc = bc
        self.sampler = sampler
        self.config = config

        # Optimizer
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=config.LEARNING_RATE
        )

        # Learning rate scheduler (optional but helpful)
        self.scheduler = optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=5000,
            gamma=0.9  # Reduce LR by 10% every 5000 epochs
        )

        # Loss history for plotting
        self.history = {
            'total_loss': [],
            'pde_loss': [],
            'ic_loss': [],
            'bc_loss': []
        }

        # Create experiment directory
        os.makedirs(config.EXPERIMENT_DIR, exist_ok=True)

    def compute_losses(self, x_pde, t_pde, x_ic, t_bc):
        """
        Compute all loss components

        Args:
            x_pde, t_pde: PDE collocation points
            x_ic: Initial condition points
            t_bc: Boundary condition time points

        Returns:
            Dictionary with all loss components
        """
        # 1. PDE loss (physics)
        loss_pde = self.pde.pde_loss(self.model, x_pde, t_pde)

        # 2. Initial condition loss
        loss_ic = self.ic.ic_loss(self.model, x_ic, self.pde)

        # 3. Boundary condition loss
        loss_bc = self.bc.bc_loss(self.model, t_bc, self.pde)

        # 4. Total weighted loss
        total_loss = (
                self.config.LAMBDA_PDE * loss_pde +
                self.config.LAMBDA_IC * loss_ic +
                self.config.LAMBDA_BC * loss_bc
        )

        return {
            'total_loss': total_loss,
            'pde_loss': loss_pde,
            'ic_loss': loss_ic,
            'bc_loss': loss_bc
        }

    def train_step(self):
        """
        Single training step

        Steps:
        1. Sample training points
        2. Compute losses
        3. Backpropagate
        4. Update weights

        Returns:
            Dictionary of loss values (detached for logging)
        """
        # Sample training points (resample each epoch for better generalization)
        x_pde, t_pde = self.sampler.sample_pde_points(self.config.N_PDE_POINTS)
        x_ic = self.sampler.sample_initial_points(self.config.N_IC_POINTS)
        t_bc = self.sampler.sample_boundary_points(self.config.N_BC_POINTS)

        # Compute losses
        losses = self.compute_losses(x_pde, t_pde, x_ic, t_bc)

        # Backpropagation
        self.optimizer.zero_grad()
        losses['total_loss'].backward()
        self.optimizer.step()

        # Update learning rate
        self.scheduler.step()

        # Detach losses for logging (remove from computation graph)
        losses_detached = {k: v.item() for k, v in losses.items()}

        return losses_detached

    def train(self):
        """
        Full training loop
        """
        print(f"{'=' * 60}")
        print(f"Training PINN on {self.config.DEVICE}")
        print(f"{'=' * 60}")
        print(f"Total epochs: {self.config.N_EPOCHS}")
        print(f"PDE points per epoch: {self.config.N_PDE_POINTS}")
        print(f"IC points: {self.config.N_IC_POINTS}")
        print(f"BC points: {self.config.N_BC_POINTS}")
        print(f"Loss weights - PDE: {self.config.LAMBDA_PDE}, IC: {self.config.LAMBDA_IC}, BC: {self.config.LAMBDA_BC}")
        print(f"{'=' * 60}\n")

        # Training loop with progress bar
        pbar = tqdm(range(self.config.N_EPOCHS), desc="Training")

        for epoch in pbar:
            # Single training step
            losses = self.train_step()

            # Store history
            for key, value in losses.items():
                self.history[key].append(value)

            # Update progress bar
            pbar.set_postfix({
                'Total': f"{losses['total_loss']:.6f}",
                'PDE': f"{losses['pde_loss']:.6f}",
                'IC': f"{losses['ic_loss']:.6f}",
                'BC': f"{losses['bc_loss']:.6f}"
            })

            # Periodic logging
            if epoch % self.config.LOG_INTERVAL == 0:
                self.log_progress(epoch, losses)

            # Save checkpoint
            if epoch % self.config.SAVE_INTERVAL == 0 and epoch > 0:
                self.save_checkpoint(epoch)

        # Final save
        self.save_checkpoint(self.config.N_EPOCHS)
        print(f"\n{'=' * 60}")
        print(f"Training complete!")
        print(f"Model saved to: {self.config.EXPERIMENT_DIR}")
        print(f"{'=' * 60}")

    def log_progress(self, epoch, losses):
        """
        Log training progress

        Args:
            epoch: Current epoch number
            losses: Dictionary of current losses
        """
        log_str = f"\nEpoch {epoch}/{self.config.N_EPOCHS}\n"
        log_str += f"  Total Loss:    {losses['total_loss']:.8f}\n"
        log_str += f"  PDE Loss:      {losses['pde_loss']:.8f}\n"
        log_str += f"  IC Loss:       {losses['ic_loss']:.8f}\n"
        log_str += f"  BC Loss:       {losses['bc_loss']:.8f}\n"
        log_str += f"  Learning Rate: {self.optimizer.param_groups[0]['lr']:.6f}\n"

        # Print to console
        tqdm.write(log_str)

        # Also save to log file
        log_file = os.path.join(self.config.EXPERIMENT_DIR, 'training.log')
        with open(log_file, 'a') as f:
            f.write(log_str)

    def save_checkpoint(self, epoch):
        """
        Save model checkpoint and training history

        Args:
            epoch: Current epoch number
        """
        checkpoint_path = os.path.join(
            self.config.EXPERIMENT_DIR,
            f'checkpoint_epoch_{epoch}.pt'
        )

        # Save model state
        # Extract config values (exclude private attributes and methods)
        config_dict = {k: v for k, v in vars(self.config).items()
                      if not k.startswith('_') and not callable(v)}

        # Convert DEVICE to string (torch.device can't be pickled)
        if 'DEVICE' in config_dict:
            config_dict['DEVICE'] = str(config_dict['DEVICE'])

        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'history': self.history,
            'config': config_dict
        }, checkpoint_path)

        # Also save history as JSON for easy plotting
        history_path = os.path.join(self.config.EXPERIMENT_DIR, 'history.json')
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)

    def load_checkpoint(self, checkpoint_path):
        """
        Load model from checkpoint

        Args:
            checkpoint_path: Path to checkpoint file
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.config.DEVICE)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.history = checkpoint['history']

        print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")

        return checkpoint['epoch']
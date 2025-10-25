"""
  Fully Connected Network for PINN
  Works for 1D, 2D, and 3D by changing input_dim
"""

import torch
import torch.nn as nn

class FCN(nn.Module):
    """
    Fully Connected Network (Multi-Layer Perceptron)

    Architecture:
    Input → [Hidden Layer → Activation] × N → Output
    """

    def __init__(self, input_dim, output_dim, hidden_layers, activation='tanh'):
        """
        Args:
            input_dim: Number of input features
                       1D: 2 (x, t)
                       2D: 3 (x, y, t)
                       3D: 4 (x, y, z, t)
            output_dim: Number of outputs (usually 1 for u)
            hidden_layers: List of hidden layer sizes [64, 64, 64]
            activation: 'tanh', 'relu', 'sin', etc.
        """
        super(FCN, self).__init__()

        if activation.lower() == 'tanh':
            act = nn.Tanh
        elif activation.lower() == 'relu':
            act = nn.ReLU
        elif activation.lower() == 'sin':
            act = lambda: torch.sin
        else:
            raise ValueError(f"Unknown activation: {activation}")

        layers = []
        layer_sizes = [input_dim] + hidden_layers + [output_dim]

        for i in range(len(layer_sizes) - 1):
            layers.append(nn.Linear(layer_sizes[i], layer_sizes[i + 1]))

            if i < len(layer_sizes) - 2:
                layers.append(act())

        self.net = nn.Sequential(*layers)

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, *inputs):
        """
        Forward pass

        Args:
            For 1D: x, t
            For 2D: x, y, t
            For 3D: x, y, z, t

        Returns:
            u: Network prediction
        """
        inputs_cat = torch.cat([*inputs], dim=1)
        u = self.net(inputs_cat)
        return u
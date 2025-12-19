"""
Neural Network Models for Fashion-MNIST Classification
CS461 Final Project - Part 1

Contains:
1. MLP (Multi-Layer Perceptron) - Baseline model
2. CNN (Convolutional Neural Network) - Enhanced model for extra credit
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FashionMNIST_MLP(nn.Module):
    """
    Multi-Layer Perceptron (MLP) for Fashion-MNIST classification.
    Simple fully-connected architecture - baseline model.
    """

    def __init__(self, input_size=784, hidden_sizes=[512, 256], num_classes=10, dropout_rate=0.3):
        """
        Initialize MLP.

        Args:
            input_size: Size of flattened input image (28*28=784)
            hidden_sizes: List of hidden layer sizes
            num_classes: Number of output classes (10 for Fashion-MNIST)
            dropout_rate: Dropout probability for regularization
        """
        super(FashionMNIST_MLP, self).__init__()

        self.input_size = input_size

        # Build layers dynamically
        layers = []
        prev_size = input_size

        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev_size = hidden_size

        # Output layer
        layers.append(nn.Linear(prev_size, num_classes))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        """Forward pass."""
        # Flatten the image
        x = x.view(-1, self.input_size)
        # Pass through network
        x = self.network(x)
        return x


class FashionMNIST_CNN(nn.Module):
    """
    Convolutional Neural Network (CNN) for Fashion-MNIST classification.
    Enhanced architecture with conv layers - for extra credit and better performance.
    """

    def __init__(self, num_classes=10):
        """
        Initialize CNN.

        Architecture:
        - Conv Block 1: Conv -> BatchNorm -> ReLU -> MaxPool
        - Conv Block 2: Conv -> BatchNorm -> ReLU -> MaxPool
        - Conv Block 3: Conv -> BatchNorm -> ReLU -> MaxPool
        - Fully Connected: Flatten -> FC -> Dropout -> FC
        """
        super(FashionMNIST_CNN, self).__init__()

        # Convolutional Block 1
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)  # 28x28x1 -> 28x28x32
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2, 2)  # 28x28x32 -> 14x14x32

        # Convolutional Block 2
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)  # 14x14x32 -> 14x14x64
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2, 2)  # 14x14x64 -> 7x7x64

        # Convolutional Block 3
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)  # 7x7x64 -> 7x7x128
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(2, 2)  # 7x7x128 -> 3x3x128

        # Fully Connected Layers
        self.fc1 = nn.Linear(128 * 3 * 3, 256)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        """Forward pass."""
        # Conv Block 1
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.pool1(x)

        # Conv Block 2
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.pool2(x)

        # Conv Block 3
        x = self.conv3(x)
        x = self.bn3(x)
        x = F.relu(x)
        x = self.pool3(x)

        # Flatten
        x = x.view(-1, 128 * 3 * 3)

        # Fully Connected
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)

        return x


def get_model(model_type='cnn', device='cpu'):
    """
    Factory function to create and initialize a model.

    Args:
        model_type: 'mlp' or 'cnn'
        device: 'cpu' or 'cuda'

    Returns:
        model: Initialized neural network
    """
    if model_type.lower() == 'mlp':
        model = FashionMNIST_MLP(
            input_size=784,
            hidden_sizes=[512, 256, 128],
            num_classes=10,
            dropout_rate=0.3
        )
    elif model_type.lower() == 'cnn':
        model = FashionMNIST_CNN(num_classes=10)
    else:
        raise ValueError(f"Unknown model type: {model_type}. Choose 'mlp' or 'cnn'.")

    model = model.to(device)

    # Print model summary
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"\n{'='*60}")
    print(f"Model: {model_type.upper()}")
    print(f"{'='*60}")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"{'='*60}\n")

    return model


if __name__ == "__main__":
    # Test both models
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}\n")

    # Test MLP
    mlp = get_model('mlp', device)
    test_input = torch.randn(4, 1, 28, 28).to(device)
    output = mlp(test_input)
    print(f"MLP output shape: {output.shape}\n")

    # Test CNN
    cnn = get_model('cnn', device)
    output = cnn(test_input)
    print(f"CNN output shape: {output.shape}")

"""
Fashion-MNIST Data Loading and Preprocessing
CS461 Final Project - Part 1
"""

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import numpy as np

class FashionMNISTDataLoader:
    """
    Handles loading and preprocessing of Fashion-MNIST dataset.
    Provides train, validation, and test data loaders.
    """

    # Class names for Fashion-MNIST
    class_names = [
        'T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
        'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'
    ]

    def __init__(self, batch_size=64, validation_split=0.1, use_augmentation=False):
        """
        Initialize data loader.

        Args:
            batch_size: Number of samples per batch
            validation_split: Fraction of training data to use for validation
            use_augmentation: Whether to apply data augmentation (for extra credit)
        """
        self.batch_size = batch_size
        self.validation_split = validation_split
        self.use_augmentation = use_augmentation

        # Setup transforms
        self.train_transform = self._get_train_transform()
        self.test_transform = self._get_test_transform()

    def _get_train_transform(self):
        """Get training data transforms (with optional augmentation)."""
        if self.use_augmentation:
            # Data augmentation for extra credit
            return transforms.Compose([
                transforms.RandomRotation(15),  # Rotate ±15 degrees
                transforms.RandomAffine(0, translate=(0.1, 0.1)),  # Shift up to 10%
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,))  # Normalize to [-1, 1]
            ])
        else:
            # Basic transform without augmentation
            return transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,))
            ])

    def _get_test_transform(self):
        """Get test data transforms (no augmentation)."""
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])

    def get_data_loaders(self):
        """
        Load and split Fashion-MNIST dataset.

        Returns:
            train_loader: DataLoader for training set
            val_loader: DataLoader for validation set
            test_loader: DataLoader for test set
        """
        # Download and load training dataset
        full_train_dataset = datasets.FashionMNIST(
            root='./data',
            train=True,
            download=True,
            transform=self.train_transform
        )

        # Download and load test dataset
        test_dataset = datasets.FashionMNIST(
            root='./data',
            train=False,
            download=True,
            transform=self.test_transform
        )

        # Split training data into train and validation
        val_size = int(len(full_train_dataset) * self.validation_split)
        train_size = len(full_train_dataset) - val_size

        train_dataset, val_dataset = random_split(
            full_train_dataset,
            [train_size, val_size],
            generator=torch.Generator().manual_seed(42)  # Reproducibility
        )

        # Create data loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=2,
            pin_memory=True
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=2,
            pin_memory=True
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=2,
            pin_memory=True
        )

        print(f"Dataset sizes:")
        print(f"  Training: {train_size}")
        print(f"  Validation: {val_size}")
        print(f"  Test: {len(test_dataset)}")

        return train_loader, val_loader, test_loader

    @staticmethod
    def get_class_name(label):
        """Convert numeric label to class name."""
        return FashionMNISTDataLoader.class_names[label]


if __name__ == "__main__":
    # Test the data loader
    loader = FashionMNISTDataLoader(batch_size=32)
    train_loader, val_loader, test_loader = loader.get_data_loaders()

    # Get a batch
    images, labels = next(iter(train_loader))
    print(f"\nBatch shape: {images.shape}")
    print(f"Labels shape: {labels.shape}")
    print(f"Image value range: [{images.min():.2f}, {images.max():.2f}]")
    print(f"First batch labels: {labels[:10]}")

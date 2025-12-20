"""
Training Script for Fashion-MNIST Classification
CS461 Final Project - Part 1

Trains both MLP and CNN models with comprehensive logging.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import numpy as np
import json
import os
from datetime import datetime

from models import get_model
from data_loader import FashionMNISTDataLoader


class Trainer:
    """Handles training, validation, and logging for Fashion-MNIST models."""

    def __init__(self, model_type='cnn', batch_size=64, learning_rate=0.001,
                 num_epochs=20, use_augmentation=False, device=None):
        """
        Initialize trainer.

        Args:
            model_type: 'mlp' or 'cnn'
            batch_size: Batch size for training
            learning_rate: Initial learning rate
            num_epochs: Number of training epochs
            use_augmentation: Whether to use data augmentation
            device: Device to train on (None = auto-detect)
        """
        self.model_type = model_type
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.num_epochs = num_epochs
        self.use_augmentation = use_augmentation

        # Setup device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device

        print(f"Using device: {self.device}")

        # Load data
        print("\nLoading Fashion-MNIST dataset...")
        data_loader = FashionMNISTDataLoader(
            batch_size=batch_size,
            validation_split=0.1,
            use_augmentation=use_augmentation
        )
        self.train_loader, self.val_loader, self.test_loader = data_loader.get_data_loaders()

        # Create model
        print("\nInitializing model...")
        self.model = get_model(model_type, self.device)

        # Loss function and optimizer
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)

        # Learning rate scheduler (reduce on plateau)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=3, verbose=True
        )

        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': [],
            'learning_rates': []
        }

    def train_epoch(self):
        """Train for one epoch."""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(self.train_loader, desc='Training')
        for images, labels in pbar:
            images, labels = images.to(self.device), labels.to(self.device)

            # Forward pass
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)

            # Backward pass and optimization
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            # Statistics
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            # Update progress bar
            pbar.set_postfix({
                'loss': f'{running_loss/len(pbar):.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })

        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100. * correct / total

        return epoch_loss, epoch_acc

    def validate(self):
        """Validate the model."""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in tqdm(self.val_loader, desc='Validation'):
                images, labels = images.to(self.device), labels.to(self.device)

                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

        epoch_loss = running_loss / len(self.val_loader)
        epoch_acc = 100. * correct / total

        return epoch_loss, epoch_acc

    def test(self):
        """Test the model on test set."""
        self.model.eval()
        correct = 0
        total = 0
        all_predictions = []
        all_labels = []

        with torch.no_grad():
            for images, labels in tqdm(self.test_loader, desc='Testing'):
                images, labels = images.to(self.device), labels.to(self.device)

                outputs = self.model(images)
                _, predicted = outputs.max(1)

                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        test_acc = 100. * correct / total
        return test_acc, np.array(all_predictions), np.array(all_labels)

    def train(self):
        """Main training loop."""
        print("\n" + "="*60)
        print(f"Starting Training - {self.model_type.upper()}")
        print("="*60)

        best_val_acc = 0.0
        best_model_path = None

        for epoch in range(self.num_epochs):
            print(f"\nEpoch {epoch+1}/{self.num_epochs}")
            print("-" * 60)

            # Train
            train_loss, train_acc = self.train_epoch()

            # Validate
            val_loss, val_acc = self.validate()

            # Update learning rate scheduler
            self.scheduler.step(val_loss)

            # Get current learning rate
            current_lr = self.optimizer.param_groups[0]['lr']

            # Save history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_acc)
            self.history['learning_rates'].append(current_lr)

            # Print epoch summary
            print(f"\nEpoch {epoch+1} Summary:")
            print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")
            print(f"  Learning Rate: {current_lr:.6f}")

            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_model_path = self.save_checkpoint(epoch, val_acc, is_best=True)
                print(f"  ✓ New best model saved! (Val Acc: {val_acc:.2f}%)")

        print("\n" + "="*60)
        print("Training Complete!")
        print(f"Best Validation Accuracy: {best_val_acc:.2f}%")
        print("="*60)

        return best_model_path

    def save_checkpoint(self, epoch, val_acc, is_best=False):
        """Save model checkpoint."""
        os.makedirs('../models/part1', exist_ok=True)

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_acc': val_acc,
            'history': self.history,
            'model_type': self.model_type,
            'config': {
                'batch_size': self.batch_size,
                'learning_rate': self.learning_rate,
                'num_epochs': self.num_epochs,
                'use_augmentation': self.use_augmentation
            }
        }

        if is_best:
            path = f'../models/part1/{self.model_type}_best.pth'
        else:
            path = f'../models/part1/{self.model_type}_epoch{epoch}.pth'

        torch.save(checkpoint, path)
        return path

    def save_history(self):
        """Save training history as JSON."""
        os.makedirs('../results/part1', exist_ok=True)
        history_path = f'../results/part1/{self.model_type}_history.json'

        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=4)

        print(f"\nTraining history saved to: {history_path}")


def main():
    """Main function to train models."""
    import argparse

    parser = argparse.ArgumentParser(description='Train Fashion-MNIST Classifier')
    parser.add_argument('--model', type=str, default='cnn', choices=['mlp', 'cnn'],
                        help='Model type: mlp or cnn')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--epochs', type=int, default=20, help='Number of epochs')
    parser.add_argument('--augment', action='store_true', help='Use data augmentation')

    args = parser.parse_args()

    # Create trainer
    trainer = Trainer(
        model_type=args.model,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        num_epochs=args.epochs,
        use_augmentation=args.augment
    )

    # Train
    best_model_path = trainer.train()

    # Save history
    trainer.save_history()

    # Test on test set
    print("\n" + "="*60)
    print("Evaluating on Test Set")
    print("="*60)
    test_acc, predictions, labels = trainer.test()
    print(f"\nTest Accuracy: {test_acc:.2f}%")

    if test_acc >= 91.0:
        print("✓ Target accuracy (≥91%) achieved!")
    else:
        print("✗ Did not reach target accuracy (≥91%)")

    print("\n" + "="*60)


if __name__ == "__main__":
    main()

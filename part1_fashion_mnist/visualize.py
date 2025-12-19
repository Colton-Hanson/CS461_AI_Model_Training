"""
Visualization Script for Fashion-MNIST Results
CS461 Final Project - Part 1

Generates:
1. Training/Validation Loss curves
2. Training/Validation Accuracy curves
3. Confusion Matrix
4. Misclassified examples
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import json
import os
from tqdm import tqdm

from models import get_model
from data_loader import FashionMNISTDataLoader


class Visualizer:
    """Generates all visualizations for Fashion-MNIST results."""

    def __init__(self, model_type='cnn'):
        """Initialize visualizer."""
        self.model_type = model_type
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.class_names = FashionMNISTDataLoader.class_names

        # Create output directory
        self.output_dir = '../results/part1'
        os.makedirs(self.output_dir, exist_ok=True)

    def load_history(self):
        """Load training history from JSON."""
        history_path = f'{self.output_dir}/{self.model_type}_history.json'
        with open(history_path, 'r') as f:
            self.history = json.load(f)
        return self.history

    def plot_loss_curves(self):
        """Plot training and validation loss curves."""
        history = self.load_history()

        plt.figure(figsize=(10, 6))
        epochs = range(1, len(history['train_loss']) + 1)

        plt.plot(epochs, history['train_loss'], 'b-', label='Training Loss', linewidth=2)
        plt.plot(epochs, history['val_loss'], 'r-', label='Validation Loss', linewidth=2)

        plt.title(f'Training and Validation Loss - {self.model_type.upper()}', fontsize=16, fontweight='bold')
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Loss', fontsize=12)
        plt.legend(fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        save_path = f'{self.output_dir}/{self.model_type}_loss_curves.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Loss curves saved to: {save_path}")
        plt.close()

    def plot_accuracy_curves(self):
        """Plot training and validation accuracy curves."""
        history = self.load_history()

        plt.figure(figsize=(10, 6))
        epochs = range(1, len(history['train_acc']) + 1)

        plt.plot(epochs, history['train_acc'], 'b-', label='Training Accuracy', linewidth=2)
        plt.plot(epochs, history['val_acc'], 'r-', label='Validation Accuracy', linewidth=2)

        plt.title(f'Training and Validation Accuracy - {self.model_type.upper()}', fontsize=16, fontweight='bold')
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Accuracy (%)', fontsize=12)
        plt.legend(fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.ylim([0, 100])
        plt.tight_layout()

        save_path = f'{self.output_dir}/{self.model_type}_accuracy_curves.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Accuracy curves saved to: {save_path}")
        plt.close()

    def get_predictions(self):
        """Get predictions on test set."""
        # Load model
        model = get_model(self.model_type, self.device)
        checkpoint = torch.load(f'../models/part1/{self.model_type}_best.pth',
                                map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()

        # Load test data
        data_loader = FashionMNISTDataLoader(batch_size=64, use_augmentation=False)
        _, _, test_loader = data_loader.get_data_loaders()

        all_predictions = []
        all_labels = []
        all_images = []

        with torch.no_grad():
            for images, labels in tqdm(test_loader, desc='Getting predictions'):
                images = images.to(self.device)
                outputs = model(images)
                _, predicted = outputs.max(1)

                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.numpy())
                all_images.extend(images.cpu().numpy())

        return np.array(all_predictions), np.array(all_labels), np.array(all_images)

    def plot_confusion_matrix(self, predictions=None, labels=None):
        """Plot confusion matrix."""
        if predictions is None or labels is None:
            predictions, labels, _ = self.get_predictions()

        # Compute confusion matrix
        cm = confusion_matrix(labels, predictions)

        # Plot
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=self.class_names,
                    yticklabels=self.class_names,
                    cbar_kws={'label': 'Count'})

        plt.title(f'Confusion Matrix - {self.model_type.upper()}', fontsize=16, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()

        save_path = f'{self.output_dir}/{self.model_type}_confusion_matrix.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to: {save_path}")
        plt.close()

        return cm

    def plot_misclassified_examples(self, num_examples=20):
        """Plot examples of misclassified images."""
        predictions, labels, images = self.get_predictions()

        # Find misclassified indices
        misclassified_idx = np.where(predictions != labels)[0]
        print(f"\nTotal misclassified: {len(misclassified_idx)} out of {len(labels)}")

        # Randomly sample misclassified examples
        if len(misclassified_idx) > num_examples:
            sample_idx = np.random.choice(misclassified_idx, num_examples, replace=False)
        else:
            sample_idx = misclassified_idx

        # Plot
        rows = 4
        cols = 5
        fig, axes = plt.subplots(rows, cols, figsize=(15, 12))
        fig.suptitle(f'Misclassified Examples - {self.model_type.upper()}',
                     fontsize=16, fontweight='bold')

        for idx, ax in enumerate(axes.flat):
            if idx < len(sample_idx):
                img_idx = sample_idx[idx]
                img = images[img_idx][0]  # First channel (grayscale)

                # Denormalize image from [-1, 1] to [0, 1]
                img = (img + 1) / 2

                ax.imshow(img, cmap='gray')
                true_label = self.class_names[labels[img_idx]]
                pred_label = self.class_names[predictions[img_idx]]

                ax.set_title(f'True: {true_label}\nPred: {pred_label}',
                             fontsize=9, color='red')
                ax.axis('off')
            else:
                ax.axis('off')

        plt.tight_layout()
        save_path = f'{self.output_dir}/{self.model_type}_misclassified.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Misclassified examples saved to: {save_path}")
        plt.close()

    def plot_correct_examples(self, num_examples=20):
        """Plot examples of correctly classified images."""
        predictions, labels, images = self.get_predictions()

        # Find correctly classified indices
        correct_idx = np.where(predictions == labels)[0]

        # Randomly sample correct examples
        sample_idx = np.random.choice(correct_idx, min(num_examples, len(correct_idx)), replace=False)

        # Plot
        rows = 4
        cols = 5
        fig, axes = plt.subplots(rows, cols, figsize=(15, 12))
        fig.suptitle(f'Correctly Classified Examples - {self.model_type.upper()}',
                     fontsize=16, fontweight='bold')

        for idx, ax in enumerate(axes.flat):
            if idx < len(sample_idx):
                img_idx = sample_idx[idx]
                img = images[img_idx][0]  # First channel (grayscale)

                # Denormalize image
                img = (img + 1) / 2

                ax.imshow(img, cmap='gray')
                label = self.class_names[labels[img_idx]]

                ax.set_title(f'{label}', fontsize=10, color='green')
                ax.axis('off')
            else:
                ax.axis('off')

        plt.tight_layout()
        save_path = f'{self.output_dir}/{self.model_type}_correct_examples.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Correct examples saved to: {save_path}")
        plt.close()

    def generate_classification_report(self):
        """Generate and save classification report."""
        predictions, labels, _ = self.get_predictions()

        report = classification_report(labels, predictions,
                                        target_names=self.class_names,
                                        digits=4)

        print("\n" + "="*60)
        print("Classification Report")
        print("="*60)
        print(report)

        # Save to file
        report_path = f'{self.output_dir}/{self.model_type}_classification_report.txt'
        with open(report_path, 'w') as f:
            f.write(report)
        print(f"\nClassification report saved to: {report_path}")

    def generate_all_visualizations(self):
        """Generate all visualizations."""
        print("\n" + "="*60)
        print(f"Generating Visualizations for {self.model_type.upper()}")
        print("="*60)

        print("\n1. Plotting loss curves...")
        self.plot_loss_curves()

        print("\n2. Plotting accuracy curves...")
        self.plot_accuracy_curves()

        print("\n3. Generating confusion matrix...")
        self.plot_confusion_matrix()

        print("\n4. Plotting misclassified examples...")
        self.plot_misclassified_examples()

        print("\n5. Plotting correct examples...")
        self.plot_correct_examples()

        print("\n6. Generating classification report...")
        self.generate_classification_report()

        print("\n" + "="*60)
        print("All visualizations complete!")
        print(f"Results saved to: {self.output_dir}")
        print("="*60)


def main():
    """Main function."""
    import argparse

    parser = argparse.ArgumentParser(description='Generate Fashion-MNIST Visualizations')
    parser.add_argument('--model', type=str, default='cnn', choices=['mlp', 'cnn'],
                        help='Model type: mlp or cnn')

    args = parser.parse_args()

    visualizer = Visualizer(model_type=args.model)
    visualizer.generate_all_visualizations()


if __name__ == "__main__":
    main()

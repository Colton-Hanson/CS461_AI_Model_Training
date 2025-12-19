"""
GUI Training Interface for Fashion-MNIST
CS461 Final Project - Part 1 (Extra Credit)

Interactive GUI for controlling training with real-time visualization.
"""

import tkinter as tk
from tkinter import ttk, messagebox
import threading
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from models import get_model
from data_loader import FashionMNISTDataLoader


class TrainingGUI:
    """GUI application for training Fashion-MNIST models."""

    def __init__(self, root):
        """Initialize GUI."""
        self.root = root
        self.root.title("Fashion-MNIST Trainer - CS461 Final Project")
        self.root.geometry("1200x800")

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.is_training = False
        self.current_epoch = 0
        self.model = None
        self.train_loader = None
        self.val_loader = None

        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': []
        }

        self._setup_ui()

    def _setup_ui(self):
        """Setup the user interface."""
        # Main container
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        # Left panel - Controls
        control_frame = ttk.LabelFrame(main_frame, text="Training Controls", padding="10")
        control_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=5, pady=5)

        # Model selection
        ttk.Label(control_frame, text="Model Type:").grid(row=0, column=0, sticky=tk.W, pady=5)
        self.model_var = tk.StringVar(value="cnn")
        model_combo = ttk.Combobox(control_frame, textvariable=self.model_var,
                                     values=["mlp", "cnn"], state="readonly", width=15)
        model_combo.grid(row=0, column=1, sticky=tk.W, pady=5)

        # Learning rate
        ttk.Label(control_frame, text="Learning Rate:").grid(row=1, column=0, sticky=tk.W, pady=5)
        self.lr_var = tk.DoubleVar(value=0.001)
        lr_scale = ttk.Scale(control_frame, from_=0.0001, to=0.01, variable=self.lr_var,
                              orient=tk.HORIZONTAL, length=200)
        lr_scale.grid(row=1, column=1, sticky=tk.W, pady=5)
        self.lr_label = ttk.Label(control_frame, text="0.001")
        self.lr_label.grid(row=1, column=2, sticky=tk.W, pady=5)
        self.lr_var.trace('w', self._update_lr_label)

        # Batch size
        ttk.Label(control_frame, text="Batch Size:").grid(row=2, column=0, sticky=tk.W, pady=5)
        self.batch_var = tk.IntVar(value=64)
        batch_combo = ttk.Combobox(control_frame, textvariable=self.batch_var,
                                     values=[32, 64, 128, 256], state="readonly", width=15)
        batch_combo.grid(row=2, column=1, sticky=tk.W, pady=5)

        # Epochs
        ttk.Label(control_frame, text="Epochs:").grid(row=3, column=0, sticky=tk.W, pady=5)
        self.epochs_var = tk.IntVar(value=15)
        epochs_spin = ttk.Spinbox(control_frame, from_=1, to=50, textvariable=self.epochs_var, width=15)
        epochs_spin.grid(row=3, column=1, sticky=tk.W, pady=5)

        # Data augmentation
        self.augment_var = tk.BooleanVar(value=False)
        augment_check = ttk.Checkbutton(control_frame, text="Use Data Augmentation",
                                         variable=self.augment_var)
        augment_check.grid(row=4, column=0, columnspan=2, sticky=tk.W, pady=5)

        # Buttons
        button_frame = ttk.Frame(control_frame)
        button_frame.grid(row=5, column=0, columnspan=3, pady=20)

        self.start_btn = ttk.Button(button_frame, text="Start Training",
                                      command=self._start_training, width=15)
        self.start_btn.grid(row=0, column=0, padx=5)

        self.stop_btn = ttk.Button(button_frame, text="Stop Training",
                                     command=self._stop_training, state=tk.DISABLED, width=15)
        self.stop_btn.grid(row=0, column=1, padx=5)

        self.step_btn = ttk.Button(button_frame, text="Train 1 Epoch",
                                     command=self._train_one_epoch, width=15)
        self.step_btn.grid(row=0, column=2, padx=5)

        # Status panel
        status_frame = ttk.LabelFrame(control_frame, text="Status", padding="10")
        status_frame.grid(row=6, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=10)

        self.status_text = tk.Text(status_frame, height=10, width=40, wrap=tk.WORD)
        self.status_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        status_scroll = ttk.Scrollbar(status_frame, command=self.status_text.yview)
        status_scroll.grid(row=0, column=1, sticky=(tk.N, tk.S))
        self.status_text['yscrollcommand'] = status_scroll.set

        # Right panel - Plots
        plot_frame = ttk.LabelFrame(main_frame, text="Training Progress", padding="10")
        plot_frame.grid(row=0, column=1, sticky=(tk.W, tk.E, tk.N, tk.S), padx=5, pady=5)

        # Create matplotlib figure
        self.fig = Figure(figsize=(8, 6))
        self.ax1 = self.fig.add_subplot(211)
        self.ax2 = self.fig.add_subplot(212)

        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self._log_status(f"Device: {self.device}")
        self._log_status("Ready to train!")

    def _update_lr_label(self, *args):
        """Update learning rate label."""
        self.lr_label.config(text=f"{self.lr_var.get():.6f}")

    def _log_status(self, message):
        """Log message to status panel."""
        self.status_text.insert(tk.END, message + "\n")
        self.status_text.see(tk.END)
        self.root.update()

    def _initialize_training(self):
        """Initialize model and data loaders."""
        self._log_status("\nInitializing training...")

        # Load data
        self._log_status(f"Loading data (batch_size={self.batch_var.get()})...")
        data_loader = FashionMNISTDataLoader(
            batch_size=self.batch_var.get(),
            validation_split=0.1,
            use_augmentation=self.augment_var.get()
        )
        self.train_loader, self.val_loader, _ = data_loader.get_data_loaders()

        # Create model
        self._log_status(f"Creating {self.model_var.get().upper()} model...")
        self.model = get_model(self.model_var.get(), self.device)

        # Setup optimizer
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.lr_var.get())

        # Reset history
        self.history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
        self.current_epoch = 0

        self._log_status("Initialization complete!")

    def _train_epoch(self):
        """Train for one epoch."""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in self.train_loader:
            if not self.is_training:
                break

            images, labels = images.to(self.device), labels.to(self.device)

            outputs = self.model(images)
            loss = self.criterion(outputs, labels)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        if total == 0:
            return 0, 0

        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100. * correct / total

        return epoch_loss, epoch_acc

    def _validate_epoch(self):
        """Validate the model."""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in self.val_loader:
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

    def _update_plots(self):
        """Update training plots."""
        self.ax1.clear()
        self.ax2.clear()

        epochs = range(1, len(self.history['train_loss']) + 1)

        # Loss plot
        self.ax1.plot(epochs, self.history['train_loss'], 'b-', label='Train Loss')
        self.ax1.plot(epochs, self.history['val_loss'], 'r-', label='Val Loss')
        self.ax1.set_xlabel('Epoch')
        self.ax1.set_ylabel('Loss')
        self.ax1.set_title('Training and Validation Loss')
        self.ax1.legend()
        self.ax1.grid(True, alpha=0.3)

        # Accuracy plot
        self.ax2.plot(epochs, self.history['train_acc'], 'b-', label='Train Acc')
        self.ax2.plot(epochs, self.history['val_acc'], 'r-', label='Val Acc')
        self.ax2.set_xlabel('Epoch')
        self.ax2.set_ylabel('Accuracy (%)')
        self.ax2.set_title('Training and Validation Accuracy')
        self.ax2.legend()
        self.ax2.grid(True, alpha=0.3)
        self.ax2.set_ylim([0, 100])

        self.fig.tight_layout()
        self.canvas.draw()

    def _train_one_epoch(self):
        """Train for one epoch (step mode)."""
        if self.model is None:
            self._initialize_training()

        self.current_epoch += 1
        self._log_status(f"\nEpoch {self.current_epoch}:")

        train_loss, train_acc = self._train_epoch()
        val_loss, val_acc = self._validate_epoch()

        self.history['train_loss'].append(train_loss)
        self.history['val_loss'].append(val_loss)
        self.history['train_acc'].append(train_acc)
        self.history['val_acc'].append(val_acc)

        self._log_status(f"  Train: Loss={train_loss:.4f}, Acc={train_acc:.2f}%")
        self._log_status(f"  Val:   Loss={val_loss:.4f}, Acc={val_acc:.2f}%")

        self._update_plots()

    def _training_loop(self):
        """Main training loop (runs in separate thread)."""
        try:
            self._initialize_training()

            for epoch in range(self.epochs_var.get()):
                if not self.is_training:
                    self._log_status("\nTraining stopped by user.")
                    break

                self.current_epoch = epoch + 1
                self._log_status(f"\nEpoch {self.current_epoch}/{self.epochs_var.get()}:")

                train_loss, train_acc = self._train_epoch()
                val_loss, val_acc = self._validate_epoch()

                self.history['train_loss'].append(train_loss)
                self.history['val_loss'].append(val_loss)
                self.history['train_acc'].append(train_acc)
                self.history['val_acc'].append(val_acc)

                self._log_status(f"  Train: Loss={train_loss:.4f}, Acc={train_acc:.2f}%")
                self._log_status(f"  Val:   Loss={val_loss:.4f}, Acc={val_acc:.2f}%")

                self._update_plots()

            if self.is_training:
                self._log_status("\n" + "="*40)
                self._log_status("Training Complete!")
                best_val_acc = max(self.history['val_acc'])
                self._log_status(f"Best Validation Accuracy: {best_val_acc:.2f}%")

        except Exception as e:
            self._log_status(f"\nError during training: {str(e)}")

        finally:
            self.is_training = False
            self.start_btn.config(state=tk.NORMAL)
            self.stop_btn.config(state=tk.DISABLED)

    def _start_training(self):
        """Start training in separate thread."""
        if self.is_training:
            return

        self.is_training = True
        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)

        # Run training in separate thread
        training_thread = threading.Thread(target=self._training_loop)
        training_thread.daemon = True
        training_thread.start()

    def _stop_training(self):
        """Stop training."""
        if self.is_training:
            self.is_training = False
            self._log_status("\nStopping training...")


def main():
    """Main function to run GUI."""
    root = tk.Tk()
    app = TrainingGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()

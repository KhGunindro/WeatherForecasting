import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

def plot_correlation_matrix(df: pd.DataFrame, figsize=(10, 8)):
    """Plot heatmap of correlations between features."""
    plt.figure(figsize=figsize)
    corr = df.corr()
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Feature Correlation Matrix")
    plt.tight_layout()
    plt.show()

def plot_training_loss(train_losses, val_losses=None):
    """Plot training and validation loss curves."""
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label="Train Loss", linewidth=2)
    if val_losses:
        plt.plot(val_losses, label="Validation Loss", linewidth=2)
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title("Training Loss Curve")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def plot_predictions(y_true, y_pred, title="Model Predictions vs True Values"):
    """Plot true vs predicted time series."""
    plt.figure(figsize=(10, 5))
    plt.plot(y_true, label="True", linewidth=2)
    plt.plot(y_pred, label="Predicted", linestyle="--", linewidth=2)
    plt.xlabel("Time Step")
    plt.ylabel("Target Value")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def plot_residuals(y_true, y_pred):
    """Plot residuals distribution."""
    residuals = np.array(y_true) - np.array(y_pred)
    plt.figure(figsize=(8, 5))
    sns.histplot(residuals, kde=True, color="orange")
    plt.title("Residuals Distribution")
    plt.xlabel("Prediction Error")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

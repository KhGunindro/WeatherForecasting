"""
Main pipeline script for Weather Forecasting using RNN (LSTM)
Author: Khuraijam Gunindro
Project: weather_forecasting_rnn
"""

import numpy as np
import torch
from pathlib import Path
import yaml

# ─── Import internal modules ────────────────────────────────────────────────
from src.data.data_loader import load_data
from src.data.preprocess import preprocess_data
from src.models.lstm_model import LSTMModel
from src.models.trainer import train_model
from src.evaluation.metrics import evaluate_regression, print_metrics
from src.visualization.plots import (
    plot_predictions,
    plot_residuals,
    plot_training_loss,
    plot_correlation_matrix,
)
from src.utils.logger import setup_logger


# ─── Utility Functions ──────────────────────────────────────────────────────
def load_config(path: str = "src/config/config.yaml") -> dict:
    """Load YAML configuration file."""
    with open(path, "r") as file:
        return yaml.safe_load(file)


# ─── Main Pipeline ─────────────────────────────────────────────────────────
def main():
    # ─── Load Configuration ────────────────────────────────────────────────
    config = load_config()
    data_cfg = config["data"]
    model_cfg = config["model"]
    train_cfg = config["training"]
    paths_cfg = config["paths"]

    # ─── Setup Logger ─────────────────────────────────────────────────────
    logger = setup_logger(paths_cfg["logs_dir"], "training.log")
    logger.info("Starting Weather Forecasting RNN pipeline...")

    # ─── Load Data ────────────────────────────────────────────────────────
    raw_data_path = Path(data_cfg["path_processed"]) / "jena_climate_2009_2016_processed.csv"
    df = load_data(str(raw_data_path))
    logger.info(f"Loaded data: shape {df.shape}")

    # ─── Correlation Plot ─────────────────────────────────────────────────
    logger.info("Plotting correlation matrix...")
    plot_correlation_matrix(df)

    # ─── Preprocess Data ──────────────────────────────────────────────────
    logger.info("Preprocessing data...")
    df_processed, scaler = preprocess_data(df, target_col=data_cfg["target_column"])
    logger.info(f"Preprocessing complete: shape {df_processed.shape}")

    # ─── Prepare Sequences for RNN ────────────────────────────────────────
    logger.info("Preparing sequences for RNN model...")
    X = df_processed.drop(columns=[data_cfg["target_column"]]).values
    y = df_processed[data_cfg["target_column"]].values

    # Reshape data into (samples, timesteps, features_per_timestep)
    # NOTE: Adjust timesteps according to your dataset (e.g., 10)
    timesteps = 10
    feature_dim = X.shape[1]
    num_samples = len(X) // timesteps
    X = X[: num_samples * timesteps].reshape(num_samples, timesteps, feature_dim)
    y = y[:num_samples].reshape(num_samples, 1)

    logger.info(f"Training data prepared: X={X.shape}, y={y.shape}")

    # ─── Initialize Model ─────────────────────────────────────────────────
    model = LSTMModel(
        input_size=feature_dim,
        hidden_size=model_cfg["hidden_size"],
        num_layers=model_cfg["num_layers"],
        output_size=model_cfg["output_size"],
        dropout=model_cfg["dropout"],
    )

    logger.info(f"Initialized model: {model_cfg['type']}")

    # ─── Train Model ──────────────────────────────────────────────────────
    logger.info("Starting model training...")
    trained_model = train_model(
        model,
        X_train=X,
        y_train=y,
        epochs=train_cfg["epochs"],
        batch_size=train_cfg["batch_size"],
        lr=train_cfg["learning_rate"],
    )

    # Optional: Plot training loss if trainer returns history
    # plot_training_loss(train_losses)

    # ─── Generate Predictions (dummy for now) ─────────────────────────────
    logger.info("Generating predictions...")
    model.eval()
    with torch.no_grad():
        y_pred = trained_model(torch.tensor(X, dtype=torch.float32)).numpy().flatten()

    # ─── Evaluate ─────────────────────────────────────────────────────────
    logger.info("Evaluating model performance...")
    metrics = evaluate_regression(y.flatten(), y_pred)
    print_metrics(metrics)
    logger.info(f"Evaluation metrics: {metrics}")

    # ─── Visualization ───────────────────────────────────────────────────
    logger.info("Plotting predictions and residuals...")
    plot_predictions(y, y_pred, title="Predicted vs Actual Temperature")
    plot_residuals(y, y_pred)

    # ─── Save Model Checkpoint ────────────────────────────────────────────
    models_dir = Path(paths_cfg["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "lstm_model.pt"
    torch.save(trained_model.state_dict(), model_path)
    logger.info(f"Model saved to {model_path}")

    logger.success("Pipeline completed successfully!")


# ─── Entry Point ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()

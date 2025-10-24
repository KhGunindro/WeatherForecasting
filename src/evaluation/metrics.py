import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def evaluate_regression(y_true, y_pred):
    """Compute key regression metrics for model evaluation."""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)

    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2_Score": r2
    }

def print_metrics(metrics: dict):
    """Nicely print metrics in formatted output."""
    print("\nModel Evaluation Metrics")
    print("-" * 40)
    for k, v in metrics.items():
        print(f"{k:10s}: {v:.4f}")
    print("-" * 40)

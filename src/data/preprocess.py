import pandas as pd
from sklearn.preprocessing import StandardScaler

def preprocess_data(df: pd.DataFrame, target_col: str):
    """Handle missing values, scale features."""
    features = df.drop(columns=[target_col])
    target = df[target_col]

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)
    scaled_df = pd.DataFrame(scaled_features, columns=features.columns)
    scaled_df[target_col] = target.values
    return scaled_df, scaler

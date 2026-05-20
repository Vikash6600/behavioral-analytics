import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from typing import List, Tuple

class Preprocessor:
    """
    Handles Windowing and Normalization of behavioral sequences.
    """
    def __init__(self, window_size=5):
        self.window_size = window_size
        self.scaler = MinMaxScaler()
        self.fitted = False
        
    def create_sliding_windows(self, features: pd.DataFrame, targets: pd.Series = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Converts DataFrame into 3D array (Samples, Window, Features).
        Returns: (X_seq, y_seq, indices)
        """
        data_values = features.values
        X, y, indices = [], [], []
        
        has_targets = targets is not None
        target_values = targets.values if has_targets else None
        
        for i in range(len(data_values) - self.window_size):
            X.append(data_values[i : i + self.window_size])
            if has_targets:
                # Target is the label of the last item in window, or next item?
                # Usually for classification of the 'period', we use the last item's label
                y.append(target_values[i + self.window_size - 1])
            indices.append(i + self.window_size - 1)
            
        return np.array(X), np.array(y) if has_targets else None, np.array(indices)

    def normalize(self, df: pd.DataFrame, fit=True) -> pd.DataFrame:
        """Scales numerical features to [0, 1]."""
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        if fit:
            df[numerical_cols] = self.scaler.fit_transform(df[numerical_cols])
            self.fitted = True
        else:
            if not self.fitted:
                raise ValueError("Scaler not fitted yet.")
            df[numerical_cols] = self.scaler.transform(df[numerical_cols])
        return df

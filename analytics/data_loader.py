import pandas as pd
import numpy as np
from typing import Tuple, List, Dict

REQUIRED_COLUMNS = [
    'timestamp', 
    'app_name', 
    'session_duration', 
    'scroll_count', 
    'interaction_count', 
    'time_gap', 
    'night_usage'
]

class DataLoader:
    """
    Handles loading, validation, and basic preprocessing of user behavioral datasets.
    """
    
    @staticmethod
    def load_file(filepath: str) -> pd.DataFrame:
        """Loads CSV or Excel file."""
        if filepath.endswith('.csv'):
            return pd.read_csv(filepath)
        elif filepath.endswith(('.xls', '.xlsx')):
            return pd.read_excel(filepath)
        else:
            raise ValueError("Unsupported file format. Please use CSV or Excel.")

    @staticmethod
    def validate_schema(df: pd.DataFrame) -> pd.DataFrame:
        """
        Validates column existence and types.
        Renames similar columns if found, otherwise raises error.
        """
        # Normalize column names lower case
        df.columns = [c.lower().strip().replace(' ', '_') for c in df.columns]
        
        # Check missing
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Dataset missing required columns: {missing}")
            
        # Type enforcement
        try:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df['session_duration'] = pd.to_numeric(df['session_duration'], errors='coerce')
            df['scroll_count'] = pd.to_numeric(df['scroll_count'], errors='coerce')
            df['interaction_count'] = pd.to_numeric(df['interaction_count'], errors='coerce')
            df['night_usage'] = df['night_usage'].astype(int)
        except Exception as e:
            raise ValueError(f"Data type conversion failed: {str(e)}")
            
        # Drop rows with critical missing values
        return df.dropna(subset=['timestamp', 'session_duration'])

    @staticmethod
    def sort_and_clean(df: pd.DataFrame) -> pd.DataFrame:
        """Ensures temporal order and removes anomalies."""
        df = df.sort_values('timestamp').reset_index(drop=True)
        # Remove impossible durations
        df = df[df['session_duration'] > 0]
        return df

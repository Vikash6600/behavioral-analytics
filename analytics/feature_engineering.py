import pandas as pd
import numpy as np
from scipy.stats import entropy

class BehavioralFeatureEngineer:
    """
    Computes rigorous behavioral metrics from raw session logs.
    """
    
    def calculate_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Computes the 10 Mandatory Features + others.
        Input: DataFrame with standard columns.
        Output: Feature matrix DataFrame.
        """
        # Ensure raw inputs
        df = df.copy()
        
        # 1. Average Session Duration (Windowed, but here we do per-row relative to history or just raw? 
        # The prompt implies we engineer features that are then windowed. 
        # Let's compute these as 'instantaneous' or 'rolling' features where possible, 
        # but for the deep learning model, raw inputs are good.
        # However, for the 'Compare to Baseline' requirement, aggregated features are needed.
        # We will compute these as Rolling features to maintain temporal sequence for LSTM.
        
        rolling_win = 5
        
        # 1. Rolling Avg Duration
        df['roll_avg_duration'] = df['session_duration'].rolling(window=rolling_win, min_periods=1).mean()
        
        # 2. Session Frequency (Approximate as 1 / time_gap)
        # Avoid div/0
        df['session_freq'] = 1.0 / (df['time_gap'].replace(0, 0.1) / 3600.0) # Sessions per hour rate
        
        # 3. Scrolling Intensity (Scrolls per second)
        df['scroll_intensity'] = df['scroll_count'] / df['session_duration'].replace(0, 1)
        
        # 4. Interaction Density (Interactions per second)
        df['interaction_density'] = df['interaction_count'] / df['session_duration'].replace(0, 1)
        
        # 5. Session Gap Variance (Rolling Variance of time gaps)
        df['gap_variance'] = df['time_gap'].rolling(window=rolling_win, min_periods=1).var().fillna(0)
        
        # 6. Night Usage Ratio (Already binary 'night_usage', but let's make it a rolling ratio)
        df['roll_night_ratio'] = df['night_usage'].rolling(window=rolling_win, min_periods=1).mean()
        
        # 7. Usage Burst Score
        # Defined as multiple short sessions (<60s) with short gaps (<300s)
        # We'll make a continuous score: (1/duration) * (1/gap) normalized
        burst_metric = (1.0 / (df['session_duration']+1)) * (1.0 / (df['time_gap']+1))
        df['burst_score'] = (burst_metric - burst_metric.min()) / (burst_metric.max() - burst_metric.min() + 1e-9)
        
        # 8. Time of Day Distribution (Entropy over rolling window)
        # We need categorical bins for TOD to compute entropy.
        # Hour bins: 0-6, 6-12, 12-18, 18-24
        df['hour'] = df['timestamp'].dt.hour
        df['tod_bin'] = pd.cut(df['hour'], bins=[0, 6, 12, 18, 24], labels=[0, 1, 2, 3], include_lowest=True)
        # Rolling Entropy is hard to vectorized efficiently, using a simplified distinct count or variability approximation
        # Proxy: std dev of hour in window
        df['tod_entropy_proxy'] = df['hour'].rolling(window=rolling_win, min_periods=1).std().fillna(0)
        
        # 9. App Revisit Entropy (Diversity of apps used in window)
        # Factorize locally for this feature
        app_codes, _ = pd.factorize(df['app_name'])
        # Use pandas Series to enable rolling
        app_codes_series = pd.Series(app_codes, index=df.index)
        df['app_diversity'] = app_codes_series.rolling(window=rolling_win, min_periods=1).apply(lambda x: len(np.unique(x)))
        
        # 10. Peak Window Flag
        # If current time is in user's historical 'Peak' usage hour. 
        # Simple implementation: Is this session in a 'high usage' hour (18-23 typically)?
        # Let's make it data driven: rolling volume of duration
        recent_volume = df['session_duration'].rolling(window=10, min_periods=1).sum()
        df['peak_window_score'] = recent_volume / (recent_volume.max() + 1e-9)
        
        # Cleanup
        feature_cols = [
            'roll_avg_duration', 'session_freq', 'scroll_intensity', 'interaction_density',
            'gap_variance', 'roll_night_ratio', 'burst_score', 'tod_entropy_proxy',
            'app_diversity', 'peak_window_score', 'night_usage', 'session_duration'
        ]
        
        return df[feature_cols].fillna(0)

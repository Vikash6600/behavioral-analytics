"""
analytics/features.py
---------------------
Feature engineering for the Behavioral Analytics System.

Two classes:
  - FeatureEngineer: original class for the legacy /api/input endpoint (unchanged)
  - StreamingFeatureStore: stateful rolling-window features for the new /api/stream_input endpoint
"""
import pandas as pd
import numpy as np
from collections import deque
from datetime import datetime
from typing import Dict, List, Any

# ─── Legacy feature list (original endpoint) ───────────────────────────────
FEATURE_COLUMNS = [
    "session_duration", "scrolling_frequency", "content_switch_speed",
    "interaction_count", "pause_duration", "hour_of_day",
    "scrolls_per_min", "avg_view_time", "engagement_ratio",
    "continuous_usage", "hour_sin", "hour_cos"
]

# ─── Streaming feature list (new endpoint) ─────────────────────────────────
STREAM_FEATURE_COLUMNS = [
    "screen_time_minutes",
    "interaction_count",
    "rolling_avg_screen_time_7d",
    "daily_interaction_velocity",
    "late_night_usage_flag",
    "hour_of_day",
]


# ═══════════════════════════════════════════════════════════════════════════
# Original feature engineer — keeps the old endpoint working
# ═══════════════════════════════════════════════════════════════════════════
class FeatureEngineer:
    def transform_single(self, raw: Dict) -> Dict:
        sd  = max(1e-6, float(raw.get("session_duration", 1)))
        sf  = max(0.0,  float(raw.get("scrolling_frequency", 0)))
        css = max(1e-6, float(raw.get("content_switch_speed", 1)))
        ic  = max(0.0,  float(raw.get("interaction_count", 0)))
        pdur = max(0.0, float(raw.get("pause_duration", 0)))
        hod  = int(raw.get("hour_of_day", 12)) % 24
        spm  = sf / sd
        avt  = css + pdur
        er   = ic / max(1.0, sf)
        cu   = sd
        hour_rad = 2 * np.pi * (hod / 24.0)
        return {
            "session_duration": sd,
            "scrolling_frequency": sf,
            "content_switch_speed": css,
            "interaction_count": ic,
            "pause_duration": pdur,
            "hour_of_day": hod,
            "scrolls_per_min": spm,
            "avg_view_time": avt,
            "engagement_ratio": er,
            "continuous_usage": cu,
            "hour_sin": np.sin(hour_rad),
            "hour_cos": np.cos(hour_rad),
        }

    def transform_batch_df(self, df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        d["session_duration"]     = d["session_duration"].clip(lower=1e-6)
        d["content_switch_speed"] = d["content_switch_speed"].clip(lower=1e-6)
        d["scrolls_per_min"]      = d["scrolling_frequency"] / d["session_duration"]
        d["avg_view_time"]        = d["content_switch_speed"] + d["pause_duration"]
        d["engagement_ratio"]     = d["interaction_count"] / (d["scrolling_frequency"].clip(lower=1.0))
        d["continuous_usage"]     = d["session_duration"]
        d["hour_of_day"]          = d["hour_of_day"].astype(int) % 24
        hour_rad = 2 * np.pi * (d["hour_of_day"] / 24.0)
        d["hour_sin"] = np.sin(hour_rad)
        d["hour_cos"] = np.cos(hour_rad)
        return d[FEATURE_COLUMNS].reset_index(drop=True)


# ═══════════════════════════════════════════════════════════════════════════
# Stateful streaming feature store — powers the new /api/stream_input endpoint
# ═══════════════════════════════════════════════════════════════════════════
class StreamingFeatureStore:
    """
    In-memory stateful store that maintains a rolling window of events per user.

    For each incoming event it computes:
      - rolling_avg_screen_time_7d       : mean screen_time_minutes over last WINDOW events
      - daily_interaction_velocity       : current interactions / mean past interactions (capped)
      - late_night_usage_flag            : 1 if hour ∈ [22, 23, 0, 1, 2, 3, 4], else 0
      - hour_of_day                      : extracted from timestamp
      - screen_time_minutes              : raw value from event
      - interaction_count                : raw value from event
    """

    WINDOW = 7 * 5  # ~7 days worth of typical events per user (adjustable)

    def __init__(self):
        # Per-user deques: {user_id: deque([{screen_time, interactions, hour}, ...])}
        self._history: Dict[str, deque] = {}

    def _get_hour(self, timestamp_str: str) -> int:
        """Parse timestamp string and return hour-of-day (0-23)."""
        try:
            dt = datetime.fromisoformat(str(timestamp_str))
            return dt.hour
        except Exception:
            return 12  # fallback midday

    def update(self, user_id: str, event: Dict[str, Any]) -> Dict[str, float]:
        """
        Update rolling state for `user_id` with the new event and return
        an enriched feature dict ready for model inference.

        Args:
            user_id:  User identifier string
            event:    Raw event dict with keys:
                        timestamp, app_name, screen_time_minutes, interaction_count

        Returns:
            Dict with keys matching STREAM_FEATURE_COLUMNS
        """
        screen_time   = max(0.0, float(event.get("screen_time_minutes", 0)))
        interactions  = max(0,   int(event.get("interaction_count", 0)))
        hour          = self._get_hour(event.get("timestamp", ""))

        # Initialise per-user deque on first event
        if user_id not in self._history:
            self._history[user_id] = deque(maxlen=self.WINDOW)

        history = self._history[user_id]

        # ── Derived features from history ───────────────────────────────
        if len(history) > 0:
            past_screen_times  = [r["screen_time_minutes"] for r in history]
            past_interactions  = [r["interaction_count"]   for r in history]

            rolling_avg_screen   = float(np.mean(past_screen_times))
            avg_past_interactions = float(np.mean(past_interactions)) if np.mean(past_interactions) > 0 else 1.0
            interaction_velocity  = min(interactions / avg_past_interactions, 10.0)  # cap at 10×
        else:
            # First event: no history yet, use neutral defaults
            rolling_avg_screen   = screen_time
            interaction_velocity  = 1.0

        late_night_flag = 1 if hour in {22, 23, 0, 1, 2, 3, 4} else 0

        # ── Persist this event into history ─────────────────────────────
        history.append({
            "screen_time_minutes": screen_time,
            "interaction_count":   interactions,
            "hour":                hour,
        })

        return {
            "screen_time_minutes":      screen_time,
            "interaction_count":        float(interactions),
            "rolling_avg_screen_time_7d": rolling_avg_screen,
            "daily_interaction_velocity": interaction_velocity,
            "late_night_usage_flag":    float(late_night_flag),
            "hour_of_day":              float(hour),
        }

    def get_user_history(self, user_id: str) -> List[Dict]:
        """Return raw history buffer for a user (for debugging)."""
        if user_id not in self._history:
            return []
        return list(self._history[user_id])

    def clear_user(self, user_id: str) -> None:
        """Flush a user's rolling window (e.g., after long inactivity)."""
        self._history.pop(user_id, None)

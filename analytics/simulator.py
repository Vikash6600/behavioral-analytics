import random
import math
import pandas as pd
from datetime import datetime
from typing import Dict, Tuple

class BehaviorSimulator:
    def __init__(self, seed: int = 42):
        random.seed(seed)

    def generate(self) -> Dict:
        # Synthetic behavior parameters
        session_duration = max(1, int(random.gauss(18, 8)))  # minutes
        scrolling_frequency = max(1, int(random.gauss(120, 60)))  # scrolls per session
        content_switch_speed = max(0.5, random.gauss(3.5, 1.2))  # seconds to switch
        interaction_count = max(0, int(random.gauss(15, 10)))  # likes/comments
        pause_duration = max(0, random.gauss(6, 3))  # seconds paused while viewing
        hour_of_day = random.randint(0, 23)
        return {
            "session_duration": session_duration,
            "scrolling_frequency": scrolling_frequency,
            "content_switch_speed": content_switch_speed,
            "interaction_count": interaction_count,
            "pause_duration": pause_duration,
            "hour_of_day": hour_of_day,
            "timestamp": datetime.utcnow().isoformat()
        }

    def validate_or_default(self, data: Dict) -> Dict:
        d = self.generate()
        for k in [
            "session_duration", "scrolling_frequency", "content_switch_speed",
            "interaction_count", "pause_duration", "hour_of_day"
        ]:
            if k in data and data[k] is not None:
                d[k] = data[k]
        return d

    def generate_dataset(self, n: int = 1000) -> Tuple[pd.DataFrame, pd.Series]:
        rows = [self.generate() for _ in range(n)]
        df = pd.DataFrame(rows)
        # Label: excessive usage risk based on heuristic
        # Higher risk at late hours, long sessions, high scrolling, fast switching (low view time), low pauses
        score = (
            (df.session_duration / 20.0) +
            (df.scrolling_frequency / 200.0) +
            (3.5 / (df.content_switch_speed + 1e-6)) +
            (0.5 - (df.pause_duration / 12.0)) +
            (df.hour_of_day.apply(lambda h: 1.0 if (h >= 23 or h <= 5) else 0.3))
        )
        # Interaction can cut both ways; moderate interactions reduce risk slightly
        score -= (df.interaction_count.clip(0, 30) / 200.0)
        # Normalize and threshold
        thresh = score.median()
        y = (score > thresh).astype(int)
        return df, y

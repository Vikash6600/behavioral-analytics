"""
Generate a realistic simulated streaming dataset for the new pipeline.
Columns: user_id, timestamp, app_name, screen_time_minutes, interaction_count
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import os

random.seed(42)
np.random.seed(42)

APPS = ["TikTok", "Instagram", "YouTube", "Facebook", "Twitter", "LinkedIn", "Snapchat"]
USER_IDS = [f"user_{i:03d}" for i in range(1, 51)]  # 50 users

HIGH_RISK_APPS = {"TikTok", "Instagram", "Snapchat"}

records = []

for user_id in USER_IDS:
    # Each user gets a different usage profile
    profile = random.choice(["heavy", "moderate", "light"])
    base_screen = {"heavy": 60, "moderate": 30, "light": 10}[profile]
    base_interactions = {"heavy": 150, "moderate": 70, "light": 20}[profile]

    # Generate 30 days × 3-8 events per day
    start_date = datetime(2024, 1, 1, 0, 0, 0)
    for day_offset in range(30):
        day = start_date + timedelta(days=day_offset)
        n_events = random.randint(3, 8)
        for _ in range(n_events):
            app = random.choice(APPS)
            # Heavy users favor high-risk apps
            if profile == "heavy" and random.random() < 0.6:
                app = random.choice(list(HIGH_RISK_APPS))
            # Late-night usage is more common for heavy users
            if profile == "heavy":
                hour = random.choices(
                    range(24),
                    weights=[1]*6 + [2]*12 + [4]*4 + [5]*2, k=1
                )[0]
            else:
                hour = random.choices(
                    range(24),
                    weights=[1]*6 + [4]*12 + [2]*4 + [1]*2, k=1
                )[0]
            minute = random.randint(0, 59)
            ts = day.replace(hour=hour, minute=minute)

            noise = np.random.normal(0, 0.2)
            screen_time = max(1, round(base_screen * (1 + noise) * (1.3 if app in HIGH_RISK_APPS else 1.0), 1))
            interactions = max(0, int(base_interactions * (1 + noise) * (1.2 if app in HIGH_RISK_APPS else 1.0)))

            records.append({
                "user_id": user_id,
                "timestamp": ts.strftime("%Y-%m-%dT%H:%M:%S"),
                "app_name": app,
                "screen_time_minutes": screen_time,
                "interaction_count": interactions
            })

df = pd.DataFrame(records)
df = df.sort_values("timestamp").reset_index(drop=True)

out_path = os.path.join("data", "app_usage_data.csv")
os.makedirs("data", exist_ok=True)
df.to_csv(out_path, index=False)
print(f"[OK] Generated {len(df)} records for {len(USER_IDS)} users -> {out_path}")
print(df.head())

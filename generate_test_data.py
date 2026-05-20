import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

def generate_research_dataset(num_sessions=2000, output_file='research_data.csv'):
    print(f"Generating {num_sessions} sessions...")
    
    apps = ['Instagram', 'TikTok', 'Twitter', 'YouTube', 'Facebook', 'Snapchat', 'LinkedIn', 'WhatsApp', 'Reddit', 'Pinterest']
    
    data = []
    
    current_time = datetime.now() - timedelta(days=60)
    
    # Simulate a user becoming addicted over time
    addiction_factor = 0.0
    
    for i in range(num_sessions):
        # Time gap
        if random.random() < (0.3 + addiction_factor * 0.4):
            # Short gap (burst)
            gap = random.randint(10, 300)
        else:
            # Long gap
            gap = random.randint(300, 7200) # up to 2 hours
            
        current_time += timedelta(seconds=gap)
        
        # App
        app = random.choices(apps, weights=[0.2, 0.25, 0.15, 0.15, 0.05, 0.1, 0.02, 0.05, 0.02, 0.01])[0]
        
        # Duration
        base_duration = random.randint(30, 600)
        if app in ['TikTok', 'Instagram', 'YouTube']:
            duration = base_duration * (1.0 + addiction_factor) * random.uniform(0.8, 2.0)
        else:
            duration = base_duration * random.uniform(0.5, 1.2)
            
        # Night usage? (12AM - 6AM)
        hour = current_time.hour
        night_usage = 1 if 0 <= hour < 6 else 0
        
        # Interaction metrics
        scroll_count = int(duration * random.uniform(0.1, 0.5)) if app in ['TikTok', 'Instagram'] else int(duration * 0.05)
        interaction_count = int(duration * random.uniform(0.01, 0.1))
        
        data.append({
            'timestamp': current_time,
            'app_name': app,
            'session_duration': int(duration),
            'scroll_count': scroll_count,
            'interaction_count': interaction_count,
            'time_gap': gap,
            'night_usage': night_usage,
            # Target generation (Excessive vs Normal)
            # Simple logic for ground truth: Night usage OR Duration > 30mins OR Burst
            'is_excessive': 1 if (night_usage or duration > 1800 or (gap < 60 and duration > 60)) else 0
        })
        
        # Increase addiction over time
        if i > num_sessions // 2:
            addiction_factor = min(0.8, addiction_factor + 0.001)

    df = pd.DataFrame(data)
    df.to_csv(output_file, index=False)
    print(f"Saved to {output_file}")
    return df

if __name__ == "__main__":
    generate_research_dataset()

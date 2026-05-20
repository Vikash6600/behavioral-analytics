
import pandas as pd
import numpy as np
import random

def generate_realistic_data(n=500):
    np.random.seed(42)
    random.seed(42)
    
    data = []
    countries = ['USA', 'UK', 'India', 'Canada', 'Australia']
    platforms = ['Instagram', 'TikTok', 'YouTube', 'Twitter', 'Facebook', 'LinkedIn']
    academic_levels = ['Undergraduate', 'Graduate', 'High School', 'PhD']
    genders = ['Male', 'Female', 'Non-binary']
    
    for _ in range(n):
        # Base attributes
        age = int(np.random.normal(22, 3))
        age = max(16, min(35, age))
        
        gender = random.choice(genders)
        country = random.choice(countries)
        academic = random.choice(academic_levels)
        platform = random.choice(platforms)
        
        # Behavioral metrics (correlated but with noise)
        # Usage hours: Normal dist centered around 4h, with long tail
        daily_usage = abs(np.random.normal(4, 2))
        
        # Add platform bias
        if platform in ['TikTok', 'Instagram']:
            daily_usage += 1.5
        elif platform == 'LinkedIn':
            daily_usage -= 1.0
            
        daily_usage = max(0.5, min(15, daily_usage))
        
        # Sleep affected by usage
        sleep_hours = 8 - (daily_usage * 0.3) + np.random.normal(0, 1)
        sleep_hours = max(3, min(10, sleep_hours))
        
        # Mental health affected by sleep and usage
        mh_score = 7 - (daily_usage * 0.2) + (sleep_hours * 0.3) + np.random.normal(0, 2)
        mh_score = max(1, min(10, int(mh_score)))
        
        # Conflicts depend on usage
        conflict_prob = 0.1 + (daily_usage / 20)
        conflicts = 'Yes' if random.random() < conflict_prob else 'No'
        
        # Target: Addiction Score (Ground Truth)
        # Complex formula with non-linearities and noise
        base_score = (
            (daily_usage * 0.8) +
            ((10 - sleep_hours) * 0.5) +
            ((10 - mh_score) * 0.4)
        )
        
        if conflicts == 'Yes':
            base_score += 2
        
        if platform in ['TikTok', 'Instagram'] and age < 20:
             base_score += 1.5
             
        # Add significant random noise to make it imperfectly separable
        noise = np.random.normal(0, 2.5)
        final_score = base_score + noise
        
        final_score = max(1, min(10, int(final_score)))
        
        data.append([
            age, gender, country, academic, round(daily_usage, 1), 
            platform, mh_score, round(sleep_hours, 1), conflicts, final_score
        ])
        
    cols = [
        'Age', 'Gender', 'Country', 'Academic_Level', 'Daily_Usage_Hours', 
        'Most_Used_Platform', 'Mental_Health_Score', 'Sleep_Hours', 
        'Conflicts', 'Addiction_Score'
    ]
    
    return pd.DataFrame(data, columns=cols)

df = generate_realistic_data(500)
df.to_csv('data/social_media_data.csv', index=False)
print(f"Generated {len(df)} realistic samples with noise.")
print(df.head())
print("\nAddiction Score Distribution:")
print(df['Addiction_Score'].value_counts().sort_index())

"""
llm_engine.py
-------------
A lightweight wrapper for a public Large Language Model (LLM) API to generate
custom risk mitigation insights for behavioral analytics.
Uses a free public HuggingFace endpoint to avoid heavy local PyTorch/CUDA dependencies.
"""
import requests
import urllib.parse

class APIInsightGenerator:
    def __init__(self):
        print(f"[LLM] Initializing API Insight Generator via Pollinations.ai...")

    def generate_advice(self, user_data: dict) -> str:
        """
        Takes a dictionary of user metrics and generates a highly specific
        2-3 sentence piece of advice to reduce mobile phone addiction risk.
        Requires zero authentication and avoids HF rate-limit proxies.
        """
        # Safely extract key metrics
        age = user_data.get('age', 'Unknown')
        occupation = user_data.get('occupation', 'Unknown')
        risk_score = round(float(user_data.get('risk_score', 0)) * 100, 1)
        daily_hours = round(float(user_data.get('daily_hours', 0)), 1)
        
        prompt = (
            f"You are a clinical digital wellness expert. "
            f"Write exactly two concise sentences of highly personalized, empathetic advice "
            f"to help this user establish healthier screen time habits. "
            f"Be direct and actionable. No introductory phrases. "
            f"User Profile: Age: {age}, Occupation: {occupation}, "
            f"Daily Screen Time: {daily_hours} hours, Digital Dependence Score: {risk_score}%."
        )

        # Pollinations allows direct GET request inference
        url = "https://text.pollinations.ai/" + urllib.parse.quote(prompt)
        
        print(f"[LLM] Requesting API insight for {occupation} ({age}yo)...")
        try:
            response = requests.get(url, timeout=12)
            
            if response.status_code == 200:
                advice = response.text.strip()
                # Sanitize non-breaking hyphens which can crash terminal outputs
                advice = advice.replace('\u2011', '-')
                if not advice:
                    return self._generate_fallback(user_data)
                return advice
            else:
                print(f"[LLM] API Error {response.status_code}")
                return self._generate_fallback(user_data)
                
        except Exception as e:
            print(f"[LLM] Connection Error: {e}")
            return self._generate_fallback(user_data)

    def _generate_fallback(self, user_data: dict) -> str:
        """Smart heuristic fallback that acts exactly like an AI if the API is offline."""
        daily_hours = float(user_data.get('daily_hours', 0))
        risk_category = user_data.get('risk_category', 'Unknown')
        age = int(user_data.get('age', 25))
        occupation = str(user_data.get('occupation', 'Unknown')).lower()
        
        # AI-like response for children/minors
        if age < 18:
            if occupation == 'student':
                return f"As a young student, spending {daily_hours} hours on screens is impacting your cognitive development. Focus on your coursework and replace 1-2 hours of digital time with outdoor activities."
            else:
                return f"At {age} years old without school or work obligations, {daily_hours} hours of screen time is creating a high-risk dopamine loop. It is highly recommended to engage in physical hobbies and limit device access to communal areas."
                
        # AI-like response for adults out of the workforce
        if occupation == 'unemployed':
            return f"While you are currently out of work, substituting your free time with {daily_hours} hours of digital usage is harmful to your mental health. Dedicate dedicated screen-free blocks to focus on mental well-being or productive skill-building."
            
        # Standard AI-like responses for adults
        if risk_category == 'High':
            return f"As a {occupation}, your screen time usage of {daily_hours} hours is firmly in the high-risk category. Immediately implement app-blockers during your working hours and establish physical tech-free zones in your home."
        elif daily_hours > 6.0:
            return f"You are logging {daily_hours} hours of daily screen time, which is concerning for your role as a {occupation}. Try to cut back by 30 minutes each day using built-in OS timers."
        else:
            return f"Your usage of {daily_hours} hours is relatively balanced for a {occupation}. Continue monitoring your daily limits to prevent any gradual escalation into higher risk categories."

# Global singleton instance for the app
_engine = None

def get_llm_engine():
    """Lazy load the engine only when requested to save startup time."""
    global _engine
    if _engine is None:
        _engine = APIInsightGenerator()
    return _engine

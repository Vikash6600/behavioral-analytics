from analytics.llm_engine import get_llm_engine

engine = get_llm_engine()

data1 = {
    'age': 12,
    'occupation': 'Unemployed',
    'daily_hours': 4.4,
    'risk_score': 0.845,
    'risk_category': 'High'
}
data2 = {
    'age': 30,
    'occupation': 'Unemployed',
    'daily_hours': 8.0,
    'risk_score': 0.90,
    'risk_category': 'High'
}

print("--- Testing API Endpoint ---")
print("12yo:", engine.generate_advice(data1))
print("\n--- Testing Fallback Function ---")
print("12yo fallback:", engine._generate_fallback(data1))
print("30yo unemployed fallback:", engine._generate_fallback(data2))

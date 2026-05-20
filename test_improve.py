
import requests
import json

BASE_URL = "http://127.0.0.1:5000"

print("=" * 60)
print("TESTING MODEL IMPROVEMENT ENDPOINT")
print("=" * 60)

try:
    print("Triggering model improvement...")
    response = requests.post(f"{BASE_URL}/api/improve_model", timeout=10)
    print(f"Status Code: {response.status_code}")
    
    if response.status_code == 200:
        data = response.json()
        print("\n[SUCCESS] Response:")
        print(json.dumps(data, indent=2))
    else:
        print("\n[FAILURE] Error Response:")
        print(response.text)
        
except Exception as e:
    print(f"\n[ERROR] Exception occurred: {e}")

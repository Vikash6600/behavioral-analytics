import requests
import urllib.parse

prompt = "You are a clinical digital wellness expert. Write exactly two concise sentences of highly personalized, empathetic advice to help this specific user reduce their mobile phone addiction risk. Be direct and actionable. No introductory phrases. User Profile: Age: 12, Occupation: Unemployed, Daily Screen Time: 4.4 hours, Addiction Risk Score: 84.5%."

url = "https://text.pollinations.ai/" + urllib.parse.quote(prompt)

try:
    resp = requests.get(url, timeout=15)
    print(f"Status: {resp.status_code}")
    # Attempt to print safely bypassing charmap issues on Windows console
    print(f"Response: {resp.text.encode('utf-8', errors='replace').decode('utf-8')}")
except Exception as e:
    print(f"ERROR: {e}")

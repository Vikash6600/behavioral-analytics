import requests
import urllib.parse

prompt = "You are a clinical digital wellness expert. Write exactly two concise sentences of highly personalized, empathetic advice to help this specific user reduce their mobile phone addiction risk. Be direct and actionable. No introductory phrases. User Profile: Age: 25, Occupation: Software Engineer, Daily Screen Time: 12.0 hours, Calculated Addiction Risk Score: 98.0%"

url = "https://text.pollinations.ai/" + urllib.parse.quote(prompt)
print(f"Testing pollinations.ai...")
try:
    resp = requests.get(url, timeout=15)
    print(f"Status: {resp.status_code}")
    print(f"Response: {resp.text}")
except Exception as e:
    print(f"ERROR: {e}")

import requests
import json
import time

BASE_URL = 'http://127.0.0.1:5000'

def debug_status():
    try:
        resp = requests.get(f"{BASE_URL}/api/status")
        if resp.status_code == 200:
            data = resp.json()
            if data.get('status') == 'completed':
                # Check for feedback presence
                results = data.get('results', {})
                print("Feedback Present:", 'feedback' in results)
                if 'feedback' in results:
                    print("Feedback Length:", len(results['feedback']))
                    print("First Line:", results['feedback'][0])
                
                # Check for feature importance
                print("Feature Importance Present:", 'feature_importance' in results)
                
                # Check history
                hbt = results.get('hbt_ta', {})
                print("History Present:", 'history' in hbt)
                print("History Length:", len(hbt.get('history', [])))
                
                # Save full dump
                with open('debug_results.json', 'w') as f:
                    json.dump(data, f, indent=2)
                print("\nFull results saved to debug_results.json")
            else:
                print(f"Status is {data.get('status')}")
        else:
            print("Failed to connect")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    debug_status()

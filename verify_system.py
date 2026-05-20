import requests
import time
import os

BASE_URL = 'http://127.0.0.1:5000'
TEST_FILE = 'research_data.csv'

def run_verification():
    print(f"Checking if {TEST_FILE} exists...")
    if not os.path.exists(TEST_FILE):
        print("Test file not found! Generating...")
        import generate_test_data
        generate_test_data.generate_research_dataset()

    print("Step 1: Uploading Data...")
    with open(TEST_FILE, 'rb') as f:
        resp = requests.post(f"{BASE_URL}/api/upload", files={'file': f})
    
    if resp.status_code != 200:
        print(f"Upload failed: {resp.text}")
        return
    
    data = resp.json()
    filepath = data['filepath']
    print(f"Uploaded to: {filepath}")
    
    print("Step 2: Triggering Analysis...")
    resp = requests.post(f"{BASE_URL}/api/analyze", json={'filepath': filepath})
    if resp.status_code != 200:
        print(f"Analyze trigger failed: {resp.text}")
        return
    print("Analysis triggered.")
    
    print("Step 3: Polling Status...")
    while True:
        try:
            resp = requests.get(f"{BASE_URL}/api/status")
            status = resp.json()
            curr_status = status.get('status')
            msg = status.get('message')
            
            print(f"Status: {curr_status} - {msg}")
            
            if curr_status == 'completed':
                print("\nSUCCESS! Analysis Completed.")
                import json
                print("HBT-TA Metrics:")
                print(json.dumps(status['results']['hbt_ta'], indent=2))
                
                print("\n--- FEEDBACK GENERATED ---")
                fb = status['results'].get('feedback', [])
                for line in fb:
                    print(line)
                print("--------------------------")
                
                fi = status['results'].get('feature_importance', {})
                print(f"\nFeature Importance Keys: {list(fi.keys())}")
                
                print("\nBaseline Accuracy:", status['results']['baselines']['RandomForest']['accuracy'])
                break
            elif curr_status == 'error':
                print("\nFAILED! Error in pipeline.")
                print(msg)
                break
            
            time.sleep(2)
        except Exception as e:
            print(f"Polling error: {e}")
            break

if __name__ == "__main__":
    # Wait for server to start
    print("Waiting for server...")
    time.sleep(5) 
    try:
        run_verification()
    except Exception as e:
        print(f"Verification failed: {e}")

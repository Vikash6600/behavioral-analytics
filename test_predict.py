import requests, json

print("Testing predict endpoint...")
with open('data/mobile_addiction_data.csv', 'rb') as f:
    resp = requests.post(
        'http://127.0.0.1:5000/api/predict_dataset',
        files={'file': ('data.csv', f, 'text/csv')}
    )

if resp.status_code == 200:
    d = resp.json()
    m = d['metrics']
    s = d['summary']
    print('[OK] Prediction endpoint works')
    print('  Records :', d['total_records'])
    print('  Accuracy:', round(m['accuracy'], 4))
    print('  F1      :', round(m['f1'], 4))
    print('  AUC     :', round(m['auc'], 4))
    print('  High:', s['high'], ' Medium:', s['medium'], ' Low:', s['low'])
    if d['rows']:
        print('  Sample row:', json.dumps(d['rows'][0], indent=2))
else:
    print('[FAIL] Status', resp.status_code, ':', resp.text[:300])

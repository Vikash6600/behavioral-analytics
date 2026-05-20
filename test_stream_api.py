"""
test_stream_api.py
------------------
Tests the new /api/stream_input streaming endpoint.
Run with: python test_stream_api.py
"""
import requests
import json

BASE = "http://127.0.0.1:5000"

def pretty(title, r):
    print(f"\n{'='*55}")
    print(f"  {title}")
    print(f"{'='*55}")
    try:
        print(json.dumps(r.json(), indent=2))
    except Exception:
        print(f"Status {r.status_code}: {r.text[:200]}")

# ── Test 1: Health check ─────────────────────────────────────
r = requests.get(f"{BASE}/api/stream_status")
pretty("Test 1: /api/stream_status", r)

# ── Test 2: High-risk event ───────────────────────────────────
r = requests.post(f"{BASE}/api/stream_input", json={
    "user_id": "user_heavy_001",
    "timestamp": "2024-01-15T23:45:00",
    "app_name": "TikTok",
    "screen_time_minutes": 120,
    "interaction_count": 350
})
pretty("Test 2: High-Risk (TikTok, midnight, 120min)", r)

# ── Test 3: Low-risk event ────────────────────────────────────
r = requests.post(f"{BASE}/api/stream_input", json={
    "user_id": "user_light_001",
    "timestamp": "2024-01-15T10:00:00",
    "app_name": "LinkedIn",
    "screen_time_minutes": 8,
    "interaction_count": 15
})
pretty("Test 3: Low-Risk (LinkedIn, morning, 8min)", r)

# ── Test 4: Rolling window accumulation ───────────────────────
print(f"\n{'='*55}")
print("  Test 4: Rolling Window Accumulation (5 events)")
print(f"{'='*55}")
for i in range(5):
    r = requests.post(f"{BASE}/api/stream_input", json={
        "user_id": "user_window_001",
        "timestamp": f"2024-01-{15+i}T21:30:00",
        "app_name": "Instagram",
        "screen_time_minutes": 50 + (i * 10),
        "interaction_count": 100 + (i * 30)
    })
    d = r.json()
    fu = d.get("features_used", {})
    rolling_avg = fu.get("rolling_avg_screen_time_7d", 0)
    velocity    = fu.get("daily_interaction_velocity", 0)
    late_night  = fu.get("late_night_usage_flag", 0)
    risk        = d.get("risk_score", 0)
    cat         = d.get("risk_category", "?")
    print(
        f"  Event {i+1}: rolling_avg={rolling_avg:.1f}min  "
        f"velocity={velocity:.2f}x  "
        f"late_night={int(late_night)}  "
        f"risk={risk:.3f} ({cat})"
    )

# ── Test 5: Missing field validation ─────────────────────────
print(f"\n{'='*55}")
print("  Test 5: Missing Field Validation")
print(f"{'='*55}")
r = requests.post(f"{BASE}/api/stream_input", json={
    "user_id": "user_bad",
    "app_name": "TikTok"
    # Missing: timestamp, screen_time_minutes, interaction_count
})
print(f"Status {r.status_code}: {r.json()}")

print(f"\n{'='*55}")
print("  ALL TESTS COMPLETE")
print(f"{'='*55}")

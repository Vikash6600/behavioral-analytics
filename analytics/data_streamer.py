"""
analytics/data_streamer.py
--------------------------
Simulates real-time streaming by reading app_usage_data.csv chronologically
and posting each record to /api/stream_input at a configurable interval.
"""
import os
import time
import requests
import pandas as pd
from typing import Optional


class DataStreamer:
    """
    Reads a static CSV of historical app usage events and streams them
    to the prediction API one at a time, simulating a live data feed.

    Expected CSV columns:
        user_id, timestamp, app_name, screen_time_minutes, interaction_count
    """

    def __init__(
        self,
        csv_path: str = "data/app_usage_data.csv",
        api_url: str = "http://127.0.0.1:5000/api/stream_input",
        interval: float = 0.5,
    ):
        self.csv_path = csv_path
        self.api_url = api_url
        self.interval = interval

    def _load_records(self) -> pd.DataFrame:
        if not os.path.exists(self.csv_path):
            raise FileNotFoundError(
                f"Dataset not found: {self.csv_path}\n"
                "Run: python generate_stream_data.py"
            )
        df = pd.read_csv(self.csv_path)
        # Ensure correct types
        df["screen_time_minutes"] = pd.to_numeric(df["screen_time_minutes"], errors="coerce").fillna(0)
        df["interaction_count"] = pd.to_numeric(df["interaction_count"], errors="coerce").fillna(0).astype(int)
        # Sort chronologically
        df = df.sort_values("timestamp").reset_index(drop=True)
        return df

    def run(self, max_records: Optional[int] = None) -> None:
        """
        Stream records to the API.

        Args:
            max_records: If set, stop after this many records (useful for testing).
        """
        df = self._load_records()
        if max_records is not None:
            df = df.head(max_records)

        total = len(df)
        print(f"[DataStreamer] Starting stream of {total} records → {self.api_url}")
        print(f"[DataStreamer] Interval: {self.interval}s between records\n")

        for idx, row in df.iterrows():
            payload = {
                "user_id": str(row["user_id"]),
                "timestamp": str(row["timestamp"]),
                "app_name": str(row["app_name"]),
                "screen_time_minutes": float(row["screen_time_minutes"]),
                "interaction_count": int(row["interaction_count"]),
            }

            try:
                resp = requests.post(self.api_url, json=payload, timeout=10)
                if resp.status_code == 200:
                    data = resp.json()
                    risk_score = data.get("risk_score", "N/A")
                    risk_cat  = data.get("risk_category", "N/A")
                    top_shap  = data.get("top_shap_contributors", [])
                    top_feat  = top_shap[0]["feature"] if top_shap else "N/A"
                    print(
                        f"[{idx+1:>4}/{total}] user={payload['user_id']:<12} "
                        f"app={payload['app_name']:<10} "
                        f"risk={risk_score:.3f} ({risk_cat:<6}) "
                        f"top_driver={top_feat}"
                    )
                else:
                    print(f"[{idx+1}/{total}] ERROR {resp.status_code}: {resp.text[:100]}")
            except requests.exceptions.ConnectionError:
                print(f"[{idx+1}/{total}] CONNECTION ERROR — is the server running?")
            except Exception as exc:
                print(f"[{idx+1}/{total}] EXCEPTION: {exc}")

            if self.interval > 0:
                time.sleep(self.interval)

        print("\n[DataStreamer] Stream complete.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Stream app usage data to the prediction API")
    parser.add_argument("--csv", default="data/app_usage_data.csv", help="Path to CSV file")
    parser.add_argument("--url", default="http://127.0.0.1:5000/api/stream_input", help="API endpoint URL")
    parser.add_argument("--interval", type=float, default=0.5, help="Seconds between requests")
    parser.add_argument("--max", type=int, default=None, help="Max records to send")
    args = parser.parse_args()

    streamer = DataStreamer(csv_path=args.csv, api_url=args.url, interval=args.interval)
    streamer.run(max_records=args.max)

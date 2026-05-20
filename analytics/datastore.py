from collections import deque
from typing import Any, Dict, List

class DataStore:
    def __init__(self, maxlen: int = 500):
        self.buffer = deque(maxlen=maxlen)
    
    def add_record(self, record: Dict[str, Any]):
        self.buffer.append({**record, "ts": __import__("time").time()})
    
    def latest(self) -> Dict[str, Any]:
        return self.buffer[-1] if self.buffer else {}
    
    def history(self, n: int = 50) -> List[Dict[str, Any]]:
        if not self.buffer:
            return []
        return list(self.buffer)[-n:]

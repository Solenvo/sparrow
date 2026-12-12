"""Small, atomic, JSON-only training telemetry; no dependency on the dashboard."""

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path


class ProgressWriter:
    def __init__(self, output, interval=5.0):
        self.path = Path(output) / "progress.json"
        self.interval = interval
        self.last_write = -float("inf")
        self.state = {"pid": os.getpid(), "started_at": datetime.now(timezone.utc).isoformat()}

    def update(self, *, force=False, **fields):
        self.state.update(fields)
        now = time.monotonic()
        if not force and now - self.last_write < self.interval:
            return
        self.state["updated_at"] = datetime.now(timezone.utc).isoformat()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(self.state, allow_nan=False) + "\n")
        temporary.replace(self.path)
        self.last_write = now

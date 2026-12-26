"""Single scheduler. All updates commit before a worker is signalled."""

import fcntl
import json
import sqlite3
from pathlib import Path


class QueueStore:
    def __init__(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.guard = path.with_suffix(".lock").open("a")
        fcntl.flock(self.guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.db = sqlite3.connect(str(path), timeout=10, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS jobs (seq INTEGER PRIMARY KEY, id TEXT UNIQUE NOT NULL, payload TEXT NOT NULL)"
        )

    def close(self):
        self.db.close()
        self.guard.close()

    def save(self, items):
        with self.db:
            self.db.executemany(
                "INSERT INTO jobs(id,payload) VALUES(?,?) ON CONFLICT(id) DO UPDATE SET payload=excluded.payload",
                [(j["id"], json.dumps(j, ensure_ascii=False)) for j in items],
            )

    def cancel(self, item):
        with self.db:
            self.db.execute("DELETE FROM jobs WHERE id=?", (item["id"],))

    def restore(self):
        items = [
            json.loads(row[0])
            for row in self.db.execute("SELECT payload FROM jobs ORDER BY seq")
        ]
        changed = []
        for job in items:
            if job["status"] not in ("running", "waiting"):
                continue
            if job["action"] != "upload" or not job.get("files"):
                # Never replay irreversible deletions after an uncertain interruption.
                job.update(
                    status="failed",
                    message="재시작으로 자동 실행 중지. SSD 확인 후 다시 선택하세요.",
                )
                job.pop("files", None)
            else:
                job.update(
                    status="waiting", message="재시작 복구 · SSD와 NAS 검증 대기"
                )
            changed.append(job)
        self.save(changed)
        return items

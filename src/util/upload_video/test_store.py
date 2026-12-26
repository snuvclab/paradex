from pathlib import Path
import tempfile
import unittest
from queue_store import QueueStore


class Recovery(unittest.TestCase):
    def test_restart(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "test.db"
            store = QueueStore(p)
            items = [
                dict(
                    id=str(i),
                    status=s,
                    pc="capture12",
                    action=a,
                    files={"file": [1, 2, 3, 4]},
                )
                for i, (s, a) in enumerate(
                    [
                        ("running", "upload"),
                        ("waiting", "upload"),
                        ("waiting", "delete"),
                        ("done", "upload"),
                        ("running", "delete"),
                        ("waiting", "upload"),
                    ]
                )
            ]
            store.save(items)
            store.cancel(items[-1])
            store.close()
            store = QueueStore(p)
            jobs = store.restore()
            self.assertEqual(
                [j["status"] for j in jobs],
                ["waiting", "waiting", "failed", "done", "failed"],
            )
            self.assertEqual(jobs[0]["files"], items[0]["files"])
            self.assertEqual([j["id"] for j in jobs], list("01234"))
            store.close()

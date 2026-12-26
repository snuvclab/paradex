import time
import unittest
import process as m


class QueueTest(unittest.TestCase):
    def test_actions(self):
        client = m.app.test_client()
        m.hosts.add("localhost")
        pc = m.PCS[0]
        now = time.time()
        data = m.rows(
            pc,
            dict(
                now=now,
                progress=None,
                files={
                    "captures1/capture/root/%d/raw/videos/123.avi"
                    % i: [1, i, 50, int((now - 100) * 1e9)]
                    for i in range(3)
                },
            ),
        )
        m.inventory[pc] = data
        a, b, c = [r["id"] for r in data["rows"]]

        def post(op, ids, **kw):
            return client.post(
                "/api/action",
                headers={"Origin": "http://localhost", "X-Paradex": "queue"},
                json=dict(action=op, ids=ids, **kw),
            ).status_code

        self.assertEqual(client.get("/").status_code, 200)
        self.assertFalse(m.queue)
        self.assertEqual(client.post("/api/action", json={}).status_code, 403)
        self.assertEqual(post("delete", [a]), 400)
        self.assertEqual(post("upload", ["fake"]), 409)
        data["progress"] = {"summary": {}}
        self.assertEqual(post("delete", [a], confirm="DELETE 1"), 409)
        self.assertEqual(post("upload", [a]), 200)
        self.assertEqual(post("upload", [a]), 409)
        m.queue[0]["status"] = "running"
        self.assertEqual(post("upload", [b]), 200)
        self.assertEqual(len(m.queue), 2)
        self.assertEqual(post("cancel", [], id=m.queue[0]["id"]), 409)
        self.assertEqual(post("cancel", [], id=m.queue[1]["id"]), 200)
        m.queue.clear()
        data["progress"] = None
        self.assertEqual(post("delete", [c], confirm="DELETE 1"), 200)
        self.assertEqual(len(m.queue[0]["files"]), 1)
        m.queue.clear()
        m.inventory.clear()

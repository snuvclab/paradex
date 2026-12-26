import unittest
from unittest.mock import patch
from paradex.io.camera_system import camera_preflight as p


@patch.object(p, "optional_serials", return_value={"opt"})
class Preflight(unittest.TestCase):
    def setUp(self):
        self.cam = dict(mbps=1000, frames_advancing=True, state="CAPTURING")
        self.pc = dict(status="ok", encoder_ready=True, cameras={"required":self.cam})

    def check(self):
        return p.summarize({"pc": self.pc}, {"pc":["required","opt"]})

    def test_known_missing(self, _):
        self.assertEqual(self.check()["healthy"], 1)

    def test_missing_required(self, _):
        self.pc["cameras"] = {"opt": self.cam}
        with self.assertRaisesRegex(RuntimeError, "missing"):
            self.check()

    def test_block(self, _):
        for change in (dict(mbps=100), dict(mbps=-1), dict(frames_advancing=False), dict(state="ERROR")):
            self.pc["cameras"]["required"] = dict(self.cam, **change)
            with self.assertRaises(RuntimeError):
                self.check()

    def test_between_episodes(self, _):
        self.cam.update(state="PREPARED", frames_advancing=None)
        self.assertEqual(self.check()["healthy"], 1)
        self.pc.update(encoder_ready=False)
        with self.assertRaises(RuntimeError):
            self.check()

    def test_restored(self, _):
        inventory = [dict(serial=s, nic="eth") for s in ("required","opt")]
        with patch.object(p,"speed",return_value=100):
            self.assertEqual(p.skip_degraded(inventory), {"opt":"eth"})
        with patch.object(p,"speed",return_value=1000):
            self.assertEqual(p.skip_degraded(inventory), {})
        self.pc["cameras"]["opt"] = self.cam
        self.assertEqual(self.check()["healthy"], 2)

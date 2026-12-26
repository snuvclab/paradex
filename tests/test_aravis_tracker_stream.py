"""Opt-in tracker stream (PARADEX_TRACKER_STREAM_WIDTH): downscaled JPEG branch.

GStreamer tests drive the real ``AravisGStreamerCamera._build_pipeline`` with
synthetic Bayer frames pushed into its appsrc (no camera, no Aravis).  Each
frame has a uniform grey level that encodes its index, so a decoded record JPEG
and a decoded tracker JPEG can be matched to the source frame they came from.
"""

import io
import json
import os
import struct
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from unittest.mock import MagicMock, patch

from paradex.io.camera_system.aravis_gstreamer import (
    AravisGStreamerCamera,
    AravisGStreamerCameraLoader,
    AravisGStreamerSettings,
    tracker_stream_size,
)
from paradex.io.camera_system.camera_server_daemon import camera_server_daemon

try:
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import GObject, Gst

    Gst.init(None)
    HAVE_GST = all(
        Gst.ElementFactory.find(name) is not None
        for name in ("appsrc", "bayer2rgb", "videoconvert", "videoscale", "jpegenc", "appsink", "avimux")
    )
except (ImportError, ValueError):
    HAVE_GST = False

try:
    import cv2
    import numpy as np
except ImportError:  # pragma: no cover - capture PCs have both
    cv2 = None
    np = None

GST_REASON = "GStreamer with bayer2rgb/videoscale/jpegenc/avimux and cv2/numpy are required"
NEED_GST = unittest.skipUnless(HAVE_GST and cv2 is not None, GST_REASON)

WIDTH, HEIGHT = 2048, 1536

# graph_signature() of today's pipeline (tracker stream disabled), recorded from
# the unmodified aravis_gstreamer.py: "idle" = _build_pipeline(None, 30, False),
# "record" = _build_pipeline("/tmp/x.avi", 30, True).
EXPECTED_DISABLED_GRAPH = {'idle': {'bayer_cam-a': {'factory': 'bayer2rgb',
                          'links': ['bayer_cam-a:src->convert_cam-a:sink'],
                          'props': {}},
          'caps_cam-a': {'factory': 'capsfilter',
                         'links': ['caps_cam-a:src->raw_queue_cam-a:sink'],
                         'props': {'caps': 'video/x-bayer, format=(string)rggb, width=(int)2048, '
                                           'height=(int)1536, framerate=(fraction)30/1'}},
          'convert_cam-a': {'factory': 'videoconvert',
                            'links': ['convert_cam-a:src->tee_cam-a:sink'],
                            'props': {}},
          'jpeg_cam-a': {'factory': 'jpegenc',
                         'links': ['jpeg_cam-a:src->sink_cam-a:sink'],
                         'props': {'quality': 95}},
          'preview_caps_cam-a': {'factory': 'capsfilter',
                                 'links': ['preview_caps_cam-a:src->preview_convert_cam-a:sink'],
                                 'props': {'caps': 'video/x-raw, width=(int)640, height=(int)480, '
                                                   'framerate=(fraction)5/1'}},
          'preview_convert_cam-a': {'factory': 'videoconvert',
                                    'links': ['preview_convert_cam-a:src->preview_jpeg_cam-a:sink'],
                                    'props': {}},
          'preview_jpeg_cam-a': {'factory': 'jpegenc',
                                 'links': ['preview_jpeg_cam-a:src->preview_sink_cam-a:sink'],
                                 'props': {'quality': 70}},
          'preview_queue_cam-a': {'factory': 'queue',
                                  'links': ['preview_queue_cam-a:src->preview_rate_cam-a:sink'],
                                  'props': {'leaky': 2,
                                            'max-size-buffers': 1,
                                            'max-size-bytes': 0,
                                            'max-size-time': 0}},
          'preview_rate_cam-a': {'factory': 'videorate',
                                 'links': ['preview_rate_cam-a:src->preview_scale_cam-a:sink'],
                                 'props': {'drop-only': True}},
          'preview_scale_cam-a': {'factory': 'videoscale',
                                  'links': ['preview_scale_cam-a:src->preview_caps_cam-a:sink'],
                                  'props': {}},
          'preview_sink_cam-a': {'factory': 'appsink',
                                 'links': [],
                                 'props': {'drop': True,
                                           'emit-signals': True,
                                           'max-buffers': 1,
                                           'sync': False}},
          'raw_queue_cam-a': {'factory': 'queue',
                              'links': ['raw_queue_cam-a:src->bayer_cam-a:sink'],
                              'props': {'max-size-buffers': 60,
                                        'max-size-bytes': 0,
                                        'max-size-time': 0}},
          'record_queue_cam-a': {'factory': 'queue',
                                 'links': ['record_queue_cam-a:src->jpeg_cam-a:sink'],
                                 'props': {'max-size-buffers': 60,
                                           'max-size-bytes': 0,
                                           'max-size-time': 0}},
          'sink_cam-a': {'factory': 'fakesink', 'links': [], 'props': {}},
          'src_cam-a': {'factory': 'appsrc',
                        'links': ['src_cam-a:src->caps_cam-a:sink'],
                        'props': {'block': True,
                                  'caps': 'video/x-bayer, format=(string)rggb, width=(int)2048, '
                                          'height=(int)1536, framerate=(fraction)30/1',
                                  'do-timestamp': True,
                                  'format': 3,
                                  'is-live': True}},
          'tee_cam-a': {'factory': 'tee',
                        'links': ['tee_cam-a:src_0->record_queue_cam-a:sink',
                                  'tee_cam-a:src_1->preview_queue_cam-a:sink'],
                        'props': {'num-src-pads': 2}}},
 'record': {'bayer_cam-a': {'factory': 'bayer2rgb',
                            'links': ['bayer_cam-a:src->convert_cam-a:sink'],
                            'props': {}},
            'caps_cam-a': {'factory': 'capsfilter',
                           'links': ['caps_cam-a:src->raw_queue_cam-a:sink'],
                           'props': {'caps': 'video/x-bayer, format=(string)rggb, width=(int)2048, '
                                             'height=(int)1536, framerate=(fraction)30/1'}},
            'convert_cam-a': {'factory': 'videoconvert',
                              'links': ['convert_cam-a:src->tee_cam-a:sink'],
                              'props': {}},
            'jpeg_cam-a': {'factory': 'jpegenc',
                           'links': ['jpeg_cam-a:src->mux_queue_cam-a:sink'],
                           'props': {'quality': 95}},
            'mux_cam-a': {'factory': 'avimux',
                          'links': ['mux_cam-a:src->sink_cam-a:sink'],
                          'props': {}},
            'mux_queue_cam-a': {'factory': 'queue',
                                'links': ['mux_queue_cam-a:src->mux_cam-a:video_0'],
                                'props': {'max-size-buffers': 60,
                                          'max-size-bytes': 0,
                                          'max-size-time': 0}},
            'preview_caps_cam-a': {'factory': 'capsfilter',
                                   'links': ['preview_caps_cam-a:src->preview_convert_cam-a:sink'],
                                   'props': {'caps': 'video/x-raw, width=(int)640, '
                                                     'height=(int)480, framerate=(fraction)5/1'}},
            'preview_convert_cam-a': {'factory': 'videoconvert',
                                      'links': ['preview_convert_cam-a:src->preview_jpeg_cam-a:sink'],
                                      'props': {}},
            'preview_jpeg_cam-a': {'factory': 'jpegenc',
                                   'links': ['preview_jpeg_cam-a:src->preview_sink_cam-a:sink'],
                                   'props': {'quality': 70}},
            'preview_queue_cam-a': {'factory': 'queue',
                                    'links': ['preview_queue_cam-a:src->preview_rate_cam-a:sink'],
                                    'props': {'leaky': 2,
                                              'max-size-buffers': 1,
                                              'max-size-bytes': 0,
                                              'max-size-time': 0}},
            'preview_rate_cam-a': {'factory': 'videorate',
                                   'links': ['preview_rate_cam-a:src->preview_scale_cam-a:sink'],
                                   'props': {'drop-only': True}},
            'preview_scale_cam-a': {'factory': 'videoscale',
                                    'links': ['preview_scale_cam-a:src->preview_caps_cam-a:sink'],
                                    'props': {}},
            'preview_sink_cam-a': {'factory': 'appsink',
                                   'links': [],
                                   'props': {'drop': True,
                                             'emit-signals': True,
                                             'max-buffers': 1,
                                             'sync': False}},
            'raw_queue_cam-a': {'factory': 'queue',
                                'links': ['raw_queue_cam-a:src->bayer_cam-a:sink'],
                                'props': {'max-size-buffers': 60,
                                          'max-size-bytes': 0,
                                          'max-size-time': 0}},
            'record_queue_cam-a': {'factory': 'queue',
                                   'links': ['record_queue_cam-a:src->jpeg_cam-a:sink'],
                                   'props': {'max-size-buffers': 60,
                                             'max-size-bytes': 0,
                                             'max-size-time': 0}},
            'sink_cam-a': {'factory': 'filesink',
                           'links': [],
                           'props': {'async': False, 'location': '/tmp/x.avi'}},
            'src_cam-a': {'factory': 'appsrc',
                          'links': ['src_cam-a:src->caps_cam-a:sink'],
                          'props': {'block': True,
                                    'caps': 'video/x-bayer, format=(string)rggb, width=(int)2048, '
                                            'height=(int)1536, framerate=(fraction)30/1',
                                    'do-timestamp': True,
                                    'format': 3,
                                    'is-live': True}},
            'tee_cam-a': {'factory': 'tee',
                          'links': ['tee_cam-a:src_0->record_queue_cam-a:sink',
                                    'tee_cam-a:src_1->preview_queue_cam-a:sink'],
                          'props': {'num-src-pads': 2}}}}


def _value(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if hasattr(value, "to_string"):
        return value.to_string()
    if isinstance(value, (GObject.GEnum, GObject.GFlags)):
        return int(value)
    return "<{}>".format(type(value).__name__)


def graph_signature(pipeline):
    """Elements, non-default readable properties and pad links of a pipeline."""

    iterator = pipeline.iterate_elements()
    elements = []
    while True:
        result, element = iterator.next()
        if result == Gst.IteratorResult.OK:
            elements.append(element)
        elif result == Gst.IteratorResult.DONE:
            break
        else:
            raise RuntimeError(result)
    signature = {}
    for element in elements:
        factory = element.get_factory().get_name()
        default = Gst.ElementFactory.make(factory, None)
        props = {}
        for spec in element.list_properties():
            if spec.name in ("name", "parent") or not (spec.flags & GObject.ParamFlags.READABLE):
                continue
            try:
                value = _value(element.get_property(spec.name))
                default_value = _value(default.get_property(spec.name))
            except Exception:
                continue
            if value != default_value:
                props[spec.name] = value
        links = sorted(
            "{}:{}->{}:{}".format(
                element.get_name(),
                pad.get_name(),
                pad.get_peer().get_parent_element().get_name(),
                pad.get_peer().get_name(),
            )
            for pad in element.srcpads
            if pad.get_peer() is not None
        )
        signature[element.get_name()] = {"factory": factory, "props": props, "links": links}
    return signature


def level(index):
    return 20 + (index % 20) * 10


def bayer_frame(index):
    return bytes([level(index)]) * (WIDTH * HEIGHT)


def jpeg_level(jpeg):
    image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    return float(image.mean()), image.shape


class PipelineHarness:
    """A real camera pipeline fed through its appsrc; records every encoded frame."""

    def __init__(self, width=1024, save_path=None, sync_mode=False, settings=None):
        self.settings = settings or AravisGStreamerSettings(
            tracker_stream_width=width, eos_timeout_seconds=5.0
        )
        self.camera = AravisGStreamerCamera("cam-a", settings=self.settings, camera_config={"cam-a": {}})
        self.record = []
        self.tracker = []
        self.tracker_encodes = 0
        camera = self.camera
        update_encoded, update_tracker = camera._update_encoded_frame, camera._update_tracker_frame

        def record_frame(jpeg, *args, **kwargs):
            update_encoded(jpeg, *args, **kwargs)
            self.record.append((camera.get_frame()[0], jpeg))

        def tracker_frame(frame_id, jpeg):
            self.tracker.append((frame_id, jpeg))
            update_tracker(frame_id, jpeg)

        camera._update_encoded_frame = record_frame
        camera._update_tracker_frame = tracker_frame
        self.build(save_path, sync_mode)

    def build(self, save_path=None, sync_mode=False):
        camera = self.camera
        with camera._frame_count_lock:
            camera._frame_count = 0
        camera._pipeline = camera._build_pipeline(save_path, 30, sync_mode)
        camera._mode = "video" if save_path else "stream"
        camera._state = "CAPTURING"
        encoder = camera._pipeline.get_by_name("tracker_jpeg_cam-a")
        if encoder is not None:
            encoder.get_static_pad("src").add_probe(Gst.PadProbeType.BUFFER, self._count_encode)
        camera._pipeline.set_state(Gst.State.PLAYING)

    def _count_encode(self, _pad, _info):
        self.tracker_encodes += 1
        return Gst.PadProbeReturn.OK

    def push(self, index, offset=None):
        buffer = Gst.Buffer.new_allocate(None, WIDTH * HEIGHT, None)
        buffer.fill(0, bayer_frame(index))
        if offset is not None:
            buffer.offset = offset
        started = time.monotonic()
        result = self.camera._appsrc.emit("push-buffer", buffer)
        if result != Gst.FlowReturn.OK:
            raise AssertionError("push-buffer returned {}".format(result))
        return time.monotonic() - started

    def push_paced(self, indices, fps=30.0, offset_base=None):
        durations = []
        next_time = time.monotonic()
        for index in indices:
            offset = None if offset_base is None else offset_base + index
            durations.append(self.push(index, offset))
            next_time += 1.0 / fps
            time.sleep(max(0.0, next_time - time.monotonic()))
        return durations

    def wait_record(self, count, timeout=10.0):
        deadline = time.monotonic() + timeout
        while len(self.record) < count and time.monotonic() < deadline:
            time.sleep(0.01)
        return len(self.record)

    def close(self):
        if self.camera._pipeline is not None:
            self.camera._pipeline.set_state(Gst.State.NULL)
            self.camera._pipeline = None


@NEED_GST
class TrackerStreamPipelineTests(unittest.TestCase):
    def test_disabled_by_default_and_graph_unchanged(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("PARADEX_TRACKER_STREAM_WIDTH", None)
            settings = AravisGStreamerSettings.from_environment()
        self.assertEqual(settings.tracker_stream_width, 0)
        self.assertIsNone(tracker_stream_size(settings))
        for case, args in (("idle", (None, 30, False)), ("record", ("/tmp/x.avi", 30, True))):
            camera = AravisGStreamerCamera("cam-a", settings=settings, camera_config={"cam-a": {}})
            self.assertEqual(graph_signature(camera._build_pipeline(*args)), EXPECTED_DISABLED_GRAPH[case], case)

    def test_environment_enables_branch_and_size_keeps_aspect(self):
        with patch.dict(
            os.environ,
            {"PARADEX_TRACKER_STREAM_WIDTH": "1024", "PARADEX_TRACKER_STREAM_JPEG_QUALITY": "85"},
        ):
            settings = AravisGStreamerSettings.from_environment()
        self.assertEqual(tracker_stream_size(settings), (1024, 768))
        self.assertEqual(settings.tracker_stream_jpeg_quality, 85)
        self.assertEqual(tracker_stream_size(AravisGStreamerSettings(tracker_stream_width=1281)), (1280, 960))
        self.assertEqual(tracker_stream_size(AravisGStreamerSettings(tracker_stream_width=4096)), (2048, 1536))

    def test_enabled_graph_only_adds_the_tracker_branch(self):
        for case, args in (("idle", (None, 30, False)), ("record", ("/tmp/x.avi", 30, True))):
            camera = AravisGStreamerCamera(
                "cam-a", settings=AravisGStreamerSettings(tracker_stream_width=1024), camera_config={"cam-a": {}}
            )
            signature = graph_signature(camera._build_pipeline(*args))
            expected = json.loads(json.dumps(EXPECTED_DISABLED_GRAPH[case]))
            expected["tee_cam-a"]["props"]["num-src-pads"] = 3
            expected["tee_cam-a"]["links"] = sorted(
                expected["tee_cam-a"]["links"] + ["tee_cam-a:src_2->tracker_queue_cam-a:sink"]
            )
            added = {name: signature.pop(name) for name in list(signature) if name.startswith("tracker_")}
            self.assertEqual(signature, expected, case)
            self.assertEqual(
                {name: entry["factory"] for name, entry in added.items()},
                {
                    "tracker_queue_cam-a": "queue",
                    "tracker_scale_cam-a": "videoscale",
                    "tracker_caps_cam-a": "capsfilter",
                    "tracker_convert_cam-a": "videoconvert",
                    "tracker_jpeg_cam-a": "jpegenc",
                    "tracker_sink_cam-a": "appsink",
                },
            )
            self.assertEqual(added["tracker_queue_cam-a"]["props"]["leaky"], 2)
            self.assertEqual(added["tracker_queue_cam-a"]["props"]["max-size-buffers"], 1)
            self.assertEqual(added["tracker_jpeg_cam-a"]["props"]["quality"], 90)
            self.assertIn("width=(int)1024, height=(int)768", added["tracker_caps_cam-a"]["props"]["caps"])

    def test_tracker_ids_match_record_ids_for_the_same_frames(self):
        harness = PipelineHarness()
        try:
            harness.push_paced(range(0, 5))
            harness.camera.open_tracker_client()
            harness.push_paced(range(5, 45))
            self.assertEqual(harness.wait_record(45), 45)
            time.sleep(0.3)
        finally:
            harness.close()
        # Base behaviour: no buffer offset, the record id is the encode counter.
        self.assertEqual([frame_id for frame_id, _ in harness.record], list(range(1, 46)))
        record = {frame_id: jpeg_level(jpeg)[0] for frame_id, jpeg in harness.record}
        self.assertGreaterEqual(len(harness.tracker), 30)
        for frame_id, jpeg in harness.tracker:
            value, shape = jpeg_level(jpeg)
            self.assertEqual(shape, (768, 1024))
            self.assertLess(abs(value - record[frame_id]), 3.0, frame_id)
            self.assertLess(abs(value - level(frame_id - 1)), 3.0, frame_id)
        ids = [frame_id for frame_id, _ in harness.tracker]
        self.assertEqual(ids, sorted(set(ids)))

    def test_tracker_ids_follow_the_buffer_offset_when_set(self):
        harness = PipelineHarness()
        try:
            harness.camera.open_tracker_client()
            harness.push_paced(range(0, 30), offset_base=7000)
            self.assertEqual(harness.wait_record(30), 30)
            time.sleep(0.3)
        finally:
            harness.close()
        # paraoffice-vive never sets offsets and its record ids are the encode
        # counter; the episode_replay variant sets offset = GigE frame id and
        # uses it as the record id.  The tracker id follows the same rule as
        # each variant (offset when set, else the counter).
        self.assertGreaterEqual(len(harness.tracker), 20)
        for frame_id, jpeg in harness.tracker:
            self.assertLess(abs(jpeg_level(jpeg)[0] - level(frame_id - 7000)), 3.0, frame_id)

    def test_stalled_tracker_consumer_never_blocks_the_record_branch(self):
        harness = PipelineHarness()
        camera = harness.camera
        stalled_update = camera._update_tracker_frame

        def slow_tracker_frame(frame_id, jpeg):
            time.sleep(0.5)  # a consumer far slower than the 30 fps source
            stalled_update(frame_id, jpeg)

        camera._update_tracker_frame = slow_tracker_frame
        try:
            camera.open_tracker_client()
            started = time.monotonic()
            durations = harness.push_paced(range(60))
            self.assertEqual(harness.wait_record(60, timeout=5.0), 60)
            record_done = time.monotonic() - started
        finally:
            harness.close()
        self.assertLess(max(durations), 0.1)
        self.assertLess(record_done, 2.0 + 0.6)  # 60 frames at 30 fps + encode tail
        self.assertLessEqual(len(harness.tracker), 8)

    def test_tracker_branch_encodes_only_while_a_client_is_connected(self):
        harness = PipelineHarness()
        camera = harness.camera
        try:
            # No client: the record branch must keep running (an async tracker
            # sink that never prerolls would hold it in PAUSED after one frame).
            harness.push_paced(range(15))
            self.assertEqual(harness.wait_record(15, timeout=2.0), 15)
            time.sleep(0.2)
            self.assertEqual(harness.tracker_encodes, 0)
            self.assertIsNone(camera.wait_tracker_frame(timeout=0.0))

            not_before = camera.open_tracker_client()
            camera.open_tracker_client()  # two clients
            harness.push_paced(range(15, 30))
            self.assertEqual(harness.wait_record(30, timeout=2.0), 30)
            time.sleep(0.2)
            self.assertGreater(harness.tracker_encodes, 10)
            frame = camera.wait_tracker_frame(None, not_before, timeout=1.0)
            self.assertIsNotNone(frame)

            camera.close_tracker_client()
            harness.push_paced(range(30, 40))
            self.assertEqual(harness.wait_record(40, timeout=2.0), 40)
            time.sleep(0.2)
            still_one = harness.tracker_encodes
            self.assertGreater(still_one, 20)

            camera.close_tracker_client()
            time.sleep(0.2)
            stopped_at = harness.tracker_encodes
            harness.push_paced(range(40, 55))
            self.assertEqual(harness.wait_record(55, timeout=2.0), 55)
            time.sleep(0.2)
            self.assertEqual(harness.tracker_encodes, stopped_at)
            self.assertEqual(camera._tracker_clients, 0)
        finally:
            harness.close()

    def test_avi_finalizes_with_tracker_branch_with_and_without_clients(self):
        for with_client in (False, True):
            with tempfile.TemporaryDirectory() as temp_dir:
                path = os.path.join(temp_dir, "cam-a.avi")
                harness = PipelineHarness(save_path=path, sync_mode=True)
                try:
                    if with_client:
                        harness.camera.open_tracker_client()
                    harness.push_paced(range(20))
                    self.assertEqual(harness.wait_record(20, timeout=2.0), 20)
                    started = time.monotonic()
                    harness.camera.stop()  # EOS must reach every sink, including the tracker appsink
                    self.assertLess(time.monotonic() - started, 4.0)
                    self.assertEqual(harness.camera._state, "PREPARED")
                    self.assertGreater(os.path.getsize(path), 20 * 1000)
                finally:
                    harness.close()

    def test_client_survives_pipeline_rebuild_from_idle_to_recording(self):
        harness = PipelineHarness()
        camera = harness.camera
        try:
            not_before = camera.open_tracker_client()
            harness.push_paced(range(10))
            first = camera.wait_tracker_frame(None, not_before, timeout=1.0)
            self.assertIsNotNone(first)
            camera.stop()  # idle stream ends ...
            with tempfile.TemporaryDirectory() as temp_dir:
                with patch.object(camera, "prepare_hardware"), patch.object(camera, "_set_session_acquisition_mode"):
                    camera.prepare("video", True, os.path.join(temp_dir, "cam-a.avi"), 30)  # ... recording rebuild
                camera.start_prepared()
                self.assertIsNone(camera.wait_tracker_frame(first[0], not_before, timeout=0.0))
                harness.push_paced(range(100, 110))
                second = camera.wait_tracker_frame(first[0], not_before, timeout=1.0)
                self.assertIsNotNone(second)
                self.assertGreater(second[0], first[0])
                self.assertLessEqual(second[1], 10)  # ids restart with the new pipeline, like /stream
                self.assertLess(abs(jpeg_level(second[2])[0] - level(100 + second[1] - 1)), 3.0)
                camera.stop()
        finally:
            camera.close_tracker_client()
            harness.close()


class FakeHTTPServer:
    def __init__(self, address, handler):
        self.server_port = address[1]
        self.handler = handler

    def serve_forever(self):
        return

    def shutdown(self):
        return

    def server_close(self):
        return


class FailingWriter(io.BytesIO):
    """Accepts ``limit`` writes, then fails like a disconnected client."""

    def __init__(self, limit):
        super().__init__()
        self.limit = limit
        self.writes = 0

    def write(self, data):
        self.writes += 1
        if self.writes > self.limit:
            raise BrokenPipeError("client went away")
        return super().write(data)


class FakeTrackerLoader:
    def __init__(self, size=(1024, 768)):
        self.size = size
        self.settings = AravisGStreamerSettings(tracker_stream_width=size[0] if size else 0)
        self.clients = []
        self.full_calls = 0

    def get_status_list(self):
        return []

    def end(self):
        return

    def get_frame(self, serial):
        if serial != "cam-a":
            return None
        self.full_calls += 1  # a new full-resolution frame on every poll
        return (10 + self.full_calls, b"\xff\xd8full\xff\xd9")

    def tracker_stream_size(self):
        return self.size

    def tracker_stream_client(self, serial):
        loader = self

        class Client:
            def __enter__(self):
                loader.clients.append(serial)
                if serial != "cam-a":
                    return None

                def wait(after_seq=None, timeout=0.05):
                    seq = 1 if after_seq is None else after_seq + 1  # always a newer frame
                    return seq, 10 + seq, b"\xff\xd8small-%d\xff\xd9" % (10 + seq)

                return wait

            def __exit__(self, *_args):
                loader.clients.remove(serial)
                return False

        return Client()


def make_handler(loader, path, backend="aravis-gstreamer", wfile=None):
    server = camera_server_daemon(backend=backend, loader=loader, start_threads=False, preview_port=0)
    with patch("paradex.io.camera_system.camera_server_daemon.ThreadingHTTPServer", FakeHTTPServer):
        server._start_preview_server()
    handler = server._preview_server.handler.__new__(server._preview_server.handler)
    handler.path = path
    handler.wfile = wfile if wfile is not None else io.BytesIO()
    handler.connection = MagicMock()
    handler.send_response = MagicMock()
    handler.send_header = MagicMock()
    handler.end_headers = MagicMock()
    return server, handler


def parse_stream(data):
    frames = []
    while data:
        frame_id, _send_ns, size = struct.unpack("!QQI", data[:20])
        frames.append((frame_id, data[20 : 20 + size]))
        data = data[20 + size :]
    return frames


class TrackerStreamHTTPTests(unittest.TestCase):
    def test_stream_small_uses_stream_framing_and_releases_its_client(self):
        loader = FakeTrackerLoader()
        writer = FailingWriter(limit=2)
        server, handler = make_handler(loader, "/stream_small/cam-a?max_fps=30", wfile=writer)
        try:
            handler.do_GET()
            handler.send_response.assert_called_once_with(200)
            handler.send_header.assert_any_call(
                "X-Stream-Format", "frame-id:u64,send-monotonic-ns:u64,jpeg-size:u32;network-order"
            )
            self.assertEqual(
                parse_stream(writer.getvalue()),
                [(11, b"\xff\xd8small-11\xff\xd9"), (12, b"\xff\xd8small-12\xff\xd9")],
            )
            self.assertEqual(loader.clients, [])
        finally:
            server.close()

    def test_frame_small_returns_one_jpeg_with_frame_id(self):
        loader = FakeTrackerLoader()
        server, handler = make_handler(loader, "/frame_small/cam-a")
        try:
            handler.do_GET()
            handler.send_response.assert_called_once_with(200)
            handler.send_header.assert_any_call("Content-Type", "image/jpeg")
            handler.send_header.assert_any_call("X-Frame-Id", "11")
            self.assertEqual(handler.wfile.getvalue(), b"\xff\xd8small-11\xff\xd9")
            self.assertEqual(loader.clients, [])
        finally:
            server.close()

    def _assert_json_error(self, handler, status, error):
        handler.send_response.assert_called_once_with(status)
        self.assertEqual(json.loads(handler.wfile.getvalue().decode("utf-8"))["error"], error)

    def test_disabled_or_unsupported_tracker_stream_answers_404_json(self):
        cases = [
            (FakeTrackerLoader(size=None), "aravis-gstreamer"),
            (FakeTrackerLoader(), "pyspin"),
            (MagicMock(spec=["get_status_list", "end", "get_frame"]), "aravis-gstreamer"),
        ]
        for loader, backend in cases:
            for path in ("/stream_small/cam-a", "/frame_small/cam-a"):
                server, handler = make_handler(loader, path, backend=backend)
                try:
                    handler.do_GET()
                    self._assert_json_error(handler, 404, "tracker stream disabled")
                finally:
                    server.close()

    def test_unknown_camera_and_bad_rate(self):
        server, handler = make_handler(FakeTrackerLoader(), "/stream_small/cam-z")
        try:
            handler.do_GET()
            self._assert_json_error(handler, 404, "frame unavailable")
        finally:
            server.close()
        server, handler = make_handler(FakeTrackerLoader(), "/stream_small/cam-a?max_fps=0")
        try:
            handler.do_GET()
            self._assert_json_error(handler, 400, "max_fps must be in (0, 30]")
        finally:
            server.close()

    def test_cameras_reports_tracker_stream_additively(self):
        for loader, expected in (
            (FakeTrackerLoader(), {"width": 1024, "height": 768}),
            (FakeTrackerLoader(size=None), None),
        ):
            server, handler = make_handler(loader, "/cameras")
            try:
                handler.do_GET()
                payload = json.loads(handler.wfile.getvalue().decode("utf-8"))
                self.assertEqual(set(payload), {"backend", "state", "cameras", "tracker_stream"})
                info = payload["tracker_stream"]
                if expected is None:
                    self.assertIsNone(info)
                else:
                    self.assertEqual({k: info[k] for k in expected}, expected)
                    self.assertEqual(info["stream"], "/stream_small/<serial>")
            finally:
                server.close()

    def test_existing_stream_path_is_unchanged(self):
        writer = FailingWriter(limit=2)
        server, handler = make_handler(FakeTrackerLoader(), "/stream/cam-a", wfile=writer)
        try:
            handler.do_GET()
            # /stream polls once at connect (id 11) and again per frame; header and
            # JPEG are two writes there, so two writes = the frame polled next.
            self.assertEqual(parse_stream(writer.getvalue()), [(12, b"\xff\xd8full\xff\xd9")])
        finally:
            server.close()


class LocalHTTPServer:
    """ThreadingHTTPServer bound to loopback on an ephemeral port."""

    def __new__(cls, _address, handler):
        from http.server import ThreadingHTTPServer

        return ThreadingHTTPServer(("127.0.0.1", 0), handler)


@NEED_GST
class TrackerStreamEndToEndTests(unittest.TestCase):
    def test_stream_small_over_http_matches_record_ids(self):
        settings = AravisGStreamerSettings(tracker_stream_width=1024)
        loader = AravisGStreamerCameraLoader(
            serial_list=["cam-a"],
            settings=settings,
            camera_factory=lambda serial: AravisGStreamerCamera(serial, settings, camera_config={serial: {}}),
            reconcile_addresses=False,
            prewarm_hardware=False,
        )
        camera = loader.cameralist[0]
        record = {}
        update_encoded = camera._update_encoded_frame

        def record_frame(jpeg, *args, **kwargs):
            update_encoded(jpeg, *args, **kwargs)
            frame_id, cached = camera.get_frame()
            record[frame_id] = jpeg_level(cached)[0]

        camera._update_encoded_frame = record_frame
        server = camera_server_daemon(loader=loader, start_threads=False, preview_port=0)
        with patch("paradex.io.camera_system.camera_server_daemon.ThreadingHTTPServer", LocalHTTPServer):
            server._start_preview_server()
        port = server._preview_server.server_port
        stop = threading.Event()

        def feed():
            index = 0
            while not stop.is_set():
                if camera._appsrc is not None:
                    buffer = Gst.Buffer.new_allocate(None, WIDTH * HEIGHT, None)
                    buffer.fill(0, bayer_frame(index))
                    camera._appsrc.emit("push-buffer", buffer)
                    index += 1
                time.sleep(1.0 / 30)

        with patch.object(camera, "prepare_hardware"), patch.object(camera, "_set_session_acquisition_mode"):
            camera.prepare("stream", False, None, 30)
        camera.start_prepared()
        feeder = threading.Thread(target=feed, daemon=True)
        feeder.start()
        try:
            cameras = json.loads(urllib.request.urlopen("http://127.0.0.1:{}/cameras".format(port), timeout=5).read())
            self.assertEqual(cameras["tracker_stream"]["width"], 1024)
            received = []
            with urllib.request.urlopen(
                "http://127.0.0.1:{}/stream_small/cam-a?max_fps=30".format(port), timeout=5
            ) as response:
                while len(received) < 15:
                    frame_id, _send_ns, size = struct.unpack("!QQI", response.read(20))
                    received.append((frame_id, response.read(size)))
            deadline = time.monotonic() + 2.0
            while camera._tracker_clients and time.monotonic() < deadline:
                time.sleep(0.05)  # the server notices the closed socket on its next write
            self.assertEqual(camera._tracker_clients, 0)
            single = urllib.request.urlopen("http://127.0.0.1:{}/frame_small/cam-a".format(port), timeout=5)
            self.assertEqual(jpeg_level(single.read())[1], (768, 1024))
            with self.assertRaises(urllib.error.HTTPError) as missing:
                urllib.request.urlopen("http://127.0.0.1:{}/stream_small/nope".format(port), timeout=5)
            self.assertEqual(missing.exception.code, 404)
        finally:
            stop.set()
            feeder.join(timeout=2)
            camera.stop()
            server.close()
        ids = [frame_id for frame_id, _ in received]
        self.assertEqual(ids, sorted(set(ids)))
        for frame_id, jpeg in received:
            value, shape = jpeg_level(jpeg)
            self.assertEqual(shape, (768, 1024))
            self.assertLess(abs(value - record[frame_id]), 3.0, frame_id)


if __name__ == "__main__":
    unittest.main()

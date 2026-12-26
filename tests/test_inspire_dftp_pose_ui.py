import copy
import json
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
from viser import CameraHandle

from paradex.retargetor.experiment.inspire_dftp_pose_ui import (
    ACTION_NAMES,
    InspireDFTPPoseStudio,
    PoseStore,
    REPO,
    action_to_preview,
    capture_manus,
    hand_camera,
)
from paradex.retargetor.inspire_dftp_calibrated import InspireDFTPCalibration, ergonomic_features


def manus_data():
    ergonomics = {
        f"{finger}{joint}Stretch": 15.0
        for finger in ("Pinky", "Ring", "Middle", "Index")
        for joint in ("MCP", "PIP", "DIP")
    }
    ergonomics.update(ThumbMCPStretch=20.0, ThumbMCPSpread=25.0, ThumbDIPStretch=15.0)
    return {
        "Left": {"wrist": np.eye(4)}, "Right": {"wrist": np.eye(4)}, "time": 123.5,
        "ergonomics": {"Left": ergonomics, "Right": ergonomics},
    }


def store(tmp_path, side="left"):
    urdf = REPO / "rsc/robot" / ("inspire_left.urdf" if side == "left" else "inspire_float.urdf")
    return PoseStore(tmp_path, side, urdf)


def test_named_records_keep_unicode_and_source_separate_from_target(tmp_path):
    poses = store(tmp_path)
    data = manus_data()
    capture = capture_manus(data, "left")
    original = copy.deepcopy(capture)
    target = [1000, 900, 800, 123, 600, 500]
    record = poses.save(capture, "엄지–검지 접촉", "다른 손가락은 편 상태", target, {})
    capture["manus_frame"]["wrist"][0][0] = 99
    loaded = poses.load(record["id"])
    assert loaded["name"] == "엄지–검지 접촉"
    assert loaded["description"] == "다른 손가락은 편 상태"
    assert loaded["capture"] == original
    assert loaded["target_action_raw"] == target
    assert loaded["action_order"] == list(ACTION_NAMES)
    assert loaded["hand_side"] == "left"


def test_rename_updates_existing_id_and_new_pose_allocates_another(tmp_path):
    poses = store(tmp_path)
    capture = capture_manus(manus_data(), "left")
    original = poses.save(capture, "first", "description", [1000] * 6, {})
    renamed = poses.save(capture, "주먹", "new description", [0] * 6, {}, original["id"])
    assert renamed["id"] == original["id"]
    assert renamed["created_at"] == original["created_at"]
    new = poses.save(capture, "주먹", "another capture", [0] * 6, {})
    assert new["id"] != original["id"]
    assert len(poses.list_poses()) == 2


def test_user_label_is_not_used_as_a_path(tmp_path):
    poses = store(tmp_path)
    record = poses.save(capture_manus(manus_data(), "left"), "../../pose", "", [1000] * 6, {})
    assert (tmp_path / f"{record['id']}.json").is_file()
    with pytest.raises(ValueError, match="six ASCII"):
        poses.load("../../pose")


@pytest.mark.parametrize("target", [[-1] * 6, [1001] * 6, [float('nan')] * 6, [0] * 5])
def test_invalid_targets_are_not_saved(tmp_path, target):
    poses = store(tmp_path)
    with pytest.raises(ValueError):
        poses.save(capture_manus(manus_data(), "left"), "pose", "", target, {})
    assert not list(tmp_path.glob("*.json"))


def test_empty_name_and_missing_capture_are_not_saved(tmp_path):
    poses = store(tmp_path)
    with pytest.raises(ValueError, match="pose name"):
        poses.save(capture_manus(manus_data(), "left"), "  ", "", [0] * 6, {})
    with pytest.raises(ValueError, match="Capture a MANUS"):
        poses.save(None, "named", "", [0] * 6, {})


def test_stale_input_does_not_capture():
    data = manus_data()
    data["Left"] = None
    with pytest.raises(ValueError, match="No fresh left"):
        capture_manus(data, "left")


def test_wrong_hand_and_changed_urdf_are_rejected(tmp_path):
    poses = store(tmp_path)
    record = poses.save(capture_manus(manus_data(), "left"), "pose", "", [0] * 6, {})
    with pytest.raises(ValueError, match="other hand"):
        store(tmp_path, "right").load(record["id"])
    path = tmp_path / f"{record['id']}.json"
    record["robot"]["urdf_sha256"] = "changed"
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="URDF differs"):
        poses.load(record["id"])


@pytest.mark.parametrize("side", ["left", "right"])
def test_live_capture_edit_save_and_offline_reopen(monkeypatch, tmp_path, side):
    class Receiver:
        def __init__(self, **kwargs):
            assert kwargs == {"hand_side": side, "require_left_control": False, "use_vive": False}
            self.data = manus_data()

        def get_data(self):
            return self.data

        def end(self):
            pass

    def no_hardware(*args, **kwargs):
        pytest.fail("Pose UI must not open robot hardware")

    monkeypatch.setattr("paradex.io.teleop.vive.receiver.ViveManusROSReceiver", Receiver)
    monkeypatch.setattr("paradex.io.robot_controller.get_hand", no_hardware)
    studio = InspireDFTPPoseStudio(output=tmp_path, side=side, port=0)
    try:
        studio.tick()
        base = studio.target.copy()
        studio.residual[3] = -100
        studio.tick()
        np.testing.assert_allclose(studio.target, np.clip(base + studio.residual, 0, 1000))
        studio.tick()
        np.testing.assert_allclose(studio.target, np.clip(base + studio.residual, 0, 1000))
        studio.teleop.data["ergonomics"][side.title()]["IndexPIPStretch"] += 10
        studio.tick()
        assert studio.live_base[3] != base[3]
        assert studio.residual[3] == -100
        np.testing.assert_allclose(studio.target, np.clip(studio.live_base + studio.residual, 0, 1000))
        studio.teleop.data = manus_data()
        studio.tick()
        studio.process_action("reset_residual")
        np.testing.assert_allclose(studio.target, base)
        studio.process_action("edit")
        assert all(not handle.disabled for handle in studio.sliders)
        assert studio.capture is None and studio.save_button.disabled
        studio.target[2] = 222
        studio.name_input.value = "엄지–중지 접촉"
        studio.description_input.value = "검지·약지·새끼는 편다"
        studio.process_action("capture")
        assert studio.target[2] == 222  # Attach MANUS without discarding manual edits.
        captured = copy.deepcopy(studio.capture)
        studio.target[3] = 123.0
        studio.process_action("save")
        assert studio.pose_id == "000000"
        assert all(not slider.disabled for slider in studio.sliders)
        studio.process_action("resume")
        assert studio.save_button.disabled
        studio.tick()
        assert studio.target[3] == 123  # Saving updates live calibration immediately.
        assert studio.target[2] == 222
        studio.calibrated_input.value = False
        studio.tick()
        np.testing.assert_allclose(studio.target, base)
        studio.process_action("new")
        assert studio.pose_id is None and studio.capture is None
        studio.process_action("load")
        assert studio.capture == captured
        assert studio.target[3] == 123.0
        studio.teleop.data["ergonomics"][side.title()]["IndexPIPStretch"] += 5
        studio.process_action("capture")
        assert studio.target[3] == 123  # Recapture keeps the desired robot target.
        assert studio.capture != captured
    finally:
        studio.close()

    offline = InspireDFTPPoseStudio(output=tmp_path, side=side, offline=True, port=0)
    try:
        offline.process_action("load")
        assert offline.name_input.value == "엄지–중지 접촉"
        assert offline.description_input.value == "검지·약지·새끼는 편다"
        np.testing.assert_allclose(offline.target[3], 123.0)
        assert offline.teleop is None
        assert offline.capture_button.disabled
        qpos = action_to_preview(offline.target, side, offline.limits)
        assert set(qpos).issubset(offline.robot.urdf.get_joint_names())
        assert offline.robot.urdf.scene.bounds is not None
        assert not offline.viewer.load_saved_view_on_connect
        client = SimpleNamespace(
            atomic=nullcontext,
            _websock_connection=SimpleNamespace(queue_message=lambda message: None),
        )
        client.camera = CameraHandle(client)
        # Initialize as an already-connected browser at the default distant view.
        state = client.camera._state
        state.position = np.array([3.0, 3.0, 3.0])
        state.look_at = np.zeros(3)
        state.up_direction = np.array([0.0, 0.0, 1.0])
        state.image_width, state.image_height = 1500, 1000
        state.update_timestamp = 1.0
        offline.focus_hand(client)
        np.testing.assert_allclose(
            client.camera.look_at, offline.robot.urdf.scene.bounds.mean(axis=0),
        )
        assert all(offline.limits[name][0] <= value <= offline.limits[name][1] for name, value in qpos.items())
        offline.name_input.value = "수정한 이름"
        offline.process_action("save")
        assert offline.store.load("000000")["capture"] == captured
        assert len(offline.store.list_poses()) == 1
    finally:
        offline.close()


@pytest.mark.parametrize("aspect", [0.5, 1.0, 2.0])
def test_hand_focus_centers_translated_hand_and_fits_viewport(aspect):
    bounds = np.array([[0.46, 0.38, 0.0], [0.56, 0.55, 0.25]])
    settings = hand_camera(bounds, np.eye(3), aspect)
    center = bounds.mean(axis=0)
    np.testing.assert_allclose(settings["look_at"], center)
    radius = np.linalg.norm(bounds[1] - bounds[0]) / 2
    distance = np.linalg.norm(settings["position"] - center)
    angular_radius = np.arcsin(radius / distance)
    assert angular_radius < settings["fov"] / 2
    assert angular_radius < np.arctan(np.tan(settings["fov"] / 2) * aspect)
    assert settings["near"] < distance - radius
    assert settings["far"] > distance + radius


def test_calibration_exact_local_and_original_outside_support(tmp_path):
    poses = store(tmp_path)
    capture = capture_manus(manus_data(), "left")
    source = np.asarray(capture["source_action_raw"])
    target = np.array([0, 200, 400, 600, 800, 1000])
    record = poses.save(capture, "주먹", "원하는 손 자세", target, {})
    mapping = InspireDFTPCalibration([record])
    ergonomics = capture["manus_ergonomics"]
    np.testing.assert_allclose(mapping.apply(source, ergonomics), target)
    nearby = {key: value + 5 for key, value in ergonomics.items()}
    corrected = mapping.apply(source, nearby)
    assert np.linalg.norm(corrected - target) < np.linalg.norm(source - target)
    distant = {key: value + 90 for key, value in ergonomics.items()}
    np.testing.assert_allclose(mapping.apply(source, distant), source)
    np.testing.assert_allclose(InspireDFTPCalibration([]).apply(source, ergonomics), source)


def test_conflicting_capture_does_not_modify_dataset(tmp_path):
    poses = store(tmp_path)
    capture = capture_manus(manus_data(), "left")
    original = poses.save(capture, "first", "", [0] * 6, {})
    with pytest.raises(ValueError, match="Identical MANUS"):
        poses.save(capture, "conflict", "", [1000] * 6, {})
    assert poses.list_poses() == [(original["id"], "first")]
    assert poses.load(original["id"])["target_action_raw"] == [0] * 6


def test_calibration_uses_unsaturated_angles_and_rejects_bad_values():
    ergonomics = manus_data()["ergonomics"]["Left"]
    assert ergonomic_features(ergonomics).shape == (15,)
    changed = dict(ergonomics, IndexPIPStretch=120)
    assert not np.array_equal(ergonomic_features(ergonomics), ergonomic_features(changed))
    with pytest.raises(ValueError, match="finite"):
        ergonomic_features(dict(ergonomics, IndexPIPStretch=float("nan")))


def test_capture_then_save_without_name_and_failed_save_feedback(monkeypatch, tmp_path, capsys):
    class Receiver:
        def __init__(self, **kwargs):
            pass

        def get_data(self):
            data = manus_data()
            del data["ergonomics"]["Left"]["ThumbDIPStretch"]
            return data

        def end(self):
            pass

    monkeypatch.setattr("paradex.io.teleop.vive.receiver.ViveManusROSReceiver", Receiver)
    studio = InspireDFTPPoseStudio(output=tmp_path, port=0)
    try:
        studio.actions.put("capture")
        studio.actions.put("save")
        studio.tick()
        assert studio.name_input.value == "left pose 1"
        assert studio.store.load("000000")["name"] == "left pose 1"
        assert "File:" in studio.save_feedback.content
        assert str(tmp_path / "000000.json") in studio.save_feedback.content
        assert "1 poses saved on disk" in studio.save_feedback.content
        assert str(tmp_path / "000000.json") in capsys.readouterr().out
        studio.process_action("resume")
        studio.actions.put("save")
        studio.tick()
        assert "save failed" in studio.save_feedback.content
        assert "Capture or load" in studio.save_feedback.content
        studio.tick()  # Live preview must not erase the actionable error.
        assert "save failed" in studio.save_feedback.content
        assert len(studio.store.list_poses()) == 1
    finally:
        studio.close()


@pytest.mark.parametrize("side", ["left", "right"])
def test_physical_hand_follows_manual_loaded_and_live_targets(monkeypatch, tmp_path, side):
    sent, connections, ended = [], [], []

    class Receiver:
        data = manus_data()

        def __init__(self, **kwargs):
            pass

        def get_data(self):
            return self.data

        def end(self):
            ended.append("receiver")

    def get_hand(name, **kwargs):
        connections.append((name, kwargs))
        return SimpleNamespace(move=lambda action: sent.append(action.copy()), end=lambda: ended.append("hand"))

    monkeypatch.setattr("paradex.io.teleop.vive.receiver.ViveManusROSReceiver", Receiver)
    monkeypatch.setattr("paradex.io.robot_controller.get_hand", get_hand)
    monkeypatch.setattr("paradex.utils.system.network_info", {
        "inspire_ip": {side: {"ip": "192.168.99.210", "interface": "configured-port"}},
    })
    studio = InspireDFTPPoseStudio(
        output=tmp_path, side=side, port=0, drive_hand=True,
        inspire_interface="enp8s0f1", inspire_ip="192.168.11.210",
    )
    try:
        name, settings = connections[0]
        assert name == "inspire_dftp" and settings["ip"] is True
        assert settings["hand_side"] == side
        assert settings["host"] == "192.168.11.210"
        assert settings["interface"] == "enp8s0f1"
        assert settings["force_limits"][4] == (400 if side == "left" else 600)
        assert not sent
        studio.tick()
        np.testing.assert_array_equal(sent[-1], np.rint(studio.target).astype(int))
        assert np.issubdtype(sent[-1].dtype, np.integer)
        count = len(sent)
        studio.teleop.data[side.title()] = None
        studio.tick()
        assert len(sent) == count  # Lost MANUS holds the last controller target.
        studio.process_action("edit")
        studio.target[:] = [100, 200, 300, 400, 500, 600]
        studio.tick()
        np.testing.assert_array_equal(sent[-1], studio.target)
        assert studio.capture is None  # Manual commands do not require capture.
        studio.hardware_enabled.value = False
        count = len(sent)
        studio.target[:] = 0
        studio.tick()
        assert len(sent) == count
        studio.hardware_enabled.value = True
        record = studio.store.save(capture_manus(manus_data(), side), "stored", "", [321] * 6, {})
        studio._refresh_saved()
        studio.process_action("load")
        studio.tick()
        np.testing.assert_array_equal(sent[-1], record["target_action_raw"])
    finally:
        studio.close()
    assert ended == ["receiver", "hand"]


def test_offline_hardware_uses_side_configuration_and_waits_for_edit(monkeypatch, tmp_path):
    connections, sent = [], []

    def get_hand(name, **kwargs):
        connections.append(kwargs)
        return SimpleNamespace(move=lambda action: sent.append(action.copy()), end=lambda: None)

    monkeypatch.setattr("paradex.io.robot_controller.get_hand", get_hand)
    monkeypatch.setattr("paradex.utils.system.network_info", {
        "inspire_ip": {"left": {"ip": "192.168.11.210", "interface": "enp8s0f1"}},
    })
    studio = InspireDFTPPoseStudio(output=tmp_path, offline=True, port=0, drive_hand=True)
    try:
        assert connections[0]["interface"] == "enp8s0f1"
        assert connections[0]["host"] == "192.168.11.210"
        studio.tick()
        assert not sent
        studio.process_action("edit")
        studio.target[:] = 123
        studio.tick()
        np.testing.assert_array_equal(sent[-1], [123] * 6)
        studio.target[0] = float("nan")
        studio.tick()
        assert not studio.hardware_enabled.value
        assert len(sent) == 1
    finally:
        studio.close()

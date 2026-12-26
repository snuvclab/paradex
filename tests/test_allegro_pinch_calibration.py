import copy
import json
import threading
import time

import numpy as np
import pytest

from paradex.retargetor.experiment.allegro_pinch_calibration_ui import (
    ANCHOR_POSES,
    DEFAULT_URDF_DIR,
    PinchCalibrationStudio,
    load_historical_mapper,
    prepare_hand_preview,
    replace_anchor,
)


@pytest.fixture(scope="module")
def historical():
    return load_historical_mapper()


def synthetic_frame():
    frame = {"wrist": np.eye(4)}
    for i, finger in enumerate(("thumb", "index", "middle", "ring", "pinky")):
        matrix = np.eye(4)
        matrix[:3, 3] = (i * 0.02, 0.1, 0.01)
        frame[finger + "_tip"] = matrix
    return frame


def ergonomic_angles(mapper):
    return {
        **{name: 10.0 for name in mapper["_ALLEGRO_V5_ERGONOMIC_FIELDS"]},
        **{name: 10.0 for name in (
            "ThumbPIPStretch", "ThumbDIPStretch", "IndexSpread", "MiddleSpread", "RingSpread"
        )},
    }


@pytest.mark.parametrize("label", list(ANCHOR_POSES)[:7])
def test_replace_changes_only_selected_anchor_and_exactly_replays_target(historical, label):
    mapper, base = historical
    original = copy.deepcopy(base)
    index = base["anchor_sample_ids"].index(ANCHOR_POSES[label])
    frame = synthetic_frame()
    ergonomics = ergonomic_angles(mapper)
    target = np.asarray(base["anchor_target_actions_rad"][index]).copy()
    target[15] = 0.25
    updated = replace_anchor(base, mapper, label, frame, ergonomics, target)
    assert base == original
    for key in ("anchor_raw_actions_rad", "anchor_manus_tip_features_m",
                "anchor_manus_ergonomic_features_deg", "anchor_target_actions_rad"):
        for i in range(7):
            if i != index:
                assert updated[key][i] == base[key][i]
    # Exercise the actual historical loader and mapper with the new data.
    import tempfile
    from pathlib import Path
    previous_path = mapper["_ALLEGRO_V5_DIRECT_ANCHOR_CONFIG"]
    previous_cache = mapper["_ALLEGRO_V5_DIRECT_ANCHOR_DATA"]
    try:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "anchors.json"
            path.write_text(json.dumps(updated))
            mapper["_ALLEGRO_V5_DIRECT_ANCHOR_CONFIG"] = path
            mapper["_ALLEGRO_V5_DIRECT_ANCHOR_DATA"] = None
            np.testing.assert_allclose(mapper["allegro_v5"](frame, ergonomics=ergonomics), target, atol=1e-12)
    finally:
        mapper["_ALLEGRO_V5_DIRECT_ANCHOR_CONFIG"] = previous_path
        mapper["_ALLEGRO_V5_DIRECT_ANCHOR_DATA"] = previous_cache


def test_incomplete_manus_capture_is_rejected(historical):
    mapper, base = historical
    with pytest.raises(ValueError):
        replace_anchor(base, mapper, "thumb-index", synthetic_frame(), {}, np.zeros(16))


def test_calibrated_preview_contains_only_hand_and_maps_raw_joint_values(tmp_path):
    from paradex.retargetor.allegro_alignment import (
        ALLEGRO_RETARGETER_JOINT_NAMES,
        retargeter_action_to_urdf_qpos,
    )
    from paradex.visualization.robot import RobotModule

    path, contract = prepare_hand_preview(DEFAULT_URDF_DIR, tmp_path)
    model = RobotModule(str(path))
    assert set(model.get_joint_names()) == {f"joint_{index}_0" for index in range(16)}
    assert "joint1" not in model.get_joint_names()
    assert "palm_link" in model.urdf.link_map
    assert "link6" not in model.urdf.link_map
    action = np.linspace(0.1, 0.4, 16)
    qpos = retargeter_action_to_urdf_qpos(action)
    mapped = {
        preview_name: gain * qpos[name] + offset
        for name, (preview_name, gain, offset) in contract.items()
    }
    assert list(mapped) == [contract[name][0] for name in ALLEGRO_RETARGETER_JOINT_NAMES]
    for index in range(16):
        assert mapped[f"joint_{index}_0"] == pytest.approx(
            contract[ALLEGRO_RETARGETER_JOINT_NAMES[index]][1] * action[index]
            + contract[ALLEGRO_RETARGETER_JOINT_NAMES[index]][2]
        )


def test_out_of_limit_target_is_rejected(historical):
    mapper, base = historical
    with pytest.raises(ValueError, match="joint limits"):
        replace_anchor(base, mapper, "thumb-index", synthetic_frame(),
                             ergonomic_angles(mapper), np.full(16, 99.0))


@pytest.mark.parametrize("drive_hand, speed", [(False, None), (True, None), (True, 0.25)])
def test_physical_option_sends_displayed_pose_and_preserves_capture(monkeypatch, tmp_path, drive_hand, speed):
    import paradex.retargetor.experiment.allegro_retargeter_alignment_ui as base_ui
    from paradex.retargetor.allegro_alignment import retargeter_action_to_urdf_qpos

    mapper, config = load_historical_mapper()

    class Receiver:
        def __init__(self, **kwargs):
            pass

        def get_data(self):
            return {"Right": synthetic_frame(), "ergonomics": {"Right": ergonomic_angles(mapper)}}

        def end(self):
            pass

    class Hand:
        def __init__(self):
            self.command_paused_event = threading.Event()
            self.moves = []
            self.slew = []
            self.feedback = {"is_connected": False, "qpos": np.full(16, 0.1),
                             "state_monotonic_time": time.monotonic()}
            self.ended = False

        def get_data(self):
            return self.feedback

        def set_command_slew_rate(self, rate, *, initial_action):
            self.slew.append((rate, initial_action.copy()))

        def move(self, target):
            self.moves.append(target.copy())

        def end(self):
            self.ended = True

    hand = Hand()
    opened = []

    def get_hand(name, **kwargs):
        assert drive_hand, "Default simulation must not open robot hardware"
        assert (name, kwargs) == ("allegro_v5", {"hand_side": "right"})
        opened.append(name)
        return hand

    viewer_type = base_ui.ViserViewer

    def viewer(**kwargs):
        return viewer_type(server_port=0, **kwargs)

    monkeypatch.setattr(base_ui, "ViserViewer", viewer)
    monkeypatch.setattr(base_ui, "ViveManusROSReceiver", Receiver)
    monkeypatch.setattr("paradex.io.robot_controller.get_hand", get_hand)
    options = {} if speed is None else {"hand_speed_rad_s": speed}
    studio = PinchCalibrationStudio(tmp_path, drive_hand=drive_hand, **options)
    try:
        studio.show_selected_target()
        assert all(not slider.disabled for slider in studio.sliders.values())
        assert studio.frozen_capture is None
        assert studio.save_target_button.disabled
        studio._send_right_hand_command()
        assert not hand.moves
        if not drive_hand:
            assert not opened
            return
        assert hand.command_paused_event.is_set()
        hand.feedback.update(is_connected=True, state_monotonic_time=time.monotonic())
        expected = np.asarray(config["anchor_target_actions_rad"][0])
        studio._send_right_hand_command()
        np.testing.assert_allclose(hand.moves[-1], expected)
        np.testing.assert_allclose(hand.slew[0][1], hand.feedback["qpos"])
        assert hand.slew[0][0] == (2.0 if speed is None else speed)
        assert not hand.command_paused_event.is_set()
        assert studio.hand_qpos == retargeter_action_to_urdf_qpos(expected)

        # Manual editing also works on the current pose before a MANUS capture.
        studio.preview_paused = False
        studio.edit_current_pose()
        assert studio.preview_paused
        assert studio.save_target_button.disabled
        edited_without_capture = expected.copy()
        edited_without_capture[15] = 0.3
        studio.set_hand_qpos(retargeter_action_to_urdf_qpos(edited_without_capture))
        hand.feedback["state_monotonic_time"] = time.monotonic()
        studio._send_right_hand_command()
        np.testing.assert_allclose(hand.moves[-1], edited_without_capture)
        with pytest.raises(ValueError, match="Capture a MANUS pose"):
            studio._save_anchor()
        assert not studio.anchor_path.exists()

        studio.capture_snapshot()
        edited = expected.copy()
        edited[15] = 0.25
        studio.set_hand_qpos(retargeter_action_to_urdf_qpos(edited))
        hand.feedback["state_monotonic_time"] = time.monotonic()
        studio._send_right_hand_command()
        np.testing.assert_allclose(hand.moves[-1], edited)
        studio._save_anchor()
        np.testing.assert_allclose(studio.captures["pose-000000"]["target_action_rad"], edited)

        original_capture = copy.deepcopy(studio.captures["pose-000000"])
        previous_config = copy.deepcopy(studio.config)
        studio.show_selected_target()
        assert not studio.save_target_button.disabled
        assert studio.frozen_capture is not studio.captures["pose-000000"]
        reedited = edited.copy()
        reedited[15] = 0.4
        studio.set_hand_qpos(retargeter_action_to_urdf_qpos(reedited))
        studio._save_anchor()
        saved_capture = json.loads(studio.session_path.read_text())["captures"]["pose-000000"]
        for key in ("manus_frame", "manus_ergonomics", "captured_at"):
            assert saved_capture[key] == original_capture[key]
        np.testing.assert_allclose(saved_capture["target_action_rad"], reedited)
        for key in ("anchor_raw_actions_rad", "anchor_manus_tip_features_m",
                    "anchor_manus_ergonomic_features_deg"):
            assert studio.config[key] == previous_config[key]
        assert studio.config["anchor_target_actions_rad"][1:] == previous_config["anchor_target_actions_rad"][1:]
        # Continue hardware checks with the original edited target.
        studio.set_hand_qpos(retargeter_action_to_urdf_qpos(edited))

        hand.feedback["state_monotonic_time"] = time.monotonic() - 1
        sent = len(hand.moves)
        studio._send_right_hand_command()
        assert len(hand.moves) == sent
        assert hand.command_paused_event.is_set()
        hand.feedback["state_monotonic_time"] = time.monotonic()
        studio._send_right_hand_command()
        assert not hand.command_paused_event.is_set()

        studio.preview_paused = False
        studio.latest_manus_action = None
        sent = len(hand.moves)
        studio._send_right_hand_command()
        assert len(hand.moves) == sent
        studio.latest_manus_action = edited
        studio._send_right_hand_command()
        assert len(hand.moves) == sent + 1
        np.testing.assert_allclose(hand.moves[-1], edited)

        invalid = edited.copy()
        invalid[0] = 99.0
        studio.set_hand_qpos(retargeter_action_to_urdf_qpos(invalid))
        with pytest.raises(ValueError, match="physical joint limits"):
            studio._send_right_hand_command()
        assert hand.command_paused_event.is_set()

        studio.set_hand_qpos(retargeter_action_to_urdf_qpos(edited))
        previous = copy.deepcopy(studio.config)
        studio.pose_selector.value = "pose-000008"
        studio.show_selected_target()
        assert studio.frozen_capture is None
        new_frame = synthetic_frame()
        new_frame["index_tip"][1, 3] += 0.04
        new_ergonomics = {key: value + 15.0 for key, value in ergonomic_angles(mapper).items()}
        studio.teleop.get_data = lambda: {
            "Right": new_frame, "ergonomics": {"Right": new_ergonomics},
        }
        studio.capture_snapshot()
        studio._save_anchor()
        assert studio.config["anchor_sample_ids"] == previous["anchor_sample_ids"] + ["000008"]
        for key in ("anchor_raw_actions_rad", "anchor_manus_tip_features_m",
                    "anchor_manus_ergonomic_features_deg", "anchor_target_actions_rad"):
            assert studio.config[key][:7] == previous[key]
            assert len(studio.config[key]) == 8
        from paradex.retargetor.allegro_v5_calibrated import AllegroV5CalibratedRetargeter
        retargeter = AllegroV5CalibratedRetargeter(studio.anchor_path)
        np.testing.assert_allclose(
            retargeter(new_frame, ergonomics=new_ergonomics), edited, atol=1e-12,
        )
        studio.show_selected_target()
        assert not studio.save_target_button.disabled
    finally:
        studio.close()
        studio.viewer.server.stop()
    assert hand.ended


@pytest.mark.parametrize("speed", [0, -1, float("nan"), float("inf")])
def test_invalid_hand_speed_is_rejected_before_hardware_start(tmp_path, speed):
    with pytest.raises(ValueError, match="positive and finite"):
        PinchCalibrationStudio(tmp_path, drive_hand=True, hand_speed_rad_s=speed)


def test_named_new_pose_can_be_saved_and_reloaded(monkeypatch, tmp_path):
    import paradex.retargetor.experiment.allegro_retargeter_alignment_ui as base_ui
    from paradex.retargetor.allegro_v5_calibrated import AllegroV5CalibratedRetargeter

    mapper, base = load_historical_mapper()
    eighth_frame = synthetic_frame()
    eighth_frame["index_tip"][1, 3] += 0.03
    eighth = replace_anchor(
        base, mapper, "pose-000008", eighth_frame, ergonomic_angles(mapper),
        base["anchor_target_actions_rad"][0],
    )
    (tmp_path / "anchors.json").write_text(json.dumps(eighth))

    class Receiver:
        def __init__(self, **kwargs):
            pass

        def get_data(self):
            return {"Right": synthetic_frame(),
                    "ergonomics": {"Right": ergonomic_angles(mapper)}}

        def end(self):
            pass

    viewer_type = base_ui.ViserViewer
    monkeypatch.setattr(base_ui, "ViserViewer", lambda **kwargs: viewer_type(server_port=0, **kwargs))
    monkeypatch.setattr(base_ui, "ViveManusROSReceiver", Receiver)

    studio = PinchCalibrationStudio(tmp_path)
    try:
        with pytest.raises(ValueError, match="Enter a pose name"):
            studio.add_new_pose("  ")
        with pytest.raises(ValueError, match="already exists"):
            studio.add_new_pose("THUMB-INDEX")
        sample_id = studio.add_new_pose("custom pinch")
        assert sample_id == "000009"
        assert studio.pose_selector.value == "custom pinch"
        assert studio.save_target_button.disabled
        studio.capture_snapshot()
        studio._save_anchor()
        assert studio.config["anchor_sample_ids"][-1] == sample_id
        assert json.loads(studio.session_path.read_text())["pose_ids"]["custom pinch"] == sample_id
        retargeter = AllegroV5CalibratedRetargeter(studio.anchor_path)
        np.testing.assert_allclose(
            retargeter(synthetic_frame(), ergonomics=ergonomic_angles(mapper)),
            studio.config["anchor_target_actions_rad"][-1], atol=1e-12,
        )
    finally:
        studio.close()
        studio.viewer.server.stop()

    reopened = PinchCalibrationStudio(tmp_path)
    try:
        assert "custom pinch" in reopened.pose_selector.options
        reopened.pose_selector.value = "custom pinch"
        reopened.show_selected_target()
        assert not reopened.save_target_button.disabled
        assert reopened.add_new_pose("another pinch") == "000010"
        with pytest.raises(ValueError, match="Confirm delete"):
            reopened.delete_selected_pose()
        reopened.delete_pose_confirm.value = True
        reopened.delete_selected_pose()
        assert "another pinch" not in reopened.pose_ids
        assert "000010" not in reopened.config["anchor_sample_ids"]
        reopened.pose_selector.value = "custom pinch"
        reopened.delete_pose_confirm.value = True
        reopened.delete_selected_pose()
        assert "custom pinch" not in reopened.pose_ids
        assert sample_id not in reopened.config["anchor_sample_ids"]
        assert "custom pinch" not in json.loads(reopened.session_path.read_text())["captures"]
        assert sample_id not in json.loads(reopened.anchor_path.read_text())["anchor_sample_ids"]
        reopened.pose_selector.value = "thumb-index"
        reopened.delete_pose_confirm.value = True
        with pytest.raises(ValueError, match="Built-in"):
            reopened.delete_selected_pose()
    finally:
        reopened.close()
        reopened.viewer.server.stop()

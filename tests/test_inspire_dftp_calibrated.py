import json

import numpy as np
import pytest

from paradex.retargetor.experiment.inspire_dftp_pose_ui import PoseStore, REPO, capture_manus
from paradex.retargetor.hand_regargetor import allegro_v5, inspire
from paradex.retargetor.inspire_dftp_calibrated import InspireDFTPCalibratedRetargeter
from paradex.retargetor.unimanual import Retargetor


@pytest.fixture
def saved_poses(tmp_path):
    ergonomics = {
        f"{finger}{joint}Stretch": 15.0
        for finger in ("Pinky", "Ring", "Middle", "Index")
        for joint in ("MCP", "PIP", "DIP")
    }
    ergonomics.update(ThumbMCPStretch=20.0, ThumbMCPSpread=25.0, ThumbDIPStretch=15.0)
    data = {"Left": {"wrist": np.eye(4)}, "Right": {"wrist": np.eye(4)},
            "time": 123.5, "ergonomics": {"Left": ergonomics, "Right": ergonomics}}
    targets = {"Left": [123, 234, 345, 456, 567, 678], "Right": [100, 200, 300, 400, 500, 600]}
    stores = {}
    for side, urdf in (("left", "inspire_left.urdf"), ("right", "inspire_float.urdf")):
        stores[side] = PoseStore(tmp_path / side, side, REPO / "rsc/robot" / urdf)
        stores[side].save(capture_manus(data, side), "pose", "", targets[side.title()], {})
    return tmp_path, data, targets, stores


@pytest.mark.parametrize("side", ["Left", "Right"])
@pytest.mark.parametrize("hand", ["inspire", "inspire_dftp"])
def test_single_hand_replays_ui_target(saved_poses, side, hand):
    root, data, targets, _ = saved_poses
    retargetor = Retargetor(hand_name=hand, hand_side=side, inspire_retarget="calibrated", inspire_calibration=root)
    np.testing.assert_allclose(retargetor.get_hand_action(data), targets[side])


def test_bimanual_loads_separate_sides_and_preserves_other_hand_types(saved_poses):
    root, data, targets, _ = saved_poses
    both = Retargetor(hand_name="inspire_dftp", hand_side="Bimanual", inspire_retarget="calibrated", inspire_calibration=root)
    left, right = both.get_hand_action(data)
    np.testing.assert_allclose(left, targets["Left"])
    np.testing.assert_allclose(right, targets["Right"])
    mixed = Retargetor(hand_name_left="inspire_dftp", hand_name_right="allegro_v5", hand_side="Bimanual",
                       inspire_retarget="calibrated", inspire_calibration=root)
    assert mixed.hand_retargetor["Right"] is allegro_v5
    left, right = mixed.get_hand_action({**data, "Right": None})
    np.testing.assert_allclose(left, targets["Left"])
    assert right is None


def test_default_root_applies_saved_side_and_keeps_original_for_unsaved_side(saved_poses, monkeypatch, capsys):
    root, data, targets, _ = saved_poses
    (root / "right/000000.json").unlink()
    monkeypatch.setattr("paradex.retargetor.inspire_dftp_calibrated.DEFAULT_CALIBRATION_ROOT", root)
    retargetor = Retargetor(hand_name="inspire_dftp", hand_side="Bimanual", inspire_retarget="calibrated")
    left, right = retargetor.get_hand_action(data)
    np.testing.assert_allclose(left, targets["Left"])
    np.testing.assert_allclose(right, inspire(data["Right"], is_right=True, ergonomics=data["ergonomics"]["Right"]))
    assert "keeping original MANUS" in capsys.readouterr().out


def test_original_mode_ignores_saved_calibration(saved_poses):
    root, data, _, _ = saved_poses
    retargetor = Retargetor(hand_name="inspire_dftp", hand_side="Left", inspire_retarget="manus", inspire_calibration=root)
    np.testing.assert_allclose(retargetor.get_hand_action(data), inspire(data["Left"], is_right=False, ergonomics=data["ergonomics"]["Left"]))


def test_missing_explicit_directory_fails_instead_of_disabling_calibration(tmp_path):
    with pytest.raises(FileNotFoundError, match="--inspire-retarget manus"):
        Retargetor(hand_name="inspire_dftp", hand_side="Left", inspire_retarget="calibrated", inspire_calibration=tmp_path)


@pytest.mark.parametrize("field,value", [("hand", "allegro"), ("hand_side", "right"),
                                         ("action_order", []), ("robot", {"urdf_sha256": "changed"})])
def test_invalid_saved_records_fail_at_startup(saved_poses, field, value):
    root, _, _, _ = saved_poses
    path = root / "left/000000.json"
    record = json.loads(path.read_text())
    record[field] = value
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        InspireDFTPCalibratedRetargeter(root / "left")


def test_capture_snapshots_records_until_restart(saved_poses):
    root, data, targets, stores = saved_poses
    retargetor = InspireDFTPCalibratedRetargeter(root / "left")
    stores["left"].save(capture_manus(data, "left"), "updated", "", [500] * 6, {}, "000000")
    np.testing.assert_allclose(retargetor(data["Left"], ergonomics=data["ergonomics"]["Left"]), targets["Left"])
    updated = InspireDFTPCalibratedRetargeter(root / "left")
    np.testing.assert_allclose(updated(data["Left"], ergonomics=data["ergonomics"]["Left"]), [500] * 6)

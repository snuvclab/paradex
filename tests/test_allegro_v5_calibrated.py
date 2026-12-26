import json

import numpy as np
import pytest

from paradex.retargetor.allegro_v5_calibrated import AllegroV5CalibratedRetargeter
from paradex.retargetor.experiment.allegro_pinch_calibration_ui import (
    load_historical_mapper,
    replace_anchor,
)
from paradex.retargetor.hand_regargetor import allegro_v5, inspire
from paradex.retargetor.unimanual import Retargetor


@pytest.fixture
def saved_calibration(tmp_path):
    mapper, base = load_historical_mapper()
    frame = {"wrist": np.eye(4)}
    for index, finger in enumerate(("thumb", "index", "middle", "ring", "pinky")):
        frame[finger + "_tip"] = np.eye(4)
        frame[finger + "_tip"][:3, 3] = (0.02 * index, 0.1, 0.01)
    ergonomics = {
        **{name: 10.0 for name in mapper["_ALLEGRO_V5_ERGONOMIC_FIELDS"]},
        **{name: 10.0 for name in (
            "ThumbPIPStretch", "ThumbDIPStretch", "IndexSpread", "MiddleSpread", "RingSpread"
        )},
    }
    target = base["anchor_target_actions_rad"][2]
    config = replace_anchor(base, mapper, "thumb-index", frame, ergonomics, target)
    path = tmp_path / "anchors.json"
    path.write_text(json.dumps(config))
    return path, frame, ergonomics, target


def test_capture_retargetor_replays_saved_target(saved_calibration):
    path, frame, ergonomics, target = saved_calibration
    retargetor = Retargetor(hand_name="allegro_v5", allegro_retarget="calibrated",
                           allegro_calibration=path)
    output = retargetor.get_hand_action({"Right": frame, "ergonomics": {"Right": ergonomics}})
    np.testing.assert_allclose(output, target, atol=1e-12)


def test_mixed_bimanual_preserves_inspire(saved_calibration):
    path, frame, ergonomics, target = saved_calibration
    retargetor = Retargetor(hand_side="Bimanual", hand_name_left="inspire_dftp",
                           hand_name_right="allegro_v5", allegro_retarget="calibrated",
                           allegro_calibration=path)
    assert retargetor.hand_retargetor["Left"].func is inspire
    left, right = retargetor.get_hand_action({"Right": frame, "ergonomics": {"Right": ergonomics}})
    assert left is None
    np.testing.assert_allclose(right, target, atol=1e-12)


def test_original_direct_does_not_load_saved_calibration(tmp_path):
    retargetor = Retargetor(hand_name="allegro_v5", allegro_retarget="direct",
                           allegro_calibration=tmp_path / "missing.json")
    assert retargetor.hand_retargetor is allegro_v5


def test_other_hands_do_not_load_allegro_calibration(tmp_path):
    retargetor = Retargetor(hand_name="inspire_dftp", allegro_retarget="calibrated",
                           allegro_calibration=tmp_path / "missing.json")
    assert retargetor.hand_retargetor.func is inspire


def test_missing_calibration_does_not_fall_back(tmp_path):
    with pytest.raises(FileNotFoundError, match="--allegro-retarget direct"):
        AllegroV5CalibratedRetargeter(tmp_path / "missing.json")


def test_malformed_calibration_is_rejected(tmp_path):
    path = tmp_path / "anchors.json"
    path.write_text('{"schema_version": 99}')
    with pytest.raises(RuntimeError, match="Unsupported"):
        AllegroV5CalibratedRetargeter(path)


def test_running_capture_keeps_loaded_snapshot(saved_calibration):
    path, frame, ergonomics, target = saved_calibration
    mapper = AllegroV5CalibratedRetargeter(path)
    path.write_text("{}")
    np.testing.assert_allclose(mapper(frame, ergonomics=ergonomics), target, atol=1e-12)


def test_left_allegro_cannot_use_right_hand_calibration(tmp_path):
    with pytest.raises(ValueError, match="right hand only"):
        Retargetor(hand_side="Left", hand_name="allegro_v5", allegro_retarget="calibrated",
                   allegro_calibration=tmp_path / "missing.json")


@pytest.mark.parametrize("fraction", [0.9, 0.98])
def test_near_fist_reaches_saved_bend_without_changing_thumb(fraction):
    mapper, _ = load_historical_mapper()
    data = mapper["_load_allegro_v5_direct_anchor_data"]()
    align = mapper["_align_allegro_v5_action"]
    query = [
        (1 - fraction) * data[key][0] + fraction * data[key][1]
        for key in ("raw_features", "manus_tip_features", "manus_ergonomic_features")
    ]
    previous = align.__wrapped__(*query)
    result = align(*query)
    target = data["targets"][1]
    assert np.linalg.norm(result[:12] - target[:12]) < np.linalg.norm(previous[:12] - target[:12])
    np.testing.assert_array_equal(result[12:], previous[12:])
    assert (result >= data["safe_lower"]).all()
    assert (result <= data["safe_upper"]).all()
    if fraction == 0.98:
        np.testing.assert_allclose(result[:12], target[:12], atol=1e-12)


def test_open_and_pinch_neighborhoods_keep_previous_interpolation():
    mapper, _ = load_historical_mapper()
    data = mapper["_load_allegro_v5_direct_anchor_data"]()
    align = mapper["_align_allegro_v5_action"]
    for index in (0, 2, 3, 4):
        query = [
            data[key][index] + offset
            for key, offset in (("raw_features", 0.001), ("manus_tip_features", 0.0001),
                                ("manus_ergonomic_features", 0.1))
        ]
        np.testing.assert_array_equal(align(*query), align.__wrapped__(*query))


def test_closure_boost_preserves_all_saved_targets():
    mapper, _ = load_historical_mapper()
    data = mapper["_load_allegro_v5_direct_anchor_data"]()
    for action, tip, ergonomic, target in zip(
        data["raw_features"], data["manus_tip_features"],
        data["manus_ergonomic_features"], data["targets"],
    ):
        np.testing.assert_array_equal(mapper["_align_allegro_v5_action"](action, tip, ergonomic), target)


def test_missing_flexion_features_do_not_activate_closure_boost():
    mapper, _ = load_historical_mapper()
    data = mapper["_load_allegro_v5_direct_anchor_data"]()
    align = mapper["_align_allegro_v5_action"]
    action = data["raw_features"][1] + 0.001
    tip = data["manus_tip_features"][1] + 0.0001
    for ergonomic in (None, np.full(6, np.nan), np.zeros(5)):
        np.testing.assert_array_equal(align(action, tip, ergonomic), align.__wrapped__(action, tip, ergonomic))


@pytest.mark.parametrize("missing", [False, True])
def test_pinky_input_is_not_required_or_used_by_saved_retargeter(saved_calibration, missing):
    path, frame, ergonomics, target = saved_calibration
    retargeter = AllegroV5CalibratedRetargeter(path)
    frame = {name: matrix.copy() for name, matrix in frame.items()}
    ergonomics = dict(ergonomics)
    if missing:
        frame.pop("pinky_tip")
        for joint in ("MCP", "PIP", "DIP"):
            ergonomics.pop(f"Pinky{joint}Stretch", None)
    else:
        frame["pinky_tip"][:] = np.nan
        for joint in ("MCP", "PIP", "DIP"):
            ergonomics[f"Pinky{joint}Stretch"] = np.nan
    np.testing.assert_allclose(retargeter(frame, ergonomics=ergonomics), target, atol=1e-12)
    updated = replace_anchor(json.loads(path.read_text()), retargeter.mapper,
                             "thumb-index", frame, ergonomics, target)
    assert updated["anchor_manus_tip_features_m"][2][12:] == [0.0, 0.0, 0.0]
    assert updated["anchor_manus_ergonomic_features_deg"][2][5] == 0.0


def test_precomputed_pinky_features_do_not_affect_exact_pose_or_interpolation():
    mapper, _ = load_historical_mapper()
    data = mapper["_load_allegro_v5_direct_anchor_data"]()
    align = mapper["_align_allegro_v5_action"]
    for offset in (0.0, 0.001):
        for i in range(len(data["targets"])):
            action = data["raw_features"][i] + offset
            tip = data["manus_tip_features"][i].copy() + offset
            ergonomic = data["manus_ergonomic_features"][i].copy() + offset
            expected = align(action, tip, ergonomic)
            tip[12:] = np.nan
            ergonomic[5] = np.nan
            np.testing.assert_array_equal(align(action, tip, ergonomic), expected)


def fist_query(mapper, data, fractions):
    query = [data[key][0].copy() for key in (
        "raw_features", "manus_tip_features", "manus_ergonomic_features",
    )]
    for fraction, (_, action_slice, tip_slice, ergonomic_slice) in zip(
        fractions, mapper["_ALLEGRO_V5_FINGER_INTERPOLATION_LAYOUT"],
    ):
        for values, key, selection in zip(query, (
            "raw_features", "manus_tip_features", "manus_ergonomic_features",
        ), (action_slice, tip_slice, ergonomic_slice)):
            values[selection] = (1 - fraction) * data[key][0, selection] + fraction * data[key][1, selection]
    return query


def test_lagging_index_does_not_block_fist_completion():
    mapper, _ = load_historical_mapper()
    data = mapper["_load_allegro_v5_direct_anchor_data"]()
    align = mapper["_align_allegro_v5_action"]
    query = fist_query(mapper, data, (0.70, 0.95, 0.85, 0.95))
    previous = align.__wrapped__(*query)
    result = align(*query)
    target = data["targets"][1]
    assert np.linalg.norm(result[:4] - target[:4]) < 0.25 * np.linalg.norm(previous[:4] - target[:4])
    np.testing.assert_allclose(result[4:12], target[4:12], atol=1e-12)
    np.testing.assert_array_equal(result[12:], previous[12:])


def test_squeezing_beyond_recorded_fist_does_not_weaken_closure():
    mapper, _ = load_historical_mapper()
    data = mapper["_load_allegro_v5_direct_anchor_data"]()
    align = mapper["_align_allegro_v5_action"]
    for fraction in (1.1, 1.3, 1.5):
        query = fist_query(mapper, data, (fraction, fraction, fraction, 0.95))
        np.testing.assert_allclose(align(*query)[:12], data["targets"][1, :12], atol=1e-12)


def test_fist_boost_does_not_force_an_extended_finger_closed():
    mapper, _ = load_historical_mapper()
    data = mapper["_load_allegro_v5_direct_anchor_data"]()
    align = mapper["_align_allegro_v5_action"]
    query = fist_query(mapper, data, (0.0, 0.95, 0.95, 0.95))
    previous = align.__wrapped__(*query)
    result = align(*query)
    np.testing.assert_array_equal(result[:4], previous[:4])
    np.testing.assert_allclose(result[4:12], data["targets"][1, 4:12], atol=1e-12)


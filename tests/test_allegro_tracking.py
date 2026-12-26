import numpy as np

from paradex.dataset_acqusition.allegro_tracking import AllegroTrackingCorrection


def feedback(target, *, qpos=0.87, published=None, tactile=None, now=1.3):
    measured = target.copy()
    measured[1] = qpos
    return {
        "qpos": measured,
        "published_action": target.copy() if published is None else published,
        "tactile": np.zeros(4) if tactile is None else tactile,
        "state_monotonic_time": now - 0.01,
        "tactile_time": now - 0.01,
    }


def test_stable_uncontacted_index_shortfall_gets_bounded_closing_bias():
    correction = AllegroTrackingCorrection()
    target = np.zeros(16)
    target[1] = 1.11
    np.testing.assert_array_equal(correction.correct(target, feedback(target, now=1.0), now=1.0), target)
    result = correction.correct(target, feedback(target), now=1.3)
    assert result[1] > target[1]
    assert result[1] <= target[1] + correction.MAX_BIAS_RATE_RAD_S * 0.1
    assert result[1] <= target[1] + correction.MAX_BIAS_RAD
    np.testing.assert_array_equal(result[2:], target[2:])


def test_contact_stale_feedback_and_unpublished_goal_do_not_raise_target():
    target = np.zeros(16)
    target[1] = 1.11
    variants = (
        {"tactile": np.array([100.0, 0, 0, 0])},
        {"state_monotonic_time": 0.0},
        {"tactile_time": 0.0},
        {"published_action": np.zeros(16)},
    )
    for changes in variants:
        correction = AllegroTrackingCorrection()
        correction.correct(target, feedback(target, now=1.0), now=1.0)
        sample = feedback(target)
        sample.update(changes)
        np.testing.assert_array_equal(correction.correct(target, sample, now=1.3), target)


def test_new_manus_pose_resets_tracking_bias():
    correction = AllegroTrackingCorrection()
    target = np.zeros(16)
    target[1] = 1.11
    correction.correct(target, feedback(target, now=1.0), now=1.0)
    assert correction.correct(target, feedback(target), now=1.3)[1] > target[1]
    opened = target.copy()
    opened[1] = 0.2
    np.testing.assert_array_equal(correction.correct(opened, feedback(opened, now=1.4), now=1.4), opened)


def test_other_finger_motion_does_not_reset_index_correction():
    correction = AllegroTrackingCorrection()
    target = np.zeros(16)
    target[1] = 1.11
    correction.correct(target, feedback(target, now=1.0), now=1.0)
    assert correction.correct(target, feedback(target, now=1.3), now=1.3)[1] > target[1]
    moved_middle = target.copy()
    moved_middle[5] = 0.5
    assert correction.correct(moved_middle, feedback(moved_middle, now=1.4), now=1.4)[1] > target[1]


def test_persistent_tracking_error_accumulates_bias_to_cap():
    correction = AllegroTrackingCorrection()
    target = np.zeros(16)
    target[1] = 1.11
    correction.correct(target, feedback(target, qpos=1.01, now=1.0), now=1.0)
    for tick in range(1, 90):
        now = 1.0 + tick * 0.1
        result = correction.correct(target, feedback(target, qpos=1.01, now=now), now=now)
    assert np.isclose(result[1] - target[1], correction.MAX_BIAS_RAD)
    # Once feedback reaches the original target, hold the learned offset.
    held = correction.correct(target, feedback(target, qpos=1.11, now=10.0), now=10.0)
    assert np.isclose(held[1] - target[1], correction.MAX_BIAS_RAD)

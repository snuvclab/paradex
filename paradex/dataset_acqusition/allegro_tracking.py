"""Bounded, contact-aware correction for Allegro position tracking in capture."""

import time

import numpy as np

from paradex.retargetor.hand_regargetor import _ALLEGRO_V5_PHYSICAL_UPPER


class AllegroTrackingCorrection:
    """Integrate a bounded closing bias after a stable target is published.

    The BHand JOINT_PD controller can settle short of a commanded bend.  This
    outer correction raises the position request without changing the MANUS
    mapping.  A fresh tactile contact, a moving target, or stale feedback
    suspends the correction.
    """

    FINGERS = ((1, 2, 3), (5, 6, 7), (9, 10, 11))
    MAX_BIAS_RAD = 0.25
    MAX_BIAS_RATE_RAD_S = 0.12
    MAX_CONTACT = 20.0

    def __init__(self):
        self.stable_base_target = None
        self.stable_since = np.full(16, np.nan, dtype=float)
        self.last_update = None
        self.bias = np.zeros(16, dtype=float)

    def correct(self, target, feedback, now=None):
        target = np.asarray(target, dtype=float)
        if target.shape != (16,) or not np.isfinite(target).all():
            return target
        now = time.monotonic() if now is None else float(now)
        if self.stable_base_target is None:
            self.stable_base_target = target.copy()
            self.stable_since[:] = now
        else:
            changed = np.abs(target - self.stable_base_target) > 0.05
            self.stable_base_target[changed] = target[changed]
            self.stable_since[changed] = now
            self.bias[changed] = 0.0
        dt = 0.0 if self.last_update is None else max(0.0, min(now - self.last_update, 0.1))
        self.last_update = now
        try:
            qpos = np.asarray(feedback["qpos"], dtype=float)
            published = np.asarray(feedback["published_action"], dtype=float)
            tactile = np.asarray(feedback["tactile"], dtype=float)
            state_age = now - float(feedback["state_monotonic_time"])
            tactile_age = now - float(feedback["tactile_time"])
        except (KeyError, TypeError, ValueError):
            return target
        if (qpos.shape != (16,) or published.shape != (16,)
                or tactile.ndim != 1 or tactile.size < 3 or not np.isfinite(qpos).all()
                or not np.isfinite(published).all() or not np.isfinite(tactile[:3]).all()
                or not 0 <= state_age <= 0.2 or not 0 <= tactile_age <= 0.5):
            return target
        desired_bias = np.zeros(16, dtype=float)
        for finger, joints in enumerate(self.FINGERS):
            if tactile[finger] > self.MAX_CONTACT:
                continue
            for joint in joints:
                if now - self.stable_since[joint] < 0.25:
                    continue
                # Wait for the driver publisher to reach the previous target.
                # During a new bend, position lag is expected and needs no bias.
                if published[joint] < target[joint] - 0.05:
                    continue
                shortfall = target[joint] - qpos[joint]
                if shortfall > 0.05:
                    # A proportional bias equal to the current shortfall
                    # settles with residual error: as the hand closes, that
                    # bias shrinks. Keep increasing it until the measured
                    # joint reaches the original MANUS target or the bounded
                    # correction is exhausted.
                    desired_bias[joint] = self.MAX_BIAS_RAD
                elif shortfall >= -0.03:
                    desired_bias[joint] = self.bias[joint]
        max_step = self.MAX_BIAS_RATE_RAD_S * dt
        self.bias += np.clip(desired_bias - self.bias, -max_step, max_step)
        return np.minimum(target + self.bias, _ALLEGRO_V5_PHYSICAL_UPPER)

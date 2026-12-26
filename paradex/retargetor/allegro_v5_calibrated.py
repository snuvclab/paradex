"""Saved Allegro anchor mapping, isolated from the original direct mode."""

import json
from pathlib import Path
import subprocess
from functools import wraps

import numpy as np


REPO = Path(__file__).resolve().parents[2]
REVISION = "21fe2f9a98b9335202d24ee96d12f260615527b4"
DEFAULT_CALIBRATION_PATH = (
    Path.home() / "shared_data/retargeter_alignment/allegro/pinch_recalibration/anchors.json"
)


def _favor_closed_pose(data, action, tip, ergonomic, calibrated):
    """Complete each bent finger once at least two fingers indicate a fist."""
    if ergonomic is None:
        return calibrated
    ergonomic = np.asarray(ergonomic, dtype=float)
    if ergonomic.shape != (6,) or not np.isfinite(ergonomic).all():
        return calibrated
    # Keep the historical exact-capture contract even if two nearby captures
    # intentionally have different manually edited targets.
    if tip is not None and np.shape(tip) == (15,) and np.isfinite(tip).all():
        exact = np.all(np.isclose(data["raw_features"], action, atol=1e-12, rtol=0), axis=1)
        exact &= np.all(np.isclose(data["manus_tip_features"][:, :12], tip[:12], atol=1e-12, rtol=0), axis=1)
        exact &= np.all(np.isclose(data["manus_ergonomic_features"][:, :5], ergonomic[:5], atol=1e-12, rtol=0), axis=1)
        if exact.any():
            return calibrated
    bends = data["targets"].reshape(-1, 4, 4)[:, :3, 1:].sum(axis=2)
    span = np.ptp(bends, axis=0)
    if np.any(span < 0.1):
        return calibrated
    closure = (bends - bends.min(axis=0)) / span
    closed = np.flatnonzero(closure.min(axis=1) >= 0.9)
    if not closed.size:
        return calibrated
    flexion = data["manus_ergonomic_features"][:, 2:5]
    flexion_span = np.maximum(np.ptp(flexion, axis=0), 60.0)
    deltas = (flexion[closed] - ergonomic[None, 2:5]) / flexion_span
    open_flexion = flexion.min(axis=0)
    recorded_bend = flexion[closed] - open_flexion
    # Reject a candidate whose MANUS input does not actually encode bending
    # all three fingers, even if its manually edited target happens to do so.
    valid = np.all(recorded_bend >= 30.0, axis=1)
    if not valid.any():
        return calibrated
    closed, deltas, recorded_bend = closed[valid], deltas[valid], recorded_bend[valid]
    progress = np.clip((ergonomic[None, 2:5] - open_flexion) / recorded_bend, 0, 1)
    # Two bent fingers establish fist intent; a lagging third finger must
    # not suppress closure of its neighbors. One-finger pinches stay outside.
    intent = np.clip((np.sort(progress, axis=1)[:, 1] - 0.55) / 0.25, 0, 1)
    intent = intent ** 2 * (3 - 2 * intent)
    # Reach the index target earlier to accommodate its lower glove reading.
    # Saturation is one-sided: squeezing past the saved input stays closed.
    completion = np.array([0.75, 0.85, 0.80])
    influence = np.clip((progress - 0.5) / (completion - 0.5), 0, 1)
    influence = intent[:, None] * influence ** 2 * (3 - 2 * influence)
    if not influence.any():
        return calibrated
    weights = 1.0 / (np.sum(deltas ** 2, axis=1) + 1e-10) ** 1.5
    weights /= weights.sum()
    result = np.asarray(calibrated).copy()
    for finger in range(3):
        selection = slice(4 * finger, 4 * finger + 4)
        correction = data["targets"][closed, selection] - result[selection]
        result[selection] += (weights * influence[:, finger]) @ correction
    return np.clip(result, data["safe_lower"], data["safe_upper"])


def load_historical_mapper():
    relative = "paradex/retargetor/hand_regargetor.py"
    source = subprocess.check_output(
        ["git", "-C", str(REPO), "show", f"{REVISION}:{relative}"], text=True
    )
    # The frozen interpolation already handles any row count. Relax only its
    # seven-row loader contract so additional captured poses can be included.
    marker = '    interpolation = raw.get("interpolation", {})'
    source = source.replace(marker, '''    anchor_ids = raw["anchor_sample_ids"]
    anchor_count = len(anchor_ids)
    if anchor_count < 7 or len(set(anchor_ids)) != anchor_count:
        raise RuntimeError("Allegro anchor sample IDs are invalid")
''' + marker, 1)
    for width in (16, 15, 6):
        source = source.replace(f".shape != (7, {width})", f".shape != (anchor_count, {width})")
    # Keep the saved 15/6-column schema, but exclude pinky from extraction,
    # required fields, and exact-pose matching. New captures pad its slots.
    source = source.replace('                    "pinky_tip",\n', '')
    source = source.replace(
        'return feature if feature.shape == (15,) and np.all(np.isfinite(feature)) else None',
        'return np.pad(feature, (0, 3)) if feature.shape == (12,) and np.all(np.isfinite(feature)) else None',
    )
    for joint in ("MCP", "PIP", "DIP"):
        source = source.replace(f'    "Pinky{joint}Stretch",\n', '')
    source = source.replace(
        'sum(values[f"Pinky{joint}Stretch"] for joint in ("MCP", "PIP", "DIP")),',
        '0.0,',
    )
    source = source.replace(
        'np.isclose(data["manus_tip_features"], tip_feature,',
        'np.isclose(data["manus_tip_features"][:, :12], tip_feature[:12],',
    )
    source = source.replace(
        'data["manus_ergonomic_features"], ergonomic_feature,',
        'data["manus_ergonomic_features"][:, :5], ergonomic_feature[:5],',
    )
    namespace = {"__file__": str(REPO / relative), "__name__": "saved_anchor_mapper"}
    exec(compile(source, str(REPO / relative), "exec"), namespace)
    original_align = namespace["_align_allegro_v5_action"]

    @wraps(original_align)
    def align(action, manus_tip_feature=None, manus_ergonomic_feature=None):
        # Also ignore unused slots when callers supply precomputed features.
        if manus_tip_feature is not None and np.shape(manus_tip_feature) == (15,):
            manus_tip_feature = np.concatenate((np.asarray(manus_tip_feature)[:12], np.zeros(3)))
        if manus_ergonomic_feature is not None and np.shape(manus_ergonomic_feature) == (6,):
            manus_ergonomic_feature = np.concatenate((np.asarray(manus_ergonomic_feature)[:5], np.zeros(1)))
        calibrated = original_align(action, manus_tip_feature, manus_ergonomic_feature)
        return _favor_closed_pose(
            namespace["_load_allegro_v5_direct_anchor_data"](),
            action, manus_tip_feature, manus_ergonomic_feature, calibrated,
        )

    namespace["_align_allegro_v5_action"] = align
    base = json.loads(subprocess.check_output(
        ["git", "-C", str(REPO), "show", f"{REVISION}:rsc/robot/allegro_v5/allegro_v5_direct_retargeter_anchors.json"],
        text=True,
    ))
    return namespace, base


class AllegroV5CalibratedRetargeter:
    """Validate and snapshot a saved calibration once at capture startup."""

    def __init__(self, calibration_path=None):
        self.calibration_path = Path(
            calibration_path if calibration_path is not None else DEFAULT_CALIBRATION_PATH
        ).expanduser().resolve()
        if not self.calibration_path.is_file():
            raise FileNotFoundError(
                f"Saved Allegro calibration not found: {self.calibration_path}. "
                "Save poses in the calibration UI or select --allegro-retarget direct."
            )
        self.mapper, _ = load_historical_mapper()
        self.mapper["_ALLEGRO_V5_DIRECT_ANCHOR_CONFIG"] = self.calibration_path
        self.mapper["_ALLEGRO_V5_DIRECT_ANCHOR_DATA"] = None
        self.mapper["_load_allegro_v5_direct_anchor_data"]()

    def __call__(self, hand_pose_frame, ergonomics=None):
        return self.mapper["allegro_v5"](hand_pose_frame, ergonomics=ergonomics)

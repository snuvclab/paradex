"""Local pose corrections layered over the unchanged Inspire mapping."""

import json
from pathlib import Path

import numpy as np


DEFAULT_CALIBRATION_ROOT = Path.home() / "shared_data/retargeter_alignment/inspire_dftp"
POSE_GLOB = "[0-9][0-9][0-9][0-9][0-9][0-9].json"


def ergonomic_features(ergonomics):
    names = [
        f"{finger}{joint}Stretch"
        for finger in ("Pinky", "Ring", "Middle", "Index")
        for joint in ("MCP", "PIP", "DIP")
    ] + ["ThumbMCPStretch", "ThumbMCPSpread"]
    values = [float(ergonomics[name]) for name in names]
    # Match Inspire's legacy fallback: old MANUS payloads can omit both curl
    # fields and still produce a valid source action from MCP stretch/spread.
    curl = ergonomics.get("ThumbDIPStretch", ergonomics.get("ThumbPIPStretch", ergonomics["ThumbMCPStretch"]))
    values.append(float(curl))
    result = np.asarray(values)
    if not np.isfinite(result).all():
        raise ValueError("Calibration ergonomics must be finite.")
    return result


class InspireDFTPCalibration:
    """Interpolate target-minus-source corrections near captured ergonomic poses.

    Distances are RMS degrees over the 15 MANUS inputs. Corrections fade to
    zero at radius_deg; exact captures reproduce the saved target. The caller
    owns any runtime residual, which is never fed back into this mapping.
    """

    def __init__(self, records, side="left", radius_deg=30.0):
        if not np.isfinite(radius_deg) or radius_deg <= 0:
            raise ValueError("Calibration radius must be positive and finite.")
        self.radius_deg = float(radius_deg)
        self.features, self.sources, self.targets = [], [], []
        for record in records:
            if record["hand_side"] != side:
                raise ValueError("Calibration contains a pose for the other hand.")
            feature = ergonomic_features(record["capture"]["manus_ergonomics"])
            source = np.asarray(record["capture"]["source_action_raw"], dtype=float)
            target = np.asarray(record["target_action_raw"], dtype=float)
            for action in (source, target):
                if action.shape != (6,) or not np.isfinite(action).all() or np.any((action < 0) | (action > 1000)):
                    raise ValueError("Calibration actions must contain six values within 0..1000.")
            for previous, previous_target in zip(self.features, self.targets):
                if np.max(np.abs(feature - previous)) < 1e-6 and not np.allclose(target, previous_target, atol=1e-6, rtol=0):
                    raise ValueError("Identical MANUS poses have different targets. Edit the existing pose or recapture a distinct pose.")
            self.features.append(feature)
            self.sources.append(source)
            self.targets.append(target)
        self.features = np.asarray(self.features)
        self.sources = np.asarray(self.sources)
        self.targets = np.asarray(self.targets)

    def apply(self, source, ergonomics):
        source = np.asarray(source, dtype=float)
        if not len(self.features):
            return source.copy()
        distances = np.sqrt(np.mean((self.features - ergonomic_features(ergonomics)) ** 2, axis=1))
        closest = int(np.argmin(distances))
        if distances[closest] < 1e-6:
            return self.targets[closest].copy()
        nearby = distances < self.radius_deg
        if not np.any(nearby):
            return source.copy()
        weights = (1 - (distances[nearby] / self.radius_deg) ** 2) ** 2 / distances[nearby] ** 4
        correction = np.average((self.targets - self.sources)[nearby], axis=0, weights=weights)
        strength = (1 - (distances[closest] / self.radius_deg) ** 2) ** 2
        return np.clip(source + strength * correction, 0, 1000)


class InspireDFTPCalibratedRetargeter:
    """Snapshot the UI's saved per-side poses at capture startup."""

    def __init__(self, calibration_dir, side="left"):
        from paradex.retargetor.hand_alignment_common import sha256_file

        if side not in ("left", "right"):
            raise ValueError("Inspire calibration side must be left or right.")
        self.side = side
        self.calibration_path = Path(calibration_dir).expanduser().resolve()
        paths = sorted(self.calibration_path.glob(POSE_GLOB))
        if not paths:
            raise FileNotFoundError(f"No saved Inspire {side} poses in {self.calibration_path}. Save poses in the UI or use --inspire-retarget manus.")
        urdf = Path(__file__).resolve().parents[2] / "rsc/robot" / (
            "inspire_left.urdf" if side == "left" else "inspire_float.urdf"
        )
        urdf_hash = sha256_file(urdf)
        self.records = [json.loads(path.read_text()) for path in paths]
        for path, record in zip(paths, self.records):
            if record.get("schema_version") != 1 or record.get("hand") != "inspire_dftp":
                raise ValueError(f"Unsupported Inspire pose record: {path}")
            if record.get("hand_side") != side:
                raise ValueError(f"Saved Inspire pose belongs to the other hand: {path}")
            if record.get("robot", {}).get("urdf_sha256") != urdf_hash:
                raise ValueError(f"Saved Inspire pose URDF differs from the current model: {path}")
            if record.get("action_order") != ["little", "ring", "middle", "index", "thumb_pitch", "thumb_yaw"]:
                raise ValueError(f"Saved Inspire pose command order is invalid: {path}")
        self.calibration = InspireDFTPCalibration(self.records, side)

    def __call__(self, hand_pose_frame, ergonomics=None):
        from paradex.retargetor.hand_regargetor import inspire

        if ergonomics is None:
            raise ValueError("Saved Inspire calibration requires MANUS ergonomics.")
        source = inspire(hand_pose_frame, is_right=self.side == "right", ergonomics=ergonomics)
        return self.calibration.apply(source, ergonomics)

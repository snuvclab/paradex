"""Shared episode loop. No robot-specific driver or retargeter selection."""

import os
import sys
from functools import partial

from .input_control import request_capture_name


def check_episode(episode_abs_path, args, active_hands):
    try:
        from paradex.dataset_acqusition.capture_integrity import (
            format_integrity_report,
            validate_immediate_capture,
        )

        integrity_report = validate_immediate_capture(
            episode_abs_path,
            arm_enabled=args.arm is not None,
            hand_enabled=any(hand is not None for hand in active_hands.values()),
            hand_sides=[side for side, hand in active_hands.items() if hand is not None],
            bimanual=args.hand_side == "bimanual",
            teleop_enabled=args.device is not None,
            camera_enabled=args.camera_mode != "off",
            timestamp_expected=(args.camera_mode != "off" and args.timestamp),
        )
        print(format_integrity_report(integrity_report))
    except Exception as exc:
        print(
            f"Immediate integrity check could not run: {exc}",
            file=sys.stderr,
        )


def run(cs, args, hands, reader, events, providers, refresh, shared_dir, record):
    from paradex.utils.file_io import find_latest_index

    def latest(group):
        return int(find_latest_index(os.path.join(shared_dir, "capture", args.capture_root, group)))

    teleop = partial(
        cs.teleop,
        session_events=events,
        state_policy="keyboard_control",
        loop_callback=refresh,
        **providers,
    )
    name = args.name
    index = latest(name)
    while not events["exit"].is_set():
        state = teleop()
        if state == "exit":
            break
        if state != "start":
            continue

        index += 1
        relative = os.path.join("capture", args.capture_root, name, str(index))
        absolute = os.path.join(shared_dir, relative)
        print("Prepare to record new session:", name, "episode:", index)
        events["stop"].clear()  # Ignore a stop pressed before recording.
        record.save(absolute, name, index)
        cs.start(relative)
        print("Starting new recording session:", name)
        print("Capturing index:", index)
        state = teleop()
        print("Stopping recording session:", name)
        cs.stop()
        print("Stopped recording session:", name)
        check_episode(absolute, args, hands)
        reader.annotate(absolute, index, loop_callback=refresh)
        events["save"].clear()
        events["stop"].clear()
        print(f"============== episode {index} done =========================")

        if state == "exit":
            break
        if args.dynamic_name:
            next_name = request_capture_name(reader, name, loop_callback=refresh)
            if next_name is None:
                events["exit"].set()
                break
            if next_name != name:
                name = next_name
                index = latest(name)
            print(f"Next capture: {name}, episode {index + 1}")

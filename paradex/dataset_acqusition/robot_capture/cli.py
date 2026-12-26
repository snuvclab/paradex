"""Validate and describe the same settings used by the live session."""

from contextlib import ExitStack
import json
import sys

from . import input_control, preview, recorder
from .config import parse
from .robots import allegro, inspire, xarm


def session_options(args, hands):
    from paradex.utils.path import shared_dir
    from paradex.utils.system import get_pc_list

    if args.hand_side == "bimanual":
        selection = dict(hand=None, hand_left=hands["left"], hand_right=hands["right"])
    else:
        selection = dict(hand=args.hand)
    return dict(
        camera=args.camera_mode != "off",
        realsense=False,
        camera_pc_list=get_pc_list(),
        timestamp=args.timestamp,
        profile_startup=args.profile_startup,
        teleop=args.device,
        hand_side=args.hand_side,
        hand_scale=args.hand_scale,
        use_vive=args.use_vive,
        teleop_receiver_mode=args.teleop_receiver_mode,
        teleop_control_mode=args.teleop_control_mode,
        require_left_control=(
            args.use_vive
            and not (args.pedal and args.hand_side != "bimanual")
            and args.hand_side != "left"
            and any(hands.values())
        ),
        **selection,
        **xarm.options(args),
        **allegro.options(args, hands, shared_dir),
        **inspire.options(args, hands),
    )


def finish(session):
    try:
        if getattr(session, "save_path", None) is not None:
            session.stop()
    finally:
        session.end()


def main(argv=None):
    args, hands = parse(argv)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "hands": hands,
                    "middle_pedal": input_control.uses_middle_pedal(args),
                    "solo": args.solo,
                    "camera_mode": args.camera_mode,
                    "capture_root": args.capture_root,
                    "name": args.name,
                    "dynamic_name": args.dynamic_name,
                    "session": session_options(args, hands),
                },
                indent=2,
                default=str,
            )
        )
        return

    from .metadata import CaptureRecord
    from ..capture import CaptureSession
    from paradex.utils.path import shared_dir

    with ExitStack() as stack:
        inputs = stack.enter_context(ExitStack())
        reader, events = input_control.keyboard(inputs)
        if args.dynamic_name:
            args.name = input_control.request_capture_name(reader, args.name)
            if args.name is None:
                raise SystemExit(
                    "Terminal input closed before the initial capture name was entered."
                )
        options = session_options(args, hands)
        record = CaptureRecord(args, hands, options, sys.argv[1:] if argv is None else argv)
        providers = input_control.pedal_providers(stack, args, reader)
        if options["hand_kwargs"]:
            print("Inspire Modbus TCP:", options["hand_kwargs"])
        session = CaptureSession(events=events, **options)
        stack.callback(finish, session)
        # Stop UTG from the keyboard/pedal thread before worker teardown.
        reader.on_stop = session.freeze_recording_boundary
        if options["allegro_teleop_diagnostic_path"]:
            print(
                "Allegro teleop diagnostic will be saved to:",
                options["allegro_teleop_diagnostic_path"],
            )
        refresh = preview.start(stack, args, session, options["camera_pc_list"])
        try:
            recorder.run(
                session, args, hands, reader, events, providers, refresh, shared_dir, record
            )
        except KeyboardInterrupt:
            events["exit"].set()
        finally:
            inputs.close()  # stop keyboard callbacks before closing devices
            print("Exiting teleoperation recording.")

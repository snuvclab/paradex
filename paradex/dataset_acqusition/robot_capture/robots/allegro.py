from datetime import datetime
from pathlib import Path


def add_options(parser):
    parser.add_argument(
        "--allegro-retarget",
        choices=["calibrated", "direct", "dexpilot", "legacy-0818"],
        default="calibrated",
        help="Allegro V5 only: saved seven-anchor calibration (default, right hand), original direct MANUS angles, dexpilot optimization, or legacy-0818 mapping.",
    )
    parser.add_argument(
        "--allegro-calibration",
        default=None,
        help="Anchor JSON for calibrated mode; defaults to ~/shared_data/retargeter_alignment/allegro/pinch_recalibration/anchors.json. Loaded once at startup.",
    )
    parser.add_argument(
        "--allegro-thumb-distal-mapping",
        choices=["sine", "linear"],
        default="linear",
        help="Allegro V5 direct only: linear maps MANUS DIP degrees 1:1 with joint limits (default); sine restores the previous thumb-tip curve.",
    )
    parser.add_argument(
        "--allegro-command-rate-hz",
        type=float,
        default=30.0,
        help=(
            "Maximum live target-update rate for Allegro V5 hands. Defaults to "
            "30 Hz, matching the Allegro alignment experiment; the driver holds "
            "the latest target between updates. Use 0 to disable this capture "
            "target-update limit; the driver publishing rate is unchanged."
        ),
    )
    parser.add_argument(
        "--allegro-teleop-log",
        nargs="?",
        const="auto",
        default=None,
        metavar="PATH",
        help=(
            "Record every commanded Allegro V5 tick with the MANUS frame/ergonomics, "
            "retargeter target, controller target, and measured ROS feedback. "
            "Without PATH, save a timestamped .npz below this capture name."
        ),
    )
    parser.add_argument(
        "--allegro-visualization-rate-hz",
        type=float,
        default=100.0,
        help="Viser refresh rate for lightweight Allegro tactile arrows.",
    )
    parser.add_argument(
        "--allegro-tactile-display-max",
        type=float,
        default=1000.0,
        help="Raw tactile magnitude represented by the maximum arrow length.",
    )


def diagnostic_path(args, shared_dir):
    if args.allegro_teleop_log == "auto":
        name = datetime.now().strftime("allegro_teleop_%Y%m%d_%H%M%S.npz")
        return Path(shared_dir) / "capture" / args.capture_root / (args.name or "<name>") / name
    if args.allegro_teleop_log:
        return Path(args.allegro_teleop_log).expanduser()


def options(args, hands, shared_dir):
    enabled = "allegro_v5" in hands.values()
    show = (
        args.visualize_tactile_realtime
        and hands.get("right") == "allegro_v5"
        and args.hand_side == "right"
    )
    return dict(
        tactile=args.tactile or show,
        allegro_retarget=args.allegro_retarget,
        allegro_thumb_distal_mapping=args.allegro_thumb_distal_mapping,
        allegro_calibration=args.allegro_calibration,
        hand_command_rate_hz=(
            args.allegro_command_rate_hz if enabled and args.allegro_command_rate_hz else None
        ),
        allegro_teleop_diagnostic_path=diagnostic_path(args, shared_dir),
    )

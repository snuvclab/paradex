import argparse

from .robots import allegro, inspire, xarm

PRESETS = ("allegro", "wuji", "inspire", "inspire_f1", "inspire_bimanual")
COMMON = {
    "--help",
    "--help-all",
    "--robot",
    "--config",
    "--set",
    "--dry-run",
    "--retarget",
    "--name",
    "--capture_root",
    "--dynamic-name",
    "--pedal",
    "--solo",
    "--no-camera",
    "--preview",
    "--no-vive",
    "--no-arm",
}


def build_parser(network, full=False):
    parser = argparse.ArgumentParser(
        description="Paradex robot capture. Use --help-all for advanced options."
    )
    parser.add_argument(
        "--help-all", action="help", help="Show legacy and hardware-specific flags."
    )
    parser.add_argument("--robot", choices=PRESETS, help="Load a capture preset.")
    parser.add_argument("--config", help="Additional YAML settings.")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        metavar="KEY=VALUE",
        help="Override a setting, e.g. retargeting.command_rate_hz=60.",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Resolve settings without opening hardware."
    )
    parser.add_argument("--retarget", help="Retargeting method for the selected hand.")
    parser.add_argument("--device", choices=["vive"], default="vive")
    parser.add_argument("--hand-side", choices=["right", "left", "bimanual"], default="right")
    parser.add_argument(
        "--pedal",
        action="store_true",
        help="Use the middle Stream Deck pedal for unimanual arm/hand teleop: hold=enable, release=pause. Bimanual always uses the pedal.",
    )
    parser.add_argument(
        "--solo",
        action="store_true",
        help="Outer pedal presses: left=capture, right=save; during text annotation left=y, right=invalid. Middle pedal keeps its existing teleop behavior.",
    )
    vive_group = parser.add_mutually_exclusive_group()
    vive_group.add_argument(
        "--use-vive",
        dest="use_vive",
        action="store_true",
        help="Use the VIVE wrist tracker for arm/wrist pose fusion (default).",
    )
    vive_group.add_argument(
        "--no-vive",
        dest="use_vive",
        action="store_false",
        help="Use Manus glove data only; suitable for hand-only teleoperation.",
    )
    parser.set_defaults(use_vive=True)
    camera_group = parser.add_mutually_exclusive_group()
    camera_group.add_argument(
        "--camera",
        dest="camera_mode",
        nargs="?",
        const="capture",
        choices=["capture", "preview"],
        default="capture",
        help=(
            "Enable remote camera recording. Use '--camera=preview' to also show "
            "the independent live capture-PC preview window."
        ),
    )
    camera_group.add_argument(
        "--no-camera",
        dest="camera_mode",
        action="store_const",
        const="off",
        help="Disable remote cameras, sync generator, and timestamp monitor.",
    )
    camera_group.add_argument(
        "--preview",
        "--camera-preview",
        dest="camera_mode",
        action="store_const",
        const="preview",
        help="Alias for '--camera=preview'.",
    )
    parser.add_argument("--camera-preview-port", type=int, default=5484)
    parser.add_argument("--camera-preview-refresh-interval", type=float, default=0.2)
    parser.add_argument("--camera-preview-request-timeout", type=float, default=1.5)
    parser.add_argument(
        "--no-timestamp",
        dest="timestamp",
        action="store_false",
        help="Disable the timestamp monitor connection.",
    )
    parser.set_defaults(timestamp=True)
    parser.add_argument(
        "--profile-startup",
        action="store_true",
        help="Print initialization stage names and elapsed seconds for cameras, arms, hands, and teleop.",
    )
    parser.add_argument(
        "--hand",
        type=str,
        default="allegro_v5",
        help="Hand controller/retargetor name. Use 'none' for arm-only teleop; 'allegro_v5' with --allegro-retarget calibrated|direct|dexpilot|legacy-0818; 'wuji' for optimization, 'wuji_direct' for direct mapping, or 'wuji_hybrid' for opt thumb + direct fingers.",
    )
    parser.add_argument(
        "--hand-left",
        "--hand_left",
        default=None,
        help="Left hand controller/retargetor (bimanual only). Defaults to --hand; use 'none' to disable.",
    )
    parser.add_argument(
        "--hand-right",
        "--hand_right",
        default=None,
        help="Right hand controller/retargetor (bimanual only). Defaults to --hand; use 'none' to disable.",
    )
    parser.add_argument("--capture_root", "--capture-root", type=str, default="snapgrasp")
    parser.add_argument(
        "--name", type=str, help="Initial capture name; optional with --dynamic-name."
    )
    parser.add_argument(
        "--dynamic-name",
        action="store_true",
        help="After each completed capture, ask for the name of the next capture (Enter keeps the current name).",
    )
    tactile_group = parser.add_mutually_exclusive_group()
    tactile_group.add_argument(
        "--tactile",
        dest="tactile",
        action="store_true",
        default=None,
        help="Record hand tactile data (default: enabled for Allegro V5).",
    )
    tactile_group.add_argument(
        "--no-tactile", dest="tactile", action="store_false", help="Disable tactile recording."
    )
    parser.add_argument("--ip", action="store_true")
    parser.add_argument(
        "--visualize-tactile-realtime",
        action="store_true",
        help=(
            "Show live tactile feedback. Inspire F1 uses matplotlib; Allegro V5 "
            "uses a Viser feedback mesh with fingertip arrows."
        ),
    )
    parser.add_argument(
        "--teleop-control-mode",
        choices=["split", "shared"],
        default="split",
        help="Arm/hand target loops: independent threads and input freshness (default); shared keeps the previous loop.",
    )
    parser.add_argument(
        "--teleop-receiver-mode",
        choices=["split", "shared"],
        default="split",
        help="VIVE/MANUS callbacks: split uses separate nodes/executor threads (default); shared uses one thread for comparison.",
    )
    parser.add_argument(
        "--scale",
        "--hand-scale",
        dest="hand_scale",
        type=float,
        default=1.15,
        help="Keypoint scale for Allegro/Inspire DexPilot and Wuji. Default: 1.15.",
    )
    xarm.add_options(parser.add_argument_group("xArm"))
    allegro.add_options(parser.add_argument_group("Allegro V5"))
    inspire.add_options(parser.add_argument_group("Inspire"), network)
    if not full:
        parser.usage = (
            "%(prog)s [--robot PRESET] (--name NAME | --dynamic-name | --dry-run) [options]"
        )
        for action in parser._actions:
            if COMMON.isdisjoint(action.option_strings):
                action.help = argparse.SUPPRESS
    return parser

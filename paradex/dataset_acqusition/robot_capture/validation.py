import math


def _normalize_optional_name(name):
    if name is not None and name.strip().lower() in ("", "none", "null"):
        return None
    return name


SUPPORTED_HANDS = {
    "allegro_v5",
    "inspire",
    "inspire_dftp",
    "inspire_f1",
    "wuji",
    "wuji_direct",
    "wuji_hybrid",
    None,
}


def resolve_hands(args, parser):
    if _normalize_optional_name(args.arm) not in ("xarm", "xarm_ik", None):
        parser.error("--arm must be xarm, xarm_ik or none")
    for selected in (args.hand, args.hand_left, args.hand_right):
        if selected is not None and _normalize_optional_name(selected) not in SUPPORTED_HANDS:
            parser.error(f"Unsupported hand on this rig: {selected}")

    args.arm = _normalize_optional_name(args.arm)
    args.hand = _normalize_optional_name(args.hand)
    if args.hand_side != "bimanual" and (args.hand_left is not None or args.hand_right is not None):
        parser.error("--hand-left and --hand-right require --hand-side bimanual.")
    if args.hand_side == "bimanual":
        args.hand_left = _normalize_optional_name(
            args.hand if args.hand_left is None else args.hand_left
        )
        args.hand_right = _normalize_optional_name(
            args.hand if args.hand_right is None else args.hand_right
        )
        # Resolve defaults here so an explicit 'none' cannot fall back to --hand.
        active_hands = {"left": args.hand_left, "right": args.hand_right}
    else:
        active_hands = {args.hand_side: args.hand}
    return active_hands


def validate(args, active_hands, parser):
    if not args.dynamic_name and not args.name and not args.dry_run:
        parser.error("--name is required unless --dynamic-name is set.")
    if args.allegro_teleop_log is not None and active_hands.get("right") != "allegro_v5":
        parser.error("--allegro-teleop-log requires an Allegro V5 right hand.")
    for key, value in vars(args).items():
        if isinstance(value, float) and not math.isfinite(value):
            parser.error(f"{key} must be finite")
    if args.inspire_retarget == "dexpilot":
        if (
            not math.isfinite(args.inspire_thumb_bend_weight)
            or not 0 <= args.inspire_thumb_bend_weight <= 1
        ):
            parser.error("--inspire-thumb-bend-weight must be finite and in [0, 1]")
        if (
            not math.isfinite(args.inspire_thumb_full_bend_deg)
            or not 0 < args.inspire_thumb_full_bend_deg <= 180
        ):
            parser.error("--inspire-thumb-full-bend-deg must be finite and in (0, 180]")
    if args.tactile is None:
        args.tactile = "allegro_v5" in active_hands.values()
    if args.allegro_retarget == "dexpilot" and (
        active_hands.get("right") != "allegro_v5" or active_hands.get("left") == "allegro_v5"
    ):
        parser.error(
            "--allegro-retarget dexpilot requires a right Allegro V5 hand and no left Allegro V5 hand."
        )
    if not math.isfinite(args.allegro_command_rate_hz) or args.allegro_command_rate_hz < 0.0:
        parser.error(
            "--allegro-command-rate-hz must be finite and nonnegative (0 disables the limit)."
        )
    if args.camera_preview_port <= 0:
        parser.error("--camera-preview-port must be positive.")
    if args.camera_preview_refresh_interval <= 0.0:
        parser.error("--camera-preview-refresh-interval must be positive.")
    if args.camera_preview_request_timeout <= 0.0:
        parser.error("--camera-preview-request-timeout must be positive.")
    if args.allegro_visualization_rate_hz <= 0.0:
        parser.error("--allegro-visualization-rate-hz must be positive.")
    if args.allegro_tactile_display_max <= 0.0:
        parser.error("--allegro-tactile-display-max must be positive.")

    if not math.isfinite(args.vive_arm_smoothing_ms) or not 0 <= args.vive_arm_smoothing_ms <= 1000:
        parser.error("--vive-arm-smoothing-ms must be finite and in [0, 1000]")

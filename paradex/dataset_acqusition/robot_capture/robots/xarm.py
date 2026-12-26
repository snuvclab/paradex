def add_options(parser):
    parser.add_argument(
        "--arm",
        type=str,
        default="xarm",
        help="Arm controller name. Use 'none' (or empty) to disable arm control.",
    )
    parser.add_argument(
        "--vive-arm-smoothing-ms",
        type=float,
        default=80.0,
        help="VIVE arm position/rotation smoothing time constant in ms (default 80; 0 disables).",
    )
    parser.add_argument(
        "--xarm-servo-api", choices=["cartesian_aa", "angle_j"], default="cartesian_aa"
    )
    parser.add_argument(
        "--no-arm", dest="arm", action="store_const", const="none", help="Disable arm control."
    )


def options(args):
    return dict(
        arm=args.arm,
        arm_kwargs={"servo_api": args.xarm_servo_api} if args.arm == "xarm" else None,
        vive_arm_smoothing_tau_s=args.vive_arm_smoothing_ms / 1000.0,
    )

import argparse


def _inspire_force_limits(text):
    values = [int(value) for value in text.split(",")]
    if len(values) != 6 or not all(0 <= value <= 3000 for value in values):
        raise argparse.ArgumentTypeError("expected six comma-separated values in 0..3000")
    return values


def add_options(parser, network_info):
    # Physical ports belong to the machine configuration, not the retargeting side.
    # Keep the existing layout as the fallback for machines without side settings.
    inspire_network = network_info.get("inspire_ip", {})
    inspire_left_network = inspire_network.get("left", {})
    inspire_right_network = inspire_network.get("right", {})
    parser.add_argument(
        "--inspire-right-interface",
        default=inspire_right_network.get("interface", "enp8s0f1"),
        help="Network interface for the right Inspire Modbus TCP hand.",
    )
    parser.add_argument(
        "--inspire-right-ip",
        default=inspire_right_network.get("ip", "192.168.12.210"),
        help="IP address for the right Inspire Modbus TCP hand.",
    )
    parser.add_argument(
        "--inspire-left-interface",
        default=inspire_left_network.get("interface", "enp8s0f3"),
        help="Network interface for the left Inspire Modbus TCP hand.",
    )
    parser.add_argument(
        "--inspire-left-ip",
        default=inspire_left_network.get("ip", "192.168.11.210"),
        help="IP address for the left Inspire Modbus TCP hand.",
    )

    parser.add_argument(
        "--inspire-left-force-limits",
        type=_inspire_force_limits,
        default=[400, 400, 400, 400, 400, 400],
        help="Left Inspire FORCE_SET (little,ring,middle,index,thumb_bend,thumb_rotate).",
    )
    parser.add_argument(
        "--inspire-right-force-limits",
        type=_inspire_force_limits,
        # The right hand's thumb bend is mechanically stiffer and stalls near
        # ANGLE 245 at 400; 600 reaches the end of travel.
        default=[400, 400, 400, 400, 600, 400],
        help="Right Inspire FORCE_SET (little,ring,middle,index,thumb_bend,thumb_rotate).",
    )
    parser.add_argument(
        "--inspire-retarget",
        choices=["calibrated", "manus", "dexpilot"],
        default="calibrated",
        help=(
            "Inspire finger retargeting: 'calibrated' uses saved per-side UI poses (default; "
            "sides without saved poses retain MANUS); 'manus' maps MANUS ergonomics angles "
            "(with the thumb lock); 'dexpilot' runs AnyTeleop-style fingertip "
            "vector optimization with a glove thumb-IP bend blend."
        ),
    )
    parser.add_argument(
        "--inspire-calibration",
        help="Calibration root containing left/ and right/ pose directories (default: ~/shared_data/retargeter_alignment/inspire_dftp). Explicit roots require saved poses for each active Inspire side.",
    )
    parser.add_argument(
        "--inspire-thumb-bend-weight",
        type=float,
        default=0.7,
        help="DexPilot thumb bend blend: 0=original DexPilot, 1=glove IP bend (default: 0.7).",
    )
    parser.add_argument(
        "--inspire-thumb-full-bend-deg",
        type=float,
        default=60.0,
        help="Glove thumb IP angle mapped to fully closed in DexPilot mode (default: 60 deg).",
    )


def options(args, active_hands):
    # A single right hand keeps the existing USB default unless --ip is set.
    inspire_sides = [
        side
        for side, hand in active_hands.items()
        if args.hand_side in ("left", "bimanual") and hand in ("inspire", "inspire_dftp")
    ]
    hand_kwargs = None
    if inspire_sides:
        inspire_hand_kwargs = {
            side: {
                "interface": getattr(args, f"inspire_{side}_interface"),
                "host": getattr(args, f"inspire_{side}_ip"),
                "force_limits": getattr(args, f"inspire_{side}_force_limits"),
            }
            for side in inspire_sides
        }
        hand_kwargs = (
            inspire_hand_kwargs
            if args.hand_side == "bimanual"
            else inspire_hand_kwargs[args.hand_side]
        )
    return dict(
        ip=args.ip or bool(inspire_sides),
        hand_kwargs=hand_kwargs,
        inspire_retarget=args.inspire_retarget,
        inspire_calibration=args.inspire_calibration,
        inspire_thumb_bend_weight=args.inspire_thumb_bend_weight,
        inspire_thumb_full_bend_deg=args.inspire_thumb_full_bend_deg,
    )

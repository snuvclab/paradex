"""Preview creation and event processing stay on the main thread."""


def start(stack, args, cs, camera_pc_list):
    tactile_plotter = None
    if args.visualize_tactile_realtime:
        if args.hand_side == "bimanual":
            print(
                "Realtime tactile visualization is not supported in bimanual mode. Ignoring option."
            )
        elif args.hand == "allegro_v5" and args.hand_side != "right":
            print(
                "Realtime Allegro visualization currently supports the right hand only. Ignoring option."
            )
        elif args.hand == "allegro_v5":
            from paradex.visualization.allegro_realtime import AllegroRealtimeViser

            tactile_plotter = AllegroRealtimeViser(
                cs.hand,
                update_rate_hz=args.allegro_visualization_rate_hz,
                tactile_display_max=args.allegro_tactile_display_max,
            )
            stack.callback(tactile_plotter.close)
            tactile_plotter.start()
        elif args.hand != "inspire_f1":
            print(
                "Realtime tactile visualization supports inspire_f1 and Allegro V5. Ignoring option."
            )
        elif not args.tactile:
            print("Realtime tactile visualization requires --tactile. Ignoring option.")
        else:
            from paradex.io.robot_controller.inspire_f1_tactile_plotter import (
                InspireF1RealtimeTactilePlotter,
            )

            tactile_plotter = InspireF1RealtimeTactilePlotter(cs.hand)
            stack.callback(tactile_plotter.close)
            if tactile_plotter.enabled:
                tactile_plotter.start()

    camera_preview = None
    if args.camera_mode == "preview":
        from paradex.io.camera_system.capture_pc_preview import CapturePcPreviewGui

        camera_preview = CapturePcPreviewGui(
            pc_list=camera_pc_list,
            port=args.camera_preview_port,
            refresh_interval=args.camera_preview_refresh_interval,
            request_timeout=args.camera_preview_request_timeout,
            side_panel_provider=getattr(tactile_plotter, "render_bgr", None),
        )
        stack.callback(camera_preview.close)
        camera_preview.start()

    def refresh_guis(_session=None):
        """Process preview GUI events on the teleoperation main thread."""

        if camera_preview is not None:
            camera_preview.show()

    return refresh_guis

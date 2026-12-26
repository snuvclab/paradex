"""Standalone, subscribe-only Allegro V5 right-hand URDF viewer.

Run alongside capture_robot: python -m tools.visualize_allegro_v5
MANUS preview: python -m tools.visualize_allegro_v5 --source manus
"""

import argparse
import time
from pathlib import Path

import numpy as np


DEFAULT_URDF = Path.home() / (
    "allegro_ws/allegro_hand_ros2_v5/install/allegro_hand_controllers/"
    "share/allegro_hand_controllers/urdf/allegro_hand_description_right_B.urdf"
)
DRIVER_JOINT_NAMES = tuple(f"joint_{i}_0" for i in range(16))


def manus_positions(data, retargetor, joint_names):
    """Use capture's retargeter and map its driver-order action to the URDF."""
    if data.get("Right") is None:
        return None
    action = retargetor.get_hand_action(data)
    if action is None:
        return None
    return ordered_positions(DRIVER_JOINT_NAMES, action, joint_names)


def run_manus(args, robot, joint_names, status):
    from paradex.io.teleop.vive.receiver import ViveManusROSReceiver
    from paradex.retargetor.unimanual import Retargetor

    retargetor = Retargetor(
        hand_name="allegro_v5", hand_side="Right",
        allegro_retarget=args.allegro_retarget,
        allegro_calibration=args.allegro_calibration,
    )
    receiver = None
    try:
        receiver = ViveManusROSReceiver(
            hand_side="right", use_vive=False, require_left_control=False,
            manus_topics=tuple(args.manus_topics),
        )
        print(f"MANUS right hand -> Allegro V5 ({args.allegro_retarget}); display only", flush=True)
        while not receiver.is_error():
            started = time.monotonic()
            try:
                qpos = manus_positions(receiver.get_data(), retargetor, joint_names)
            except ValueError as exc:
                status.value = f"Invalid MANUS input: {exc}"
            else:
                if qpos is None:
                    status.value = "Waiting for fresh right MANUS input"
                else:
                    robot.update_cfg(qpos)
                    status.value = f"Live MANUS ({args.allegro_retarget})"
            time.sleep(max(0.0, 1.0 / args.rate - (time.monotonic() - started)))
        raise RuntimeError("MANUS receiver stopped with an error")
    finally:
        if receiver is not None:
            receiver.end()
        retargetor.close()


def ordered_positions(names, positions, joint_names):
    """Validate feedback and map by name, independently of message order."""
    if len(names) != len(positions) or len(set(names)) != len(names):
        raise ValueError("Joint names/positions must match and names must be unique")
    by_name = dict(zip(names, positions))
    if any(name not in by_name for name in joint_names):
        raise ValueError("Feedback is missing URDF joints")
    result = np.asarray([by_name[name] for name in joint_names], dtype=float)
    if not np.all(np.isfinite(result)):
        raise ValueError("Feedback contains non-finite positions")
    return result


def load_urdf(path):
    import yourdfpy

    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"URDF not found: {path}; specify --urdf")

    def resolve_mesh(fname):
        filename = fname
        prefix = "package://allegro_hand_controllers/"
        if filename.startswith(prefix):
            return str(path.parent.parent / filename[len(prefix):])
        return str(path.parent / filename)

    return yourdfpy.URDF.load(str(path), filename_handler=resolve_mesh)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--topic", default="/right/allegroHand_0/joint_states")
    parser.add_argument("--source", choices=("feedback", "manus"), default="feedback")
    parser.add_argument("--manus-topics", nargs="+", default=["/manus_glove_0", "/manus_glove_1"])
    parser.add_argument("--allegro-retarget", choices=("calibrated", "direct", "dexpilot", "legacy-0818"), default="calibrated")
    parser.add_argument("--allegro-calibration", help="Calibration anchors, same as capture_robot")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--rate", type=float, default=30.0)
    parser.add_argument("--static", action="store_true", help="Preview URDF without ROS")
    args = parser.parse_args()
    if not np.isfinite(args.rate) or args.rate <= 0:
        parser.error("--rate must be positive and finite")

    import viser
    from viser.extras import ViserUrdf

    urdf = load_urdf(args.urdf)
    server = viser.ViserServer(host=args.host, port=args.port)
    robot = ViserUrdf(server, urdf, root_node_name="/allegro")
    joint_names = tuple(urdf.actuated_joint_names)
    robot.update_cfg(np.zeros(len(joint_names)))
    status = server.gui.add_text("Feedback", initial_value="Waiting for joint states", disabled=True)
    center = np.asarray(urdf.scene.bounding_box.centroid)

    @server.on_client_connect
    def frame_hand(client):
        client.camera.look_at = center
        client.camera.position = center + np.array((0.4, -0.4, 0.3))
        client.camera.up_direction = (0.0, 0.0, 1.0)

    node = None
    ros_initialized = False
    try:
        if args.static:
            status.value = "Static URDF preview"
            while True:
                time.sleep(1)

        if args.source == "manus":
            run_manus(args, robot, joint_names, status)
            return

        import rclpy
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import JointState

        rclpy.init()
        ros_initialized = True
        node = rclpy.create_node("allegro_v5_urdf_viewer")
        latest = None
        received_at = None

        def receive(msg):
            nonlocal latest, received_at
            try:
                latest = ordered_positions(msg.name, msg.position, joint_names)
            except ValueError as exc:
                status.value = str(exc)
                return
            received_at = time.monotonic()

        node.create_subscription(JointState, args.topic, receive, qos_profile_sensor_data)
        print(f"Subscribing to {args.topic}; viewer port {args.port}", flush=True)
        next_render = 0.0
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=1.0 / args.rate)
            now = time.monotonic()
            if now < next_render:
                continue
            next_render = now + 1.0 / args.rate
            if latest is not None:
                robot.update_cfg(latest)
                latest = None
            if received_at is not None:
                age = now - received_at
                status.value = "Live feedback" if age < 1.0 else f"Stale feedback ({age:.1f}s)"
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if ros_initialized and rclpy.ok():
            rclpy.shutdown()
        # Viser's atexit hook owns server shutdown.


if __name__ == "__main__":
    main()

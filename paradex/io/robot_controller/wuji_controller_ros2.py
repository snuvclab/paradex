import os
import time
from threading import Event, Lock, Thread

import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState


ACTION_DOF = 20
CONTROL_RATE_HZ = 100.0
# One Euro filter on outgoing targets.  MANUS frames arrive at 80-90 Hz with
# gaps up to ~65 ms and wuji_direct is unfiltered, so raw targets hold and then
# jump tens of degrees in one tick.  Slow motion is smoothed strongly
# (MIN_CUTOFF), fast motion raises the cutoff to keep latency low (BETA).
FILTER_MIN_CUTOFF_HZ = 1.5
FILTER_BETA = 0.6
FILTER_D_CUTOFF_HZ = 1.0
RECV_RATE_HZ = 80.0
RECV_MIN_INTERVAL = 1.0 / RECV_RATE_HZ
STATE_TOPIC_SUFFIX = "/joint_states"
COMMAND_TOPIC_SUFFIX = "/joint_commands"


def _sensor_qos():
    return QoSProfile(
        reliability=ReliabilityPolicy.BEST_EFFORT,
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
    )


class _Shared:
    def __init__(self):
        self.lock = Lock()
        self.connection_event = Event()
        self.save_event = Event()
        self.action = np.zeros(ACTION_DOF, dtype=np.float32)
        self.joint_value = np.zeros(ACTION_DOF, dtype=np.float32)
        self.feedback_time = float("-inf")
        self.target_time = float("-inf")
        self.pedal_provider = None
        self.data = None


class _WujiStateNode(Node):
    def __init__(self, shared, hand_name, state_topic, joint_names):
        node_name = f"wuji_state_receiver_{hand_name.strip('/').replace('/', '_')}"
        super().__init__(node_name)
        self._shared = shared
        self._last_state_t = 0.0
        self._bad_shape_warned = False
        self._joint_names = joint_names
        self._bare_joint_names = tuple(name.split("_", 1)[1] for name in joint_names)
        self.create_subscription(
            JointState,
            state_topic,
            self._joint_state_cb,
            _sensor_qos(),
        )

    def _joint_state_cb(self, msg):
        now = time.perf_counter()
        if now - self._last_state_t < RECV_MIN_INTERVAL:
            return
        self._last_state_t = now

        names = set(msg.name)
        ordered_names = self._joint_names if names == set(self._joint_names) else self._bare_joint_names
        if (len(msg.position) != ACTION_DOF or len(msg.name) != ACTION_DOF
                or names != set(ordered_names) or not np.isfinite(msg.position).all()):
            if not self._bad_shape_warned:
                self.get_logger().warn("Ignoring Wuji feedback without 20 finite named joint positions.")
                self._bad_shape_warned = True
            return
        by_name = dict(zip(msg.name, msg.position))
        pos = np.asarray([by_name[name] for name in ordered_names], dtype=np.float32)
        with self._shared.lock:
            self._shared.joint_value = pos
            self._shared.feedback_time = now
            if not self._shared.connection_event.is_set():
                self._shared.action = pos.copy()
                self._shared.connection_event.set()


def _is_pedal_pressed(provider):
    try:
        return provider() == 0
    except Exception:
        return False


def _alpha(cutoff_hz, dt):
    tau = 1.0 / (2.0 * np.pi * cutoff_hz)
    return 1.0 / (1.0 + tau / dt)


class _OneEuro:
    def __init__(self, x0):
        self.x = np.asarray(x0, dtype=np.float64).copy()
        self.dx = np.zeros_like(self.x)

    def __call__(self, x, dt):
        x = np.asarray(x, dtype=np.float64)
        dx = (x - self.x) / dt
        self.dx += _alpha(FILTER_D_CUTOFF_HZ, dt) * (dx - self.dx)
        cutoff = FILTER_MIN_CUTOFF_HZ + FILTER_BETA * np.abs(self.dx)
        self.x += _alpha(cutoff, dt) * (x - self.x)
        return self.x.astype(np.float32)


def _publish_loop(shared, pub_cmd, exit_event, get_clock):
    """Send the filtered latest target at CONTROL_RATE_HZ; hold it while the pedal is up."""
    period = 1.0 / CONTROL_RATE_HZ
    last_sent = None
    filt = None
    last_t = None
    while not exit_event.is_set():
        t0 = time.perf_counter()
        if shared.connection_event.is_set():
            with shared.lock:
                desired = shared.action.copy()
                measured = shared.joint_value.copy()
                pedal_provider = shared.pedal_provider
                data = shared.data if shared.save_event.is_set() else None

            if last_sent is None:
                last_sent = measured.copy()
                filt = _OneEuro(last_sent)
                last_t = t0
            dt = max(t0 - last_t, 1e-3)
            last_t = t0
            pedal_held = pedal_provider is None or _is_pedal_pressed(pedal_provider)
            if pedal_held:
                action = filt(desired, dt)
            else:
                # Hold, and reset the filter velocity so re-engaging starts from rest.
                action = last_sent
                filt.x = last_sent.astype(np.float64)
                filt.dx[:] = 0.0

            msg = JointState()
            msg.header.stamp = get_clock().now().to_msg()
            msg.position = action.tolist()
            pub_cmd.publish(msg)
            last_sent = action.copy()

            with shared.lock:
                if data is not None and shared.data is data and shared.save_event.is_set():
                    data["action"].append(action)
                    data["time"].append(time.time())
                    data["position"].append(measured)

        exit_event.wait(max(0.0, period - (time.perf_counter() - t0)))


class WujiControllerROS2:
    """Wuji JointState interface: forwards targets directly, holding the last target while the pedal is up."""

    def __init__(
        self,
        hand_side="right",
        hand_name=None,
        namespace=None,
        command_enabled=True,
        **_,
    ):
        self.hand_side = str(hand_side).strip().lower()
        if self.hand_side not in ("left", "right"):
            raise ValueError("hand_side must be 'left' or 'right'")

        if hand_name is None:
            hand_name = namespace
        if hand_name is None:
            hand_name = f"{self.hand_side}_hand"
        self.hand_name = str(hand_name).strip("/")
        self.state_topic = f"/{self.hand_name}{STATE_TOPIC_SUFFIX}"
        self.command_topic = f"/{self.hand_name}{COMMAND_TOPIC_SUFFIX}"
        self.command_enabled = bool(command_enabled)
        self.joint_names = tuple(
            f"{self.hand_side}_finger{finger}_joint{joint}"
            for finger in range(1, 6)
            for joint in range(1, 5)
        )
        self._owns_rclpy = not rclpy.ok()
        if self._owns_rclpy:
            rclpy.init()

        self.exit_event = Event()
        self.error_event = Event()
        self.capture_path = None
        self._shared = _Shared()

        self._state_node = _WujiStateNode(self._shared, self.hand_name, self.state_topic, self.joint_names)
        self._pub_cmd = (
            self._state_node.create_publisher(
                JointState,
                self.command_topic,
                _sensor_qos(),
            )
            if self.command_enabled
            else None
        )
        self._get_clock = self._state_node.get_clock

        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self._state_node)
        self._state_thread = Thread(target=self._spin_state, daemon=True)
        self._cmd_thread = (
            Thread(target=self._publish_loop_wrapper, daemon=True)
            if self.command_enabled
            else None
        )
        self._state_thread.start()
        if self._cmd_thread is not None:
            self._cmd_thread.start()

    @property
    def connection_event(self):
        return self._shared.connection_event

    @property
    def save_event(self):
        return self._shared.save_event

    def _spin_state(self):
        try:
            self._executor.spin()
        except Exception as exc:
            self._state_node.get_logger().error(f"Wuji state spin failed: {exc}")
            self.error_event.set()

    def _publish_loop_wrapper(self):
        try:
            _publish_loop(self._shared, self._pub_cmd, self.exit_event, self._get_clock)
        except Exception as exc:
            self._state_node.get_logger().error(f"Wuji command publish loop failed: {exc}")
            self.error_event.set()

    def set_pedal_provider(self, provider):
        with self._shared.lock:
            self._shared.pedal_provider = provider

    def move(self, action):
        if not self.command_enabled:
            raise RuntimeError("Wuji commands are disabled for this controller")
        action = np.asarray(action, dtype=np.float32)
        if action.shape == (5, 4):
            action = action.reshape(ACTION_DOF)
        if action.shape != (ACTION_DOF,):
            raise ValueError(f"Wuji action must have shape (20,) or (5, 4), got {action.shape}")
        with self._shared.lock:
            self._shared.action = action.copy()
            self._shared.target_time = time.perf_counter()

    def start(self, save_path):
        with self._shared.lock:
            self.capture_path = save_path
            self._shared.data = {"action": [], "time": [], "position": []}
            self._shared.save_event.set()

    def stop(self):
        with self._shared.lock:
            self._shared.save_event.clear()
            path, data = self.capture_path, self._shared.data
            self.capture_path = None
            self._shared.data = None
        if path is not None and data is not None:
            os.makedirs(path, exist_ok=True)
            for name, value in data.items():
                array = np.asarray(value)
                if name in ("action", "position"):
                    array = array.reshape(-1, ACTION_DOF)
                np.save(os.path.join(path, f"{name}.npy"), array)

    def end(self):
        self.exit_event.set()
        if self._cmd_thread is not None:
            self._cmd_thread.join(timeout=2.0)
        if self._shared.save_event.is_set():
            self.stop()
        try:
            self._executor.remove_node(self._state_node)
        except Exception:
            pass
        self._executor.shutdown()
        self._state_node.destroy_node()
        if self._owns_rclpy:
            rclpy.shutdown()
        self._state_thread.join(timeout=2.0)

    def get_data(self):
        with self._shared.lock:
            return {
                "qpos": self._shared.joint_value.copy(),
                "action": self._shared.action.copy(),
                "time": time.time(),
                "is_connected": self._shared.connection_event.is_set(),
                "joint_names": self.joint_names,
                "state_topic": self.state_topic,
            }

    def is_error(self):
        return self.error_event.is_set()


WujiController = WujiControllerROS2

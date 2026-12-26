# Inspire bimanual wiring

`src/dataset_acquisition/hri/capture_robot.py` keeps logical hand sides separate
from physical Ethernet ports. A left hand connected to the right-hand port
still uses the left MANUS glove, left retargeting, left force limits, and
`hand_left` recording directory.

Set per-machine endpoints in `system/current/network.json`, alongside the
existing `inspire_ip.param` entry:

```json
"inspire_ip": {
    "name": "inspire",
    "left": {"ip": "192.168.11.210", "interface": "enp8s0f1"},
    "param": {"ip": "192.168.11.210", "port": 6000}
}
```

The optional `right` entry has the same format. Missing fields retain the
original layout: left `192.168.11.210` via `enp8s0f3`, right `192.168.12.210`
via `enp8s0f1`. Explicit `--inspire-left-interface`, `--inspire-left-ip`, and
the corresponding right-hand options override the machine settings.
The `param` entry continues to supply the TCP port and unimanual defaults.

On this PC, `enp8s0f1` has address `192.168.12.4/24`; the local address
`192.168.11.4/24` is assigned to `enp8s0f3`. Moving the left hand's cable
does not change its IP. A host route is also required so packets to the
left hand use its new port and a source in its subnet:

```bash
sudo ip route replace 192.168.11.210/32 dev enp8s0f1 src 192.168.11.4
ip route get 192.168.11.210
```

The route output should contain `dev enp8s0f1 src 192.168.11.4`. This route
only redirects that hand's address; it does not change the default gateway
or the rest of `192.168.11.0/24`. It is temporary and must be reapplied after
a reboot or network reconfiguration. It assumes the existing local
`192.168.11.4` address remains assigned to this PC.

With a left Inspire hand and a right Allegro V5, launch using:

```bash
python src/dataset_acquisition/hri/capture_robot.py \
    --name SESSION_NAME --hand-side bimanual \
    --hand-left inspire --hand-right allegro_v5
```

If teleoperation takes too long to start, add `--profile-startup` to see
which constructor is waiting and its elapsed time. Before the VIVE/MANUS
receiver starts, the default path connects the timestamp camera, initializes
both arms (including ROS service readiness), and connects the hands.
The remote camera controller connects asynchronously, so its constructor time
does not measure full remote camera readiness.

To measure startup delays while preserving camera initialization, use:

```bash
python src/dataset_acquisition/hri/capture_robot.py \
    --name SESSION_NAME --hand-side bimanual \
    --hand-left inspire_dftp --hand-right allegro_v5 \
    --profile-startup
```

Camera, trigger, and timestamp monitor construction remains at startup,
before arm, hand, and teleop receiver construction. Camera readiness is
still checked before timestamps and trigger output start when recording.
Timestamp camera connection exceptions now reach the
caller instead of leaving the constructor waiting forever; a backend call
that itself never returns is not covered by this error handling.

For two Inspire hands, use `--hand inspire`. For an absent right hand, use
`--hand-right none`. Confirm the startup message reports
`left=192.168.11.210 via enp8s0f1` before enabling teleoperation with the pedal.

For left-only operation, the same machine endpoint settings apply:

```bash
python src/dataset_acquisition/hri/capture_robot.py \
    --name SESSION_NAME --hand-side left --hand inspire --arm none --no-vive --pedal
```

This uses only the left MANUS glove; VIVE trackers and a right glove are
not required. The left glove controls
the robot hand and is not reused as the pause gesture. `--pedal` enables
teleoperation while held. The same host route above is required with this wiring.

For default MANUS retargeting, the left thumb uses separate anatomical inputs:
`ThumbDIPStretch` controls curl (raw channel 4), and `ThumbMCPSpread` controls
inward opposition (raw channel 5). Full curl is reached at 45 degrees and full
inward opposition at 35 degrees; both map to raw 0. This lets the thumb keep
curling while opposed into the palm, instead of driving both movements from
the old spread/stretch mapping. If DIP stretch is absent, PIP stretch supplies
curl. Older payloads missing both retain the legacy thumb mapping.

This applies to `inspire` and `inspire_dftp` in left-only and bimanual operation.
The other four fingers and the right hand retain their existing mapping.
Commands remain within 0–1000. The two full-travel angles are initial tuning
values in `paradex/retargetor/hand_regargetor.py` and still need physical
tracking validation on the hand.

When moving the left cable back, change its configured interface to
`enp8s0f3` (or remove the `left` entry) and remove the host route:

```bash
sudo ip route del 192.168.11.210/32 dev enp8s0f1
```

## Named MANUS pose capture in the DFTP viewer

With the MANUS publisher running, start the pose UI (simulation by default):

```bash
conda activate robot
sis
source ~/vive-teleop/ros2_ws/install/local_setup.bash
cd ~/paradex
python -m paradex.retargetor.experiment.inspire_dftp_pose_ui --hand-side left
```

Open the Viser address printed in the terminal (normally `http://localhost:8080`).
Optionally enter a pose name and description, hold the MANUS pose, then click
**Capture MANUS pose and freeze**. Adjust the six DFTP command sliders and
click **Save pose and target**. **New pose** adds another independently named
capture; there is no fixed pose list. To retake or rename an existing pose,
select it under **Saved poses**, click **Load selected pose**, then edit or
capture again and save. Recapturing a frozen pose preserves the edited target.
**Resume live preview** applies the saved corrections immediately. The
**Use saved pose calibration** checkbox switches between the calibrated and
original mapping. The original retargeting function is preserved.

Capture assigns a default name when none was entered, so Capture → Save works
without typing a label. The capture result says **Captured, not saved yet**;
successful saving shows the exact JSON path and saved count in the UI and
prints `[DFTP] Saved ...` in the terminal. Failures remain visible in the
capture/save result panel and are also printed to the terminal.

**Edit current pose without capture** freezes the displayed hand and enables
the target sliders. Make the desired target first, then capture the matching
MANUS pose and save; attaching the capture preserves the edited target. A new
calibration record requires a MANUS source. A loaded record can be edited and
saved without another capture.

The six **Offset** sliders add independent offsets to the live retargeting
result: negative values close the finger and positive values open it. Moving
MANUS does not erase these offsets or accumulate the base pose. **Reset live
offsets** clears them. Capturing transfers the displayed offset into the
editable target and clears the live offsets to avoid applying it twice after
saving. Live offsets are session state; saved pose corrections survive restart.

Calibration interpolates target-minus-source commands using RMS distance over
15 MANUS ergonomic angles. Saved inputs reproduce their targets exactly;
corrections fade to zero at 30 degrees RMS distance, preserving the original
mapping outside that neighborhood. Commands stay within 0..1000. Identical
MANUS inputs with conflicting targets are rejected before writing; load and
edit the existing record or recapture a distinct pose instead.

Use `--hand-side right` for the right glove and model. Records are stored under
`~/shared_data/retargeter_alignment/inspire_dftp/<side>/` using numeric ids, so
renaming a pose preserves its identity. Each record includes the name,
description, original MANUS transforms and ergonomics, source command, edited
DFTP target, rendered URDF configuration, hand side, and model hash. Editing a
target preserves the original MANUS capture; recapturing replaces it on save.
Use `--offline` to reopen and edit records without a glove or ROS connection,
or `--output PATH` for a separate dataset. This UI constructs no hand or arm
controller unless `--drive-hand` is supplied.

`capture_robot.py` defaults to `--inspire-retarget calibrated` for both the
`inspire` and `inspire_dftp` aliases. It reads the UI's numbered JSON poses from
`~/shared_data/retargeter_alignment/inspire_dftp/<side>/` at startup and applies
the same correction as the viewer. Each hand loads only its own records;
default side directories without poses keep the original MANUS mapping and
print that decision. Invalid existing records fail startup instead of silently
disabling calibration. Other hand types, including Allegro V5, retain their
own selected retargeters.

Keep your existing capture command to use saved corrections. To use the
original mapping, append `--inspire-retarget manus`; DexPilot remains available
with `--inspire-retarget dexpilot`. `--inspire-calibration /path/to/root`
selects another root containing `left/` and/or `right/` directories; when this
root is explicit, missing poses for an active Inspire side raise an error.
Records are validated and loaded once per capture process. Restart
`capture_robot.py` after changing saved poses in the UI.

To move the physical left hand connected to the right Ethernet port, apply the
host route above, then start:

```bash
python -m paradex.retargetor.experiment.inspire_dftp_pose_ui --hand-side left --drive-hand --inspire-interface enp8s0f1 --inspire-ip 192.168.11.210
```

The real hand receives the same six raw command targets shown in the viewer,
rounded to integers, during live MANUS preview, manual slider edits, and saved
pose loading. Saving records the desired command target, not measured feedback.
**Send preview target to real hand** pauses/resumes updates; when paused or
MANUS data is missing, the controller holds its last target. The controller
performs its existing startup initialization when connecting. `--offline
--drive-hand` supports physical manual editing without ROS: choose **Edit
current pose without capture** or load a saved pose to send targets.
Per-side machine IP/interface settings apply unless explicitly overridden.
Left force limits remain six channels of 400, matching capture_robot defaults.

For an SSH connection, run this on your local computer (replace the SSH host
and port as needed), then open `http://localhost:18080` locally:

```bash
ssh -N -L 18080:127.0.0.1:8080 -p 7777 temp_id@SERVER
```

import os
from threading import Event


def request_capture_name(capture_keyboard, current_name, loop_callback=None):
    while True:
        entered = capture_keyboard.prompt_text(
            f"Capture name [{current_name or 'required'}] (Enter keeps it):",
            loop_callback=loop_callback,
        )
        if entered is None:
            return None
        name = entered.strip() or current_name
        if not name or name in (".", "..") or "\x00" in name or os.path.basename(name) != name:
            print("Enter a nonempty single folder name without a path separator.")
            continue
        return name


def keyboard(stack):
    from ..text_annotation import CaptureKeyboard

    events = {key: Event() for key in ("save", "stop", "exit")}
    reader = CaptureKeyboard(
        {
            "c": events["save"],
            "s": events["stop"],
            "q": events["exit"],
            "y": Event(),
            "n": Event(),
        }
    )
    stack.callback(reader.close)
    reader.start()
    print(
        "Keyboard control: c=start capture, s=stop capture, q=exit, y=grasp success, n=grasp fail"
    )
    print("In keyboard_control mode, gesture states 2/3 do not control session start/stop/exit.")
    return reader, events


def uses_middle_pedal(args):
    return args.pedal or args.hand_side == "bimanual"


def pedal_providers(stack, args, reader):
    from paradex.io.streamdeck_pedal import MiddlePedalState, SoloPedalState

    bimanual = args.hand_side == "bimanual"
    pedal = None
    if args.solo:
        pedal = SoloPedalState(on_press=reader.handle_pedal)
    elif uses_middle_pedal(args):
        pedal = MiddlePedalState()
    if pedal is not None:
        stack.callback(pedal.close)
    return dict(
        bimanual_state_provider=pedal.get_state if bimanual else None,
        unimanual_state_provider=pedal.get_state if args.pedal and not bimanual else None,
    )

from paradex.io.streamdeck_pedal import SoloPedalState


class FakePedal:
    def __init__(self):
        self.opened = False
        self.callback = None

    def open(self):
        self.opened = True

    def set_poll_frequency(self, frequency):
        pass

    def set_key_callback(self, callback):
        self.callback = callback

    def is_open(self):
        return self.opened

    def connected(self):
        return self.opened

    def close(self):
        self.opened = False

    def press(self, key):
        self.callback(self, key, True)
        self.callback(self, key, False)


def test_solo_outer_buttons_emit_press_only_and_middle_is_preserved():
    device = FakePedal()
    presses = []
    pedal = SoloPedalState(on_press=presses.append, device=device)
    try:
        device.press(0)
        device.press(2)
        assert presses == ['left','right']
        assert pedal.get_state() == 1
        device.callback(device, 1, True)
        assert pedal.get_state() == 0
        device.callback(device, 1, False)
        assert pedal.get_state() == 1
    finally:
        pedal.close()
    device.press(0)
    assert presses == ['left','right']

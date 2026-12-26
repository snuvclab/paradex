"""Streaming fault detection for the 26-channel human tactile glove.

Pressing raises a channel from its rest level (about 1500-5000) towards the
int16 limit, so a high value alone is not a fault.  The rules below look for
what a hand cannot do.  Thresholds were tuned on the 2026-12-23 captures.
"""

from collections import deque

import numpy as np

NUM_CHANNELS = 26
FULL_SCALE = 32767

# Median rest level of each channel over the 2026-12-23 captures.
DEFAULT_REST = (
    2199, 1777, 2275, 3335, 2740, 2349, 2307, 1919, 1428, 1802, 2789, 3317, 3315,
    2229, 2476, 2228, 2266, 2657, 2278, 3388, 3339, 1628, 2836, 2245, 4911, 4023,
)

OK, WATCH, FAULT = "ok", "watch", "fault"
_RANK = {OK: 0, WATCH: 1, FAULT: 2}

CONTACT_DELTA = 3000      # above rest by this much = something is pressing
SAT_WATCH_S = 1.5
SAT_FAULT_S = 3.0         # needs SAT_ALONE_S as well
SAT_ALONE_S = 1.0         # saturated while no other channel is pressed
SAT_FAULT_LONG_S = 12.0   # fault even if other channels are pressed
JUMP_DELTA = 12000        # rise within one 20 ms sample
JUMP_MAX_DT = 0.06        # ignore steps across dropped samples
JUMP_WINDOW_S = 10.0
JUMP_FAULT_COUNT = 3
FLAT_WINDOW_S = 4.0
FLAT_OFFSET = 5000        # held this far above rest ...
FLAT_RANGE = 2500         # ... while moving less than this
FLAT_ALONE_FRACTION = 0.9  # share of the window with no other channel pressed
FROZEN_S = 5.0            # exactly one repeated value
CLEAR_S = 3.0             # a fault must stay away this long to clear


class TactileHealth:
    """Feed samples with ``update``; read ``status`` / ``reason`` per channel."""

    def __init__(self, rest=None, num_channels=NUM_CHANNELS):
        self.n = num_channels
        self.set_rest(DEFAULT_REST if rest is None else rest)
        self.reset()

    def set_rest(self, rest):
        rest = np.asarray(rest, dtype=np.float64)
        if rest.shape != (self.n,):
            raise ValueError(f"rest must have {self.n} values")
        self.rest = rest

    def reset(self):
        zeros = lambda: np.zeros(self.n)
        self.prev_t = None
        self.prev_x = None
        self.sat_s, self.sat_alone_s = zeros(), zeros()
        self.same_s = zeros()
        self.jumps = [deque() for _ in range(self.n)]
        self.window = deque()
        self.status = [OK] * self.n
        self.reason = [""] * self.n
        self._clear_since = [None] * self.n

    def update(self, t, x):
        """Process one sample; return ``[(channel_index, status, reason), ...]`` changes."""
        x = np.asarray(x, dtype=np.float64)
        if self.prev_t is not None and (t <= self.prev_t or t - self.prev_t > 1.0):
            # Stream restarted: history across the gap says nothing about a channel.
            status, reason = self.status, self.reason
            self.reset()
            self.status, self.reason = status, reason
        dt = 0.0 if self.prev_t is None else t - self.prev_t

        saturated = x >= FULL_SCALE
        contact = x > self.rest + CONTACT_DELTA
        # A channel already known to be faulty is not evidence that a hand is pressing.
        contact &= np.array([s != FAULT for s in self.status])
        alone = (contact.sum() - contact) == 0

        self.sat_s = np.where(saturated, self.sat_s + dt, 0.0)
        self.sat_alone_s = np.where(saturated, self.sat_alone_s + dt * alone, 0.0)
        if self.prev_x is not None:
            same = (x == self.prev_x) & ~saturated
            self.same_s = np.where(same, self.same_s + dt, 0.0)
            if dt <= JUMP_MAX_DT:
                for c in np.flatnonzero(x - self.prev_x > JUMP_DELTA):
                    self.jumps[c].append(t)
        for jumps in self.jumps:
            while jumps and t - jumps[0] > JUMP_WINDOW_S:
                jumps.popleft()

        self.window.append((t, x, alone))
        while t - self.window[0][0] > FLAT_WINDOW_S:
            self.window.popleft()
        flat = np.zeros(self.n, dtype=bool)
        if t - self.window[0][0] > FLAT_WINDOW_S * 0.95:
            values = np.stack([v for _, v, _ in self.window])
            low, high = values.min(0), values.max(0)
            quiet = np.stack([a for _, _, a in self.window]).mean(0) >= FLAT_ALONE_FRACTION
            flat = (low > self.rest + FLAT_OFFSET) & (high - low < FLAT_RANGE) & (high < FULL_SCALE)
            # Once flagged, a flat channel stays flagged even while the hand works.
            flat &= quiet | np.array([s == FAULT for s in self.status])

        self.prev_t, self.prev_x = t, x
        changes = []
        for c in range(self.n):
            change = self._settle(c, t, *self._judge(c, x[c], flat[c]))
            if change:
                changes.append(change)
        return changes

    def _judge(self, c, value, flat):
        sat, jumps = self.sat_s[c], len(self.jumps[c])
        if jumps >= JUMP_FAULT_COUNT:
            return FAULT, f"급점프 반복 ({JUMP_WINDOW_S:.0f}초에 {JUMP_FAULT_COUNT}회 이상): 배선 의심"
        if sat >= SAT_FAULT_LONG_S or (sat >= SAT_FAULT_S and self.sat_alone_s[c] >= SAT_ALONE_S):
            return FAULT, "최댓값 32767에 고정"
        if flat:
            return FAULT, f"{round(value, -3):.0f} 부근에 고정, 접촉 없음"
        if self.same_s[c] >= FROZEN_S:
            return FAULT, f"값이 {value:.0f}에서 멈춤"
        if sat >= SAT_WATCH_S:
            return WATCH, "최댓값 지속: 세게 누르는 중이면 정상"
        if jumps:
            return WATCH, "급점프 1회 이상"
        return OK, ""

    def _settle(self, c, t, status, reason):
        """Raise at once, but only lower a level after CLEAR_S of better readings."""
        current = self.status[c]
        if _RANK[status] < _RANK[current]:
            if self._clear_since[c] is None:
                self._clear_since[c] = t
            if t - self._clear_since[c] < CLEAR_S:
                return None
        self._clear_since[c] = None
        if status == current:
            return None
        self.status[c], self.reason[c] = status, reason
        return c, status, reason


def check_recording(times, samples, rest=None):
    """Run the same rules over a saved episode; return ``{channel_index: summary}`` of faults."""
    health = TactileHealth(rest)
    found, since = {}, {}
    for t, x in zip(times, samples):
        for c, status, reason in health.update(float(t), x):
            if status == FAULT:
                since[c] = t
                entry = found.setdefault(c, {"start": float(t - times[0]), "seconds": 0.0, "reasons": []})
                if reason not in entry["reasons"]:
                    entry["reasons"].append(reason)
            elif c in since:
                found[c]["seconds"] += float(t - since.pop(c))
    for c, t in since.items():
        found[c]["seconds"] += float(times[-1] - t)
    return found

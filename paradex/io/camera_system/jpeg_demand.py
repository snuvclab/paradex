"""Coalesce concurrent requests, never queue JPEG work ahead of demand."""

import threading


class JpegDemand:
    def __init__(self):
        self.cv = threading.Condition()
        self.waiters = 0
        self.busy = False
        self.sequence = 0
        self.value = None
        self.closed = False

    def request(self, timeout=0.7):
        with self.cv:
            previous = self.sequence
            self.waiters += 1
            try:
                if self.cv.wait_for(
                    lambda: self.closed or self.sequence != previous, timeout
                ):
                    return None if self.closed else self.value
                return None
            finally:
                self.waiters -= 1

    def take(self):
        with self.cv:
            if not self.waiters or self.busy or self.closed:
                return False
            self.busy = True
            return True

    def complete(self, value):
        with self.cv:
            self.value = value
            self.busy = False
            self.sequence += 1
            self.cv.notify_all()

    def close(self):
        with self.cv:
            self.closed = True
            self.value = None
            self.cv.notify_all()

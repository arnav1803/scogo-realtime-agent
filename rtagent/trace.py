"""Timestamped event log. Everything the HUD shows and the benchmark reports comes from here."""
from collections import Counter

from .clock import now


class Trace:
    def __init__(self):
        self.events = []
        self.counts = Counter()
        self.listeners = []

    def __call__(self, kind, **data):
        event = {"t": now(), "kind": kind, **data}
        self.events.append(event)
        self.counts[kind] += 1
        for listener in self.listeners:
            listener(event)
        return event

    def since(self, t, kind=None):
        return [e for e in self.events if e["t"] >= t and kind in (None, e["kind"])]

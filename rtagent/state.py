"""Shared state between the loops: the newest screen and the current intent."""
import asyncio
import base64
import re

import cv2
import numpy as np


class Signal:
    """Broadcast wake-up: every current waiter resumes on notify()."""

    def __init__(self):
        self._event = asyncio.Event()

    def notify(self):
        self._event.set()
        self._event = asyncio.Event()

    async def wait(self, timeout=None):
        event = self._event
        try:
            await asyncio.wait_for(event.wait(), timeout)
            return True
        except TimeoutError:
            return False


class Frame:
    def __init__(self, img: np.ndarray, t: float, seq: int):
        self.img, self.t, self.seq = img, t, seq
        self._url = {}

    def data_url(self, width: int) -> str:
        """JPEG at model resolution. Memoised so an unchanged screen sends identical
        bytes, which is what lets the server reuse its cached image tokens."""
        if width not in self._url:
            h, w = self.img.shape[:2]
            img = self.img
            if w > width:
                img = cv2.resize(img, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
            jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1]
            self._url[width] = "data:image/jpeg;base64," + base64.b64encode(jpg).decode()
        return self._url[width]


class Screen:
    """One-slot mailbox. A 30 FPS writer can never get ahead of a 2 FPS reader because
    there is nowhere for old frames to wait.

    `latest` is always the newest frame. `key` is the newest frame that differed
    meaningfully from the previous key, and is what normally goes to the model.
    """

    CELL = 16          # change is judged per 16x16 px cell
    CELL_DELTA = 6.0   # mean grey-level difference for a cell to count as changed
    MIN_CELLS = 6      # a caret or a ticking clock stays below this

    def __init__(self):
        self.latest: Frame | None = None
        self.key: Frame | None = None
        self.changed = Signal()
        self.frames_in = 0
        self.keyframes = 0
        self._key_cells = None

    def _cells(self, img):
        h, w = img.shape[:2]
        small = cv2.resize(img, (w // self.CELL, h // self.CELL), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.int16)

    def push(self, img, t):
        self.frames_in += 1
        self.latest = Frame(img, t, self.frames_in)
        cells = self._cells(img)
        if self._key_cells is None or self._key_cells.shape != cells.shape or \
                np.count_nonzero(np.abs(cells - self._key_cells) > self.CELL_DELTA) >= self.MIN_CELLS:
            self._promote(cells)

    def _promote(self, cells):
        self.key, self._key_cells = self.latest, cells
        self.keyframes += 1
        self.changed.notify()

    def refresh(self) -> Frame:
        """Take the newest frame as key even if the change was small (e.g. a checkbox)."""
        if self.latest is not self.key:
            self.key, self._key_cells = self.latest, self._cells(self.latest.img)
        return self.key


_FILLER = re.compile(r"\b(um+|uh+|er+m*|hmm+)\b")


def normalise(text):
    text = re.sub(r"[^\w\s]", " ", text.lower().replace("'", ""))
    return " ".join(_FILLER.sub(" ", text).split())


class Intent:
    """What the user wants, versioned. `epoch` changes whenever the words do, so any
    work tagged with an older epoch can be recognised and thrown away."""

    def __init__(self):
        self.text = ""
        self.epoch = 0
        self.settled = False
        self.changed = Signal()

    def update(self, text) -> bool:
        same = normalise(text) == normalise(self.text)
        self.text = text.strip()
        if same:
            return False
        self.epoch += 1
        self.settled = False
        self.changed.notify()
        return True

    def settle(self):
        if not self.settled:
            self.settled = True
            self.changed.notify()

    def unsettle(self):
        """The user started talking again: hold anything not yet executed."""
        if self.settled:
            self.settled = False
            self.changed.notify()

    async def wait_settled(self, epoch) -> bool:
        while self.epoch == epoch and not self.settled:
            await self.changed.wait()
        return self.epoch == epoch

"""Is a click still aimed at what the model was looking at?

The model picks coordinates on a frame that is a few hundred ms old by the time the
click runs. Compare what surrounded the target then with the newest frame:
unchanged -> click; same thing elsewhere -> follow it; otherwise -> stale.

Rows in a table often contain identical buttons, and only the rest of the row says
which one was meant. So the full-width row is compared first. The narrower strip is a
fallback for when something unrelated changed beside the target, and it only counts
if it matches in exactly one place.
"""
import cv2
import numpy as np

HALF_W, HALF_H = 0.30, 0.026   # strip half-size as a fraction of the frame
PIXEL_DELTA = 40               # grey levels; above video-codec noise
MAX_CHANGED = 0.015            # fraction of the strip allowed to differ in place
MIN_MATCH = 0.90               # template correlation needed to follow a target
MIN_LEAD = 0.04                # and its margin over the runner-up


def _similar(a, b):
    return np.count_nonzero(cv2.absdiff(a, b) > PIXEL_DELTA) <= MAX_CHANGED * a.size


def _find(strip, image, dx, dy):
    """Top-left corner of the only good match for `strip`, or None.
    Searches at half resolution: 4x fewer pixels, and +-1 px doesn't matter to a click."""
    if strip.std() < 4:        # featureless: correlation would be meaningless
        return None
    strip, image = (cv2.resize(i, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA) for i in (strip, image))
    dx, dy = dx // 2, dy // 2
    score = cv2.matchTemplate(image, strip, cv2.TM_CCOEFF_NORMED)
    _, best, _, (bx, by) = cv2.minMaxLoc(score)
    if best < MIN_MATCH:
        return None
    score[max(0, by - dy):by + dy, max(0, bx - dx):bx + dx] = -1
    return (bx * 2, by * 2) if best - score.max() >= MIN_LEAD else None


def locate(seen, current, x, y) -> tuple[int, int] | None:
    """Where the thing at (x, y) in `seen` is in `current`, or None if it's gone."""
    if seen.shape != current.shape:
        return None
    h, w = seen.shape[:2]
    a, b = cv2.cvtColor(seen, cv2.COLOR_BGR2GRAY), cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
    dx, dy = int(w * HALF_W), int(h * HALF_H)
    y0, y1 = max(0, y - dy), min(h, y + dy)
    row = a[y0:y1]
    if _similar(row, b[y0:y1]):
        return x, y
    x0, x1 = max(0, x - dx), min(w, x + dx)
    for strip, left in ((row, 0), (row[:, x0:x1], x0)):
        if found := _find(strip, b, dx, dy):
            return x + found[0] - left, y + found[1] - y0
    return None

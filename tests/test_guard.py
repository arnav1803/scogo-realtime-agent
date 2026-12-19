import cv2
import numpy as np
from rtagent.guard import locate

NAMES = ["Printer offline", "VPN drops daily", "Laptop overheating", "Password reset", "Wifi slow", "Email bounce"]


def table(rows, top=100, noise=0):
    img = np.full((540, 960, 3), 250, np.uint8)
    for i, name in enumerate(rows):
        y = top + i * 60
        cv2.line(img, (0, y + 30), (960, y + 30), (220, 220, 220), 1)
        cv2.putText(img, name, (60, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 1, cv2.LINE_AA)
        cv2.rectangle(img, (800, y - 16), (900, y + 16), (200, 90, 30), -1)
        cv2.putText(img, "Assign", (820, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    if noise:
        n = np.random.default_rng(0).integers(-noise, noise + 1, img.shape)
        img = np.clip(img.astype(int) + n, 0, 255).astype(np.uint8)
    return img


def test_unchanged_target_stays_put_despite_codec_noise():
    assert locate(table(NAMES), table(NAMES, noise=8), 120, 220) == (120, 220)


def near(got, want):
    return got is not None and abs(got[0] - want[0]) <= 2 and abs(got[1] - want[1]) <= 2


def test_target_that_moved_is_followed():
    after = table(["New critical outage"] + NAMES)
    assert near(locate(table(NAMES), after, 120, 220), (120, 280))


def test_identical_buttons_are_told_apart_by_their_row():
    """Every row has the same Assign button; the click must follow its own row."""
    after = table(["New critical outage"] + NAMES)
    assert near(locate(table(NAMES), after, 850, 220), (850, 280))


def test_vanished_target_is_stale():
    after = table([n for n in NAMES if n != "Laptop overheating"])
    assert locate(table(NAMES), after, 120, 220) is None


def test_target_covered_by_dialog_is_stale():
    after = table(NAMES)
    cv2.rectangle(after, (40, 80), (930, 500), (90, 90, 90), -1)
    assert locate(table(NAMES), after, 120, 220) is None


def test_unrelated_change_beside_the_target_does_not_block_it():
    after = table(NAMES)
    cv2.rectangle(after, (600, 60), (940, 500), (90, 90, 90), -1)
    assert near(locate(table(NAMES), after, 120, 220), (120, 220))


def test_ambiguous_button_is_stale_rather_than_guessed():
    """Row titles are hidden, so nothing says which Assign button is which."""
    after = table(NAMES)
    cv2.rectangle(after, (0, 60), (500, 500), (90, 90, 90), -1)
    assert locate(table(NAMES), after, 850, 220) is None

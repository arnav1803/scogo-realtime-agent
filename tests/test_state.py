import asyncio
import numpy as np
from rtagent.state import Intent, Screen


def frame(v=0):
    return np.full((540, 960, 3), v, np.uint8)


def test_screen_keeps_only_the_newest_frame():
    s = Screen()
    for i in range(30):
        s.push(frame(i * 8), t=i / 30)
    assert s.latest.img[0, 0, 0] == 29 * 8
    assert s.frames_in == 30


def test_blinking_cursor_is_not_a_meaningful_change():
    s = Screen()
    s.push(frame(255), 0)
    key = s.key
    img = frame(255)
    img[100:118, 200:202] = 0
    s.push(img, 1)
    assert s.key is key and s.latest is not key


def test_new_panel_is_a_meaningful_change():
    s = Screen()
    s.push(frame(255), 0)
    img = frame(255)
    img[100:300, 200:500] = 120
    s.push(img, 1)
    assert s.key is s.latest


def test_slow_drift_is_still_noticed():
    """Changes are measured against the keyframe, so small steps add up."""
    s = Screen()
    s.push(frame(200), 0)
    first = s.key
    for i in range(1, 30):
        s.push(frame(200 - i), i)
    assert s.key is not first


def test_intent_epoch_moves_only_when_the_words_change():
    i = Intent()
    i.update("open the")
    e = i.epoch
    i.update("Open the,")
    assert i.epoch == e
    i.update("open the um")
    assert i.epoch == e
    i.update("open the ticket")
    assert i.epoch == e + 1


def test_changed_words_unsettle_the_intent():
    i = Intent()
    i.update("save")
    i.settle()
    assert i.settled
    i.update("save no cancel")
    assert not i.settled


async def test_wait_settled_reports_superseded_epochs():
    i = Intent()
    i.update("save")
    waiter = asyncio.create_task(i.wait_settled(i.epoch))
    await asyncio.sleep(0)
    i.update("cancel")
    assert await waiter is False
    waiter = asyncio.create_task(i.wait_settled(i.epoch))
    await asyncio.sleep(0)
    i.settle()
    assert await waiter is True

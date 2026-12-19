from rtagent.commands import Command
from rtagent.hands import DesktopHands


def run(cmd, point=None):
    return DesktopHands(send=lambda e: None).events(cmd, point)


def test_click_moves_to_the_absolute_position_then_presses():
    move, down, up = run(Command("click", x=500, y=1000), (0.5, 1.0))
    assert (move.u.mi.dx, move.u.mi.dy) == (32768, 65535)
    assert move.u.mi.flags == 0x8001 and (down.u.mi.flags, up.u.mi.flags) == (2, 4)


def test_typing_sends_unicode_press_and_release_pairs():
    events = run(Command("type", text="hé😀"))
    assert len(events) == 2 * 4                     # the emoji is two UTF-16 units
    assert events[2].u.ki.scan == ord("é") and events[3].u.ki.flags == 0x0006


def test_scroll_down_is_a_negative_wheel_delta():
    (wheel,) = run(Command("scroll", text="down"))
    assert wheel.u.mi.data == 0xFFFFFFFF - 480 + 1

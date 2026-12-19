"""Run commands: in a sandboxed browser tab, or on the real Windows desktop."""
import asyncio
import ctypes
import sys


class BrowserHands:
    def __init__(self, page):
        self.page = page

    async def run(self, cmd, point):
        mouse, keyboard = self.page.mouse, self.page.keyboard
        if point:
            size = self.page.viewport_size
            x, y = point[0] * size["width"], point[1] * size["height"]
            await mouse.click(x, y, click_count=2 if cmd.verb == "double" else 1)
        elif cmd.verb == "type":
            await keyboard.insert_text(cmd.text)
        elif cmd.verb == "key":
            await keyboard.press(cmd.text)
        elif cmd.verb == "scroll":
            await mouse.wheel(0, 400 if cmd.text == "down" else -400)


class _Mouse(ctypes.Structure):
    _fields_ = [("dx", ctypes.c_long), ("dy", ctypes.c_long), ("data", ctypes.c_ulong),
                ("flags", ctypes.c_ulong), ("time", ctypes.c_ulong), ("extra", ctypes.c_void_p)]


class _Key(ctypes.Structure):
    _fields_ = [("vk", ctypes.c_ushort), ("scan", ctypes.c_ushort), ("flags", ctypes.c_ulong),
                ("time", ctypes.c_ulong), ("extra", ctypes.c_void_p)]


class _Union(ctypes.Union):
    _fields_ = [("mi", _Mouse), ("ki", _Key)]


class _Input(ctypes.Structure):
    _fields_ = [("type", ctypes.c_ulong), ("u", _Union)]


def mouse_event(flags, dx=0, dy=0, data=0):
    return _Input(0, _Union(mi=_Mouse(dx, dy, data & 0xFFFFFFFF, flags, 0, None)))


def key_event(vk=0, scan=0, flags=0):
    return _Input(1, _Union(ki=_Key(vk, scan, flags, 0, None)))


class DesktopHands:
    """Real mouse and keyboard, primary monitor. Share the entire screen, not a window:
    positions are mapped from the shared picture to the whole monitor."""

    VK = {"Enter": 0x0D, "Escape": 0x1B, "Tab": 0x09, "Backspace": 0x08, "Delete": 0x2E,
          "ArrowUp": 0x26, "ArrowDown": 0x28, "ArrowLeft": 0x25, "ArrowRight": 0x27,
          "PageUp": 0x21, "PageDown": 0x22, "Home": 0x24, "End": 0x23}
    MOVE, DOWN, UP, WHEEL, ABSOLUTE = 0x0001, 0x0002, 0x0004, 0x0800, 0x8000
    KEY_UP, UNICODE = 0x0002, 0x0004

    def __init__(self, send=None):
        if send is None and sys.platform != "win32":
            raise SystemExit("Desktop control is Windows-only. Use --sandbox.")
        self._send = send or self._send_input

    @staticmethod
    def _send_input(events):
        array = (_Input * len(events))(*events)
        if ctypes.windll.user32.SendInput(len(events), array, ctypes.sizeof(_Input)) != len(events):
            raise OSError("Windows blocked the input (is an administrator window in front?)")

    def events(self, cmd, point):
        if point:
            x, y = (round(p * 65535) for p in point)
            press = [mouse_event(self.DOWN), mouse_event(self.UP)]
            return [mouse_event(self.MOVE | self.ABSOLUTE, x, y)] + press * (2 if cmd.verb == "double" else 1)
        if cmd.verb == "type":
            units = cmd.text.encode("utf-16-le")
            codes = [int.from_bytes(units[i:i + 2], "little") for i in range(0, len(units), 2)]
            return [key_event(scan=c, flags=self.UNICODE | up) for c in codes for up in (0, self.KEY_UP)]
        if cmd.verb == "key":
            return [key_event(vk=self.VK[cmd.text]), key_event(vk=self.VK[cmd.text], flags=self.KEY_UP)]
        return [mouse_event(self.WHEEL, data=-480 if cmd.text == "down" else 480)]

    async def run(self, cmd, point):
        self._send(self.events(cmd, point))
        await asyncio.sleep(0.01)

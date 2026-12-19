"""The model's output language: one short command per line.

A line is complete at its newline, so a command can run while the next one is still
being generated. It also costs fewer tokens than JSON tool calls.
"""
import re
from dataclasses import dataclass

KEYS = {k.lower(): k for k in
        ["Enter", "Escape", "Tab", "Backspace", "Delete", "ArrowUp", "ArrowDown",
         "ArrowLeft", "ArrowRight", "PageUp", "PageDown", "Home", "End"]}
CONTROL = {"look", "wait", "done"}


@dataclass(frozen=True)
class Command:
    verb: str
    x: int | None = None     # 0-1000, relative to screen width
    y: int | None = None     # 0-1000, relative to screen height
    text: str | None = None  # what to type or press, or the name of the click target

    def __str__(self):
        if self.x is not None:
            return f"{self.verb} {self.text or 'target'} @ {self.x} {self.y}"
        return f"{self.verb} {self.text}" if self.text else self.verb


def parse(line: str) -> Command | None:
    """Return a Command, or None if the line isn't exactly one we allow."""
    line = line.strip().lstrip("-*` ").rstrip("`")
    verb, _, rest = line.partition(" ")
    verb, rest = verb.lower(), rest.strip()
    if verb in CONTROL and not rest:
        return Command(verb)
    if verb in ("click", "double"):
        m = re.fullmatch(r"(?:(.*?)\s*@\s*)?[\[(]?\s*(\d{1,4})\s*[, ]\s*(\d{1,4})\s*[\])]?", rest)
        if m and max(x := int(m[2]), y := int(m[3])) <= 1000:
            return Command(verb, x=x, y=y, text=m[1] or None)
    elif verb == "type":
        if len(rest) > 1 and rest[0] == rest[-1] and rest[0] in "\"'":
            rest = rest[1:-1]
        if rest:
            return Command("type", text=rest)
    elif verb == "key" and rest.lower() in KEYS:
        return Command("key", text=KEYS[rest.lower()])
    elif verb == "scroll" and rest.lower() in ("up", "down"):
        return Command("scroll", text=rest.lower())
    return None


class LineParser:
    def __init__(self):
        self._buf = ""
        self.rejected = []

    def _parse(self, line):
        cmd = parse(line)
        if cmd is None and line.strip():
            self.rejected.append(line.strip())
        return [cmd] if cmd else []

    def feed(self, delta) -> list[Command]:
        *lines, self._buf = (self._buf + delta).split("\n")
        return [c for line in lines for c in self._parse(line)]

    def close(self) -> list[Command]:
        line, self._buf = self._buf, ""
        return self._parse(line)

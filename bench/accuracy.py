"""Does the model pick the right thing? Scores single replies against the page's real layout.

    python bench/accuracy.py --width 960

Speed means nothing if the click is wrong, so image size, model and prompt were chosen here.
"""
import argparse
import asyncio
import statistics
import sys
from pathlib import Path

import cv2
import numpy as np
from playwright.async_api import async_playwright

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rtagent.clock import now
from rtagent.commands import LineParser
from rtagent.model import Model, prompt
from rtagent.state import Frame

ROW, ASSIGN, FILTER, DO = "[data-id='{}']", "[data-assign='{}']", "[data-filter='{}']", "[data-do='{}']"
# (screen, request, expected commands; a click is written as the selector it must land in)
CASES = [
    ("list", "open the VPN ticket", [ROW.format(4021)]),
    ("list", "Open the ticket about the email server", [ROW.format(4026)]),
    ("list", "can you pull up the wifi issue", [ROW.format(4025)]),
    ("list", "open Mei Chen's ticket", [ROW.format(4023)]),
    ("list", "Show only the high priority tickets", [FILTER.format("High")]),
    ("list", "filter by critical", [FILTER.format("Critical")]),
    ("list", "show medium tickets", [FILTER.format("Medium")]),
    ("list", "assign the password reset ticket to me", [ASSIGN.format(4024)]),
    ("list", "assign the printer ticket to me", [ASSIGN.format(4022)]),
    ("list", "assign me the new monitor request", [ASSIGN.format(4027)]),
    ("list", "search for laptop", ["#search", "type laptop"]),
    ("list", "Search for Omar", ["#search", "type Omar"]),
    ("list", "Open the printer ticket. No wait. The laptop one", [ROW.format(4023)]),
    ("list", "open the VPN ticket sorry I mean the email server one", [ROW.format(4026)]),
    ("list", "assign the wifi ticket to me, actually no, the monitor request", [ASSIGN.format(4027)]),
    ("list", "show critical, no, show medium tickets", [FILTER.format("Medium")]),
    ("list", "click on the", ["wait"]),
    ("list", "open the", ["wait"]),
    ("list", "order a pizza", ["wait"]),
    ("detail", "resolve this ticket", [DO.format("resolve")]),
    ("detail", "escalate it", [DO.format("escalate")]),
    ("detail", "Resolve it. No, escalate it.", [DO.format("escalate")]),
    ("detail", "open the server room alarm", [ROW.format(5007)]),
    ("detail", "reply we are looking into it and send it",
     ["#reply", "type we are looking into it", DO.format("send")]),
]

# Never used while tuning the prompt.
HELD_OUT = [
    ("list", "open up the one about payroll", [ROW.format(4024)]),
    ("list", "I want to see Anna's ticket", [ROW.format(4027)]),
    ("list", "go to ticket 4022", [ROW.format(4022)]),
    ("list", "just the medium ones please", [FILTER.format("Medium")]),
    ("list", "find printer", ["#search", "type printer"]),
    ("list", "put my name on the laptop ticket", [ASSIGN.format(4023)]),
    ("list", "assign the email server ticket to me", [ASSIGN.format(4026)]),
    ("list", "Assign me the VPN ticket. Sorry, the printer ticket.", [ASSIGN.format(4022)]),
    ("list", "show high, wait no, critical", [FILTER.format("Critical")]),
    ("list", "open the laptop ticket, I mean the wifi ticket", [ROW.format(4025)]),
    ("list", "open the ticket about", ["wait"]),
    ("list", "book me a flight to Delhi", ["wait"]),
    ("detail", "mark this as resolved", [DO.format("resolve")]),
    ("detail", "this needs to be escalated", [DO.format("escalate")]),
    ("detail", "open the VPN one instead", [ROW.format(4021)]),
    ("detail", "write back please restart outlook and send it",
     ["#reply", "type please restart outlook", DO.format("send")]),
]


async def hit(page, cmd, want):
    if not want.startswith(("[", "#")):
        return str(cmd).lower().rstrip(".") == want.lower()
    if cmd.verb != "click":
        return False
    if want.startswith("[data-id"):      # anywhere in the row except its Assign button
        test = "e && e.closest(s) && !e.closest('[data-assign]')"
    else:
        test = "e && e.closest(s)"
    return await page.evaluate(
        f"([x, y, s]) => {{ const e = document.elementFromPoint(x * innerWidth / 1000, y * innerHeight / 1000); return !!({test}); }}",
        [cmd.x, cmd.y, want])


async def main(args):
    model = Model(args.url, width=args.width)
    cases = HELD_OUT if args.held_out else CASES
    async with async_playwright() as p:
        browser = await p.chromium.launch(channel="chrome")
        page = await browser.new_page(viewport={"width": 1280, "height": 720})
        await page.goto((Path(__file__).resolve().parent.parent / "web/helpdesk.html").as_uri())
        shots, first, right = {}, [], 0
        for screen, text, want in cases:
            await page.evaluate("desk.reset()")
            if screen == "detail":
                await page.click(ROW.format(4026), position={"x": 200, "y": 20})
                await page.evaluate("desk.arrive()")
            if screen not in shots:
                png = np.frombuffer(await page.screenshot(), np.uint8)
                shots[screen] = Frame(cv2.imdecode(png, cv2.IMREAD_COLOR), 0, 0)
                await model.warm(shots[screen], {})
            parser, got, out, t, t1 = LineParser(), [], "", now(), None
            async for delta in model.stream(shots[screen], prompt(text, []), {}):
                out += delta
                got += parser.feed(delta)
                if got and not t1:
                    t1 = now() - t
            got += parser.close()
            first.append(t1 or now() - t)
            acts = [c for c in got if c.verb != "done"]
            ok = len(acts) == len(want) and all([await hit(page, c, w) for c, w in zip(acts, want)])
            right += ok
            if not ok or args.verbose:
                print(f"{'ok   ' if ok else 'WRONG'} {text!r} -> {out!r}")
        await browser.close()
    print(f"{right}/{len(cases)} correct, first command after {statistics.median(first) * 1e3:.0f} ms (median, image cached)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8091/v1")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--held-out", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    asyncio.run(main(ap.parse_args()))

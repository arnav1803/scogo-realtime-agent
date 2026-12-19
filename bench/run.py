"""End-to-end benchmark: concurrent agent vs the sequential loop, same model throughout.

Speech is synthesised to WAV, played into the WebRTC audio track like a microphone, and
the helpdesk page itself timestamps the resulting clicks. Latency is
    (page received the action) - (last audible sample of speech was sent).

    python scripts/serve_model.py            # in another terminal
    python bench/run.py                      # everything, writes bench/results.json
    python bench/run.py --modes concurrent sequential --repeats 2
"""
import argparse
import asyncio
import base64
import json
import platform
import random
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import cv2
from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rtagent.agent import Agent, Config
from rtagent.clock import now
from rtagent.ears import STT, Ears
from rtagent.hands import BrowserHands
from rtagent.model import Model
from rtagent.sequential import SequentialAgent
from rtagent.webrtc import Server

# name: (speech, actions the page must log in order, change the screen during inference?)
TASKS = {
    "open": ("Open the ticket about the VPN", [["open", "4021"]], None),
    "filter": ("Show only the high priority tickets", [["filter", "High"]], None),
    "assign": ("Assign the password reset ticket to me", [["assign", "4024"]], None),
    "search": ("Search for laptop", [["click", "search"], ["input:search", "laptop"]], None),
    "correct": ("Open the printer ticket, no wait, the laptop one", [["open", "4023"]], None),
    # Same, but with a 0.9 s pause after the first sentence: acting on it is reasonable, so
    # only the final state counts.
    "late_correct": ("Open the printer ticket. No wait. The laptop one", [["open", "4023"]], None),
    "shift": ("Open the laptop ticket", [["open", "4023"]], "desk.arrive()"),
    "two_step": ("Open the email server ticket and then escalate it", [["open", "4026"], ["escalate", "4026"]], None),
}
FULL = dict(stream_actions=True, speculate=True, warm=True, guard=True)
# name: (agent class, Config switches, Model switches)
MODES = {
    "sequential": (SequentialAgent, {}, dict(keep_alive=False, cache=False)),
    "sequential+cache": (SequentialAgent, {}, dict(keep_alive=True, cache=True)),
    "concurrent": (Agent, FULL, {}),
    "no streaming": (Agent, {**FULL, "stream_actions": False}, {}),
    "no speculation": (Agent, {**FULL, "speculate": False}, {}),
    "no warm-up": (Agent, {**FULL, "warm": False}, {}),
    "no cache": (Agent, {**FULL, "warm": False}, dict(cache=False)),
    "no guard": (Agent, {**FULL, "guard": False}, {}),
}


def power():
    if platform.system() != "Windows":
        return "unknown"
    out = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Battery).BatteryStatus"],
                         capture_output=True, text=True).stdout.strip()
    return {"1": "battery", "2": "mains", "": "mains"}.get(out, "mains")


def make_speech(folder):
    if not all((folder / f"{k}.wav").exists() for k in TASKS):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "lines.txt").write_text("\n".join(f"{k}|{v[0]}" for k, v in TASKS.items()))
        subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                        str(ROOT / "scripts/make_speech.ps1"), str(folder / "lines.txt"), str(folder)], check=True)
    return {k: base64.b64encode((folder / f"{k}.wav").read_bytes()).decode() for k in TASKS}


class Rig:
    """One browser with the helpdesk page and the client page, sharing the former."""

    def __init__(self, stt, url, headed=False, port=8095, save_frames=None):
        self.stt, self.url, self.headed, self.port = stt, url, headed, port
        self.mode, self.save_frames = None, save_frames

    async def __aenter__(self):
        self.server = Server(self._make, port=self.port)
        await self.server.start()
        self._pw = await async_playwright().start()
        self.browser = await self._pw.chromium.launch(channel="chrome", headless=not self.headed, args=[
            "--auto-select-tab-capture-source-by-title=Service Desk", "--autoplay-policy=no-user-gesture-required"])
        base = f"http://127.0.0.1:{self.port}/"
        self.desk = await (await self.browser.new_context(viewport={"width": 1280, "height": 720})).new_page()
        await self.desk.goto(base + "helpdesk")
        self.panel = await (await self.browser.new_context(viewport={"width": 460, "height": 720})).new_page()
        self.base = base
        return self

    async def __aexit__(self, *_):
        await self.browser.close()
        await self._pw.stop()
        await self.server.stop()

    def _make(self, screen, mic):
        kind, cfg, net = MODES[self.mode]
        self.track = screen
        return kind(screen, Model(self.url, **net), BrowserHands(self.desk), Ears(mic, self.stt), Config(**cfg))

    async def connect(self, mode):
        self.mode = mode
        await self.panel.goto(self.base + "?nomic")
        await self.panel.click("#start")
        await self.panel.wait_for_function("document.getElementById('start').textContent === 'Listening'", timeout=15000)
        self.agent, self.frames = self.server.agent, {}
        stream, complete = self.agent.model.stream, self.agent.model.complete
        if self.save_frames:
            self.agent.model.stream = lambda f, *a: (self.frames.update({f.seq: f}), stream(f, *a))[1]
            self.agent.model.complete = lambda f, *a: (self.frames.update({f.seq: f}), complete(f, *a))[1]
        while self.agent.screen.latest is None:
            await asyncio.sleep(0.05)
        await asyncio.sleep(2)               # let WebRTC bandwidth estimation ramp up

    def _finished(self, ends):
        """Has the final wording been dealt with? Work on an earlier version doesn't count:
        the sequential loop may still have the corrected request waiting."""
        events = self.agent.trace.since(ends)
        return any(e["kind"] == "settled" for e in events) and any(
            e["kind"] in ("goal_done", "waiting") and e["epoch"] == self.agent.intent.epoch for e in events)

    async def trial(self, task, wav, seed):
        _, want, disturb = TASKS[task]
        agent = self.agent
        await self.desk.mouse.move(640, 60)
        await self.desk.evaluate("seed => desk.reset(seed)", seed)
        await asyncio.sleep(random.uniform(2.6, 3.0))   # past the "same request" window
        t0 = now()
        armed = bool(disturb)

        def on_event(event):
            nonlocal armed
            # The disturbance lands 80 ms after the model got the frame it will answer from.
            if armed and event["kind"] == "infer_start":
                armed = False
                asyncio.get_running_loop().call_later(
                    0.08, lambda: asyncio.ensure_future(self.desk.evaluate(disturb)))
        agent.trace.listeners.append(on_event)
        speech = await self.panel.evaluate("wav => speak(wav)", wav)
        ends = speech["ends"] / 1e3
        while not self._finished(ends) and now() < ends + 10:
            await asyncio.sleep(0.02)
        await asyncio.sleep(0.15)
        agent.trace.listeners.remove(on_event)

        log = [e for e in await self.desk.evaluate("desk.log()") if e["t"] / 1e3 > t0]
        got = [[e["action"], e["value"]] for e in log]
        events = agent.trace.since(t0)
        if self.save_frames:
            for n, e in enumerate(e for e in events if e["kind"] == "infer_start"):
                if frame := self.frames.get(e["frame"]):
                    Path(self.save_frames).mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(f"{self.save_frames}/{self.mode}-{task}-{n}.png", frame.img)
        calls = [e for e in events if e["kind"] == "infer_end"]
        heard = [e for e in events if e["kind"] == "settled"]
        return {
            "mode": self.mode, "task": task, "seed": seed, "ok": (got[-1:] if task == "late_correct" else got) == want, "got": got,
            "first_ms": (log[0]["t"] / 1e3 - ends) * 1e3 if log else None,
            "last_ms": (log[-1]["t"] / 1e3 - ends) * 1e3 if log else None,
            "heard": heard[-1]["text"] if heard else None,
            "settled_ms": (heard[-1]["t"] - ends) * 1e3 if heard else None,
            "reply": [e["output"] for e in calls],
            "calls": sum(e["kind"] in ("infer_start", "warm_start") for e in events),
            "superseded": sum(e.get("superseded", 0) for e in events),
            "moved": sum(e["kind"] == "moved" for e in events),
            "dropped": sum(e["kind"] == "dropped" for e in events),
            "errors": [e["message"] for e in events if e["kind"] == "error"],
            "timeline": [[round((e["t"] - ends) * 1e3), e["kind"], e.get("cmd") or e.get("text") or ""] for e in events],
        }


def pct(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, round(q * (len(values) - 1)))]


def summarise(trials):
    groups = defaultdict(list)
    for t in trials:
        groups[t["mode"]].append(t)
    print(f"\n{'mode':18} {'right':>8} {'p50 first':>10} {'p90 first':>10} {'under 1s':>9} {'p50 last':>9} {'calls':>6}")
    for mode, ts in groups.items():
        first, last = [t["first_ms"] for t in ts if t["ok"] and t["task"] != "late_correct"], [t["last_ms"] for t in ts if t["ok"]]
        if not first:
            print(f"{mode:18} 0/{len(ts)}")
            continue
        print(f"{mode:18} {sum(t['ok'] for t in ts):>4}/{len(ts):<3} {pct(first, .5):>8.0f}ms {pct(first, .9):>8.0f}ms "
              f"{sum(f < 1000 for f in first) / len(first):>8.0%} {pct(last, .5):>7.0f}ms {statistics.mean(t['calls'] for t in ts):>6.1f}")


async def main(args):
    speech = make_speech(ROOT / "bench/audio")
    stt, trials = STT(), []
    meta = {"power_at_start": power(), "cpu": platform.processor(), "repeats": args.repeats, "started": now()}
    print("power:", meta["power_at_start"])
    async with Rig(stt, args.url, args.headed, save_frames=args.save_frames) as rig:
        # Interleave modes so thermal or power drift hits all of them equally.
        for rep in range(args.repeats):
            for mode in random.sample(args.modes, len(args.modes)):
                await rig.connect(mode)
                for task in random.sample(args.tasks, len(args.tasks)):
                    t = await rig.trial(task, speech[task], seed=1 + rep * 100 + list(TASKS).index(task))
                    trials.append({**t, "rep": rep})
                    print(f"{rep} {mode:17} {task:9} {'ok   ' if t['ok'] else 'WRONG'} "
                          f"first {t['first_ms'] or 0:5.0f}  last {t['last_ms'] or 0:5.0f}  calls {t['calls']}"
                          + ("" if t["ok"] else f"  heard={t['heard']!r} got={t['got']} reply={t['reply']} {t['errors']}"), flush=True)
                    if args.timeline:
                        print(*t["timeline"], sep="\n")
            meta["power_at_end"] = power()
            if args.out:                     # after every round, so an interruption loses little
                Path(args.out).write_text(json.dumps({"meta": meta, "trials": trials}, indent=1))
    summarise(trials)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modes", nargs="+", choices=list(MODES), default=list(MODES))
    ap.add_argument("--tasks", nargs="+", choices=list(TASKS), default=list(TASKS))
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--url", default="http://127.0.0.1:8091/v1")
    ap.add_argument("--headed", action="store_true")
    ap.add_argument("--timeline", action="store_true", help="print every event of every trial")
    ap.add_argument("--save-frames", metavar="DIR", help="keep the exact frames the model saw")
    ap.add_argument("--out", default=str(ROOT / "bench/results.json"))
    asyncio.run(main(ap.parse_args()))

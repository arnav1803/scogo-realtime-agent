"""The concurrent agent: observe, listen, infer and execute run at the same time and
only talk through `Screen`, `Intent` and one action queue.
"""
import asyncio
import contextlib
from dataclasses import dataclass, field

from .clock import now
from .commands import Command, LineParser
from .guard import locate
from .model import prompt
from .state import Frame, Intent, Screen
from .trace import Trace


@dataclass
class Config:
    # Each switch is one technique, so the benchmark can turn them off one at a time.
    stream_actions: bool = True    # run each command as its line completes
    speculate: bool = True         # infer at the first pause, before the intent settles
    warm: bool = True              # cache the screenshot when speech starts
    guard: bool = True             # check the target is still there before clicking
    max_steps: int = 8             # inference calls allowed per request


@dataclass
class Action:
    cmd: Command
    epoch: int
    frame: Frame


class Agent:
    def __init__(self, screen_source, model, hands, ears=None, config=None, trace=None):
        self.source, self.model, self.hands, self.ears = screen_source, model, hands, ears
        self.cfg = config or Config()
        self.trace = trace or Trace()
        self.screen, self.intent = Screen(), Intent()
        self.actions: asyncio.Queue[Action] = asyncio.Queue()
        self.history: list[Command] = []
        self.idle = asyncio.Event()        # set when there is no goal to work on
        self.idle.set()
        self._wake = asyncio.Event()
        self._want = None                  # why the model should run next
        self._want_warm = False
        self._asked_epoch = -1             # newest epoch already sent to the model
        self._steps = 0
        self._generation = None
        self._waiting = False              # model said "wait": retry when the screen changes
        if ears:
            ears.attach(self)

    async def run(self):
        """observe, listen, infer and execute, concurrently, until cancelled."""
        loops = [self.observe(), self.infer(), self.execute(), self._retry_when_screen_changes()]
        if self.ears:
            loops.append(self.ears.listen())
        tasks = [asyncio.create_task(loop) for loop in loops]
        try:
            await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    # ---- observe -------------------------------------------------------------------

    async def observe(self):
        async for img, t in self.source.frames():
            self.screen.push(img, t)

    # ---- listen: called by Ears, or directly for typed instructions ----------------

    def on_speech_start(self, new_request):
        if new_request:
            self.on_words("")
            self.history.clear()
            self._steps = 0
        self.intent.unsettle()
        if self.cfg.warm:
            self._want_warm = True
            self._wake.set()

    def on_words(self, text):
        if not self.intent.update(text):
            return
        # Everything in flight answers a question the user is no longer asking.
        self._want = None
        self._waiting = False
        dropped = self._purge()
        if self._generation and not self._generation.done():
            self._generation.cancel()
            dropped += 1
        self.trace("intent", text=self.intent.text, epoch=self.intent.epoch, superseded=dropped)

    def on_pause(self):
        if self.cfg.speculate:
            self._ask_for_intent()

    def on_settled(self):
        self.intent.settle()
        self.trace("settled", text=self.intent.text)
        self._ask_for_intent()

    def say(self, text):
        """A complete instruction that didn't come from the microphone."""
        self._said_at = now()
        self.on_speech_start(new_request=True)
        self.on_words(text)
        self.on_settled()

    def _ask_for_intent(self):
        if self.intent.text and self._asked_epoch != self.intent.epoch:
            self._ask("intent")

    def _ask(self, why):
        self.idle.clear()
        self._want = why
        self._wake.set()

    def _purge(self):
        n = self.actions.qsize()
        while not self.actions.empty():
            self.actions.get_nowait()
        return n

    # ---- infer ---------------------------------------------------------------------

    async def infer(self):
        """Sleeps unless something asked for the model, so an idle screen costs nothing."""
        while True:
            await self._wake.wait()
            self._wake.clear()
            if self.screen.key is None:
                await self.screen.changed.wait()
            why, self._want = self._want, None
            if why:
                self._want_warm = False
                job = self._generate(why)
            elif self._want_warm:
                self._want_warm = False
                job = self._warm()
            else:
                continue
            self._generation = asyncio.create_task(job)
            try:
                await asyncio.wait({self._generation})
            finally:
                self._generation.cancel()
            if not self._generation.cancelled() and (error := self._generation.exception()):
                self.trace("error", where="infer", message=str(error))
                self._finish()

    async def _warm(self):
        usage = {}
        self.trace("warm_start")
        await self.model.warm(self.screen.key, usage)
        self.trace("warm_end", usage=usage)

    async def _generate(self, why):
        epoch = self._asked_epoch = self.intent.epoch
        # For new words keep the cached keyframe; after an action look at the real thing.
        frame = self.screen.key if why == "intent" else self.screen.refresh()
        self._steps += 1
        if self._steps > self.cfg.max_steps:
            self.trace("gave_up", steps=self._steps - 1)
            return self._finish()
        usage, parser, text, commands = {}, LineParser(), "", []
        self.trace("infer_start", why=why, epoch=epoch, frame=frame.seq, frame_age=now() - frame.t)
        first = True
        stream = self.model.stream(frame, prompt(self.intent.text, self.history), usage)
        async with contextlib.aclosing(stream):
            async for delta in stream:
                if first:
                    self.trace("first_token", epoch=epoch)
                    first = False
                text += delta
                for cmd in parser.feed(delta):
                    commands.append(cmd)
                    if self.cfg.stream_actions:
                        self._push(cmd, epoch, frame)
        for cmd in parser.close():
            commands.append(cmd)
            if self.cfg.stream_actions:
                self._push(cmd, epoch, frame)
        if not commands or commands[-1].verb not in ("look", "wait", "done"):
            commands.append(Command("done"))
            if self.cfg.stream_actions:
                self._push(commands[-1], epoch, frame)
        if not self.cfg.stream_actions:
            for cmd in commands:
                self._push(cmd, epoch, frame)
        self.trace("infer_end", epoch=epoch, output=text, rejected=parser.rejected, usage=usage)

    def _push(self, cmd, epoch, frame):
        self.trace("command", cmd=str(cmd), epoch=epoch)
        self.actions.put_nowait(Action(cmd, epoch, frame))

    # ---- execute -------------------------------------------------------------------

    async def execute(self):
        while True:
            action = await self.actions.get()
            if not await self.intent.wait_settled(action.epoch):
                self.trace("dropped", cmd=str(action.cmd), reason="intent changed")
                continue
            try:
                await self._perform(action)
            except Exception as error:     # one failed click must not stop the agent
                self.trace("error", where="execute", message=str(error))
                self._purge()
                self._finish()

    async def _perform(self, action):
        cmd, point = action.cmd, None
        if cmd.verb == "done":
            return self._finish()
        if cmd.verb == "wait":
            self._waiting = True
            self.trace("waiting", epoch=self.intent.epoch)
            self.idle.set()
            return
        if cmd.verb == "look":
            await self._screen_to_respond()
            if action.epoch == self.intent.epoch:
                self._ask("look")
            return
        if cmd.x is not None:
            seen, current = action.frame, self.screen.latest
            h, w = seen.img.shape[:2]
            x, y = min(w - 1, cmd.x * w // 1000), min(h - 1, cmd.y * h // 1000)
            point = x, y
            if self.cfg.guard and current is not seen:
                point = locate(seen.img, current.img, x, y)
            if point is None:
                self.trace("dropped", cmd=str(cmd), reason="target changed")
                self._cancel_rest()
                return self._ask("stale")
            if point != (x, y):
                self.trace("moved", cmd=str(cmd), dx=point[0] - x, dy=point[1] - y)
            point = point[0] / w, point[1] / h
        await self.hands.run(cmd, point)
        self._acted_at = now()
        self.history.append(cmd)
        self.trace("executed", cmd=str(cmd), epoch=action.epoch, since_speech=self._since_speech())

    def _since_speech(self):
        """Seconds since the user last spoke (or pressed Send)."""
        return now() - max(self._said_at, self.ears.last_voice if self.ears else 0)

    def _cancel_rest(self):
        """Later commands assumed this one worked."""
        self._purge()
        if self._generation and not self._generation.done():
            self._generation.cancel()

    _acted_at = _said_at = 0.0

    async def _screen_to_respond(self, quiet=0.12, limit=0.8):
        """Wait for the last action to show up on screen, then for it to stop moving."""
        deadline = now() + limit
        while self.screen.key.t < self._acted_at and now() < deadline:
            await self.screen.changed.wait(deadline - now())
        while now() < deadline and await self.screen.changed.wait(quiet):
            pass

    def _finish(self):
        self._waiting = False
        self.trace("goal_done", epoch=self.intent.epoch, steps=self._steps)
        self.idle.set()

    async def _retry_when_screen_changes(self):
        """"Click Download when it appears": ask again only once the screen has changed."""
        while True:
            await self.screen.changed.wait()
            if self._waiting and self.intent.settled:
                self._waiting = False
                await self._screen_to_respond()
                self._ask("screen changed")

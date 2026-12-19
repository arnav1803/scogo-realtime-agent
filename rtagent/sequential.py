"""The baseline: screenshot -> model -> wait for the whole reply -> act -> repeat.

Shares the ears, prompt, parser, model and hands with the concurrent agent, so the only
thing the benchmark compares is the control loop.
"""
import asyncio

from .agent import Agent
from .clock import now
from .commands import LineParser
from .model import prompt


class SequentialAgent(Agent):
    def on_speech_start(self, new_request):
        if new_request:
            self.on_words("")

    def on_words(self, text):
        if self.intent.update(text):
            self.trace("intent", text=self.intent.text, epoch=self.intent.epoch, superseded=0)

    def on_pause(self):
        pass

    async def execute(self):
        await asyncio.Event().wait()

    async def infer(self):
        while True:
            await self._wake.wait()
            self._wake.clear()
            if not self._want:
                continue
            self._want, self._asked_epoch = None, self.intent.epoch
            self.history.clear()
            try:
                await self._work(self.intent.text)
            except Exception as error:
                self.trace("error", where="sequential", message=str(error))
            self.trace("goal_done", epoch=self._asked_epoch)
            self.idle.set()

    async def _work(self, request):
        for _ in range(self.cfg.max_steps):
            while self.screen.latest is None:
                await asyncio.sleep(0.01)
            frame, usage, parser = self.screen.latest, {}, LineParser()
            self.trace("infer_start", why="step", epoch=self.intent.epoch, frame=frame.seq, frame_age=now() - frame.t)
            reply = await self.model.complete(frame, prompt(request, self.history), usage)
            self.trace("infer_end", output=reply, usage=usage)
            commands = parser.feed(reply) + parser.close()
            for cmd in commands:
                if cmd.verb in ("look", "wait", "done"):
                    break
                point = (cmd.x / 1000, cmd.y / 1000) if cmd.x is not None else None
                await self.hands.run(cmd, point)
                self._acted_at = now()
                self.history.append(cmd)
                self.trace("executed", cmd=str(cmd), since_speech=self._since_speech())
            if not commands or commands[-1].verb != "look":
                return
            await self._screen_to_respond()

import asyncio
import contextlib
import cv2
import numpy as np
import pytest
from rtagent.agent import Agent, Config
from rtagent.clock import now
from tests.test_guard import NAMES, table


class FakeScreen:
    def __init__(self, img, fps=60):
        self.img, self.fps = img, fps

    async def frames(self):
        while True:
            yield self.img, now()
            await asyncio.sleep(1 / self.fps)


class FakeModel:
    """Streams a scripted reply one line at a time, `delay` seconds apart."""

    def __init__(self, reply, delay=0.03):
        self.reply, self.delay = reply, delay
        self.calls, self.cancelled, self.warmed = [], 0, 0

    async def stream(self, frame, text, usage):
        self.calls.append((frame, text, now()))
        reply = self.reply(text, len(self.calls)) if callable(self.reply) else self.reply
        try:
            for line in reply:
                await asyncio.sleep(self.delay)
                yield line + "\n"
        except (asyncio.CancelledError, GeneratorExit):
            self.cancelled += 1
            raise

    async def warm(self, frame, usage):
        self.warmed += 1


class FakeHands:
    def __init__(self, on_run=None):
        self.ran, self.on_run = [], on_run

    async def run(self, cmd, point):
        self.ran.append((str(cmd), point, now()))
        if self.on_run:
            self.on_run(cmd)

    @property
    def commands(self):
        return [r[0] for r in self.ran]


@contextlib.asynccontextmanager
async def running(model, hands=None, img=None, **cfg):
    screen = FakeScreen(table(NAMES) if img is None else img)
    agent = Agent(screen, model, hands or FakeHands(), config=Config(**cfg))
    task = asyncio.create_task(agent.run())
    while agent.screen.key is None:
        await asyncio.sleep(0.005)
    try:
        yield agent, screen
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


async def finish(agent):
    await asyncio.sleep(0)
    await asyncio.wait_for(agent.idle.wait(), 5)


async def test_first_command_runs_before_generation_finishes():
    model, hands = FakeModel(["click laptop @ 125 407", "type hi", "key Enter", "done"], delay=0.1), FakeHands()
    async with running(model, hands) as (agent, _):
        agent.say("go")
        await finish(agent)
        end = agent.trace.since(0, "infer_end")[0]["t"]
    assert hands.commands == ["click laptop @ 125 407", "type hi", "key Enter"]
    assert end - hands.ran[0][2] > 0.2


async def test_idle_screen_activity_costs_no_inference():
    model = FakeModel(["done"])
    async with running(model) as (agent, screen):
        for i in range(10):
            screen.img = np.full((540, 960, 3), i * 25, np.uint8)
            await asyncio.sleep(0.03)
        assert agent.screen.keyframes > 5
    assert not model.calls and not model.warmed


async def test_speculative_commands_wait_for_the_intent_to_settle():
    model, hands = FakeModel(["click laptop @ 125 407", "done"]), FakeHands()
    async with running(model, hands) as (agent, _):
        agent.on_speech_start(True)
        agent.on_words("open laptop")
        agent.on_pause()
        await asyncio.sleep(0.15)
        assert len(model.calls) == 1 and not hands.ran
        agent.on_settled()
        await finish(agent)
        assert hands.commands == ["click laptop @ 125 407"]
        assert len(model.calls) == 1          # settling reused the speculative answer


async def test_changing_your_mind_mid_sentence_runs_only_the_final_wish():
    model = FakeModel(lambda text, n: ["click cancel @ 1 1" if "cancel" in text else "click save @ 2 2", "look"] + ["click other @ 9 9"] * 20)
    hands = FakeHands()
    async with running(model, hands, guard=False) as (agent, _):
        agent.on_speech_start(True)
        agent.on_words("click save")
        agent.on_pause()
        await asyncio.sleep(0.1)              # model is mid-answer for "save"
        agent.on_speech_start(False)
        agent.on_words("click save no click cancel")
        assert agent.actions.empty()
        agent.on_pause()
        agent.on_settled()
        await asyncio.sleep(0.1)
    assert model.cancelled >= 1
    assert hands.commands[0] == "click cancel @ 1 1" and "click save @ 2 2" not in hands.commands


async def test_talking_again_holds_queued_commands():
    model, hands = FakeModel(["click laptop @ 125 407", "type a", "type b", "done"], delay=0.08), FakeHands()
    async with running(model, hands) as (agent, _):
        agent.say("go")
        while not hands.ran:
            await asyncio.sleep(0.01)
        agent.on_speech_start(False)
        await asyncio.sleep(0.3)
        assert hands.commands == ["click laptop @ 125 407"]
        agent.on_settled()                    # it was only a cough: carry on
        await finish(agent)
        assert hands.commands == ["click laptop @ 125 407", "type a", "type b"]


async def test_click_follows_a_row_that_moved_during_inference():
    model, hands = FakeModel(["click laptop @ 125 407", "done"], delay=0.2), FakeHands()
    async with running(model, hands) as (agent, screen):
        agent.say("open laptop")
        await asyncio.sleep(0.05)
        screen.img = table(["New critical outage"] + NAMES)
        await finish(agent)
        assert agent.trace.counts["moved"] == 1
    assert hands.ran[0][1][1] * 540 == pytest.approx(280, abs=3)


async def test_vanished_target_is_not_clicked_and_model_looks_again():
    model = FakeModel(lambda text, n: ["click laptop @ 125 407", "done"] if n == 1 else ["done"], delay=0.2)
    hands = FakeHands()
    async with running(model, hands) as (agent, screen):
        agent.say("open laptop")
        await asyncio.sleep(0.05)
        screen.img = np.full((540, 960, 3), 90, np.uint8)
        await asyncio.sleep(0.3)
        await finish(agent)
    assert not hands.ran
    assert len(model.calls) == 2 and model.calls[1][0].img[0, 0, 0] == 90


async def test_slow_model_always_gets_the_newest_frame():
    model = FakeModel(lambda text, n: ["look"] if n < 4 else ["done"], delay=0.3)
    async with running(model) as (agent, screen):
        async def animate():
            i = 0
            while True:
                screen.img = cv2.rectangle(table(NAMES), (0, 0), (960, i % 500), (0, 0, 0), -1)
                i += 40
                await asyncio.sleep(1 / 60)
        task = asyncio.create_task(animate())
        agent.say("watch")
        await finish(agent)
        task.cancel()
        assert agent.screen.frames_in > 50
        ages = [e["frame_age"] for e in agent.trace.since(0, "infer_start")[1:]]
    assert len(model.calls) == 4 and max(ages) < 0.05


async def test_wait_retries_only_after_the_screen_changes():
    model = FakeModel(lambda text, n: ["wait"] if n == 1 else ["click laptop @ 125 407", "done"])
    hands = FakeHands()
    async with running(model, hands) as (agent, screen):
        agent.say("open laptop when it appears")
        await asyncio.sleep(0.4)
        assert len(model.calls) == 1
        screen.img = np.full((540, 960, 3), 90, np.uint8)
        await asyncio.sleep(1.2)
        assert len(model.calls) == 2 and hands.commands == ["click laptop @ 125 407"]


async def test_model_failure_is_reported_and_agent_survives():
    def reply(text, n):
        if n == 1:
            raise RuntimeError("boom")
        return ["click laptop @ 125 407", "done"]
    model, hands = FakeModel(reply), FakeHands()
    async with running(model, hands) as (agent, _):
        agent.say("one")
        await finish(agent)
        assert agent.trace.counts["error"] == 1
        agent.say("two")
        await finish(agent)
    assert hands.commands == ["click laptop @ 125 407"]


async def test_runaway_goal_stops_at_the_step_limit():
    model = FakeModel(["look"], delay=0.01)
    async with running(model, max_steps=3) as (agent, _):
        agent.say("loop forever")
        await finish(agent)
    assert len(model.calls) == 3

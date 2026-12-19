"""Speech timing with a scripted recogniser and real-time audio chunks."""
import asyncio
import contextlib

import numpy as np

from rtagent.clock import now
from rtagent.ears import RATE, Ears


class Mic:
    """Plays [(is_speech, seconds), ...] in real time, then silence."""

    def __init__(self, script):
        rng = np.random.default_rng(0)
        self.pcm = np.concatenate([rng.normal(0, 0.1 if loud else 0.0005, int(RATE * s)).astype(np.float32)
                                   for loud, s in [*script, (False, 5)]])
        self.at, self.start = 0, now()

    async def read(self):
        await asyncio.sleep(0.02)
        end = min(len(self.pcm), int((now() - self.start) * RATE))
        chunk, self.at = self.pcm[self.at:end], end
        return chunk, self.start + end / RATE


class Recogniser:
    """Says one word per 0.5 s of loud audio; the last one only appears on flush()."""

    def __init__(self):
        self.resets = 0
        self.reset()

    def reset(self):
        self.loud, self.flushed, self.resets = 0, 0, self.resets + 1

    def feed(self, pcm):
        self.loud += int(np.count_nonzero(np.abs(pcm) > 0.02) / 0.84)
        return self._text(max(self.flushed, self.loud // (RATE // 2) - 1))

    def flush(self):
        self.flushed = round(self.loud / (RATE / 2))
        return self._text(self.flushed)

    def _text(self, n):
        return " ".join(f"w{i}" for i in range(n))


class Log:
    def __init__(self):
        self.events = []

    def __getattr__(self, name):
        return lambda *a, **k: self.events.append((name, (*a, *k.values()), now()))

    def names(self, *skip):
        return [e[0] for e in self.events if e[0] not in skip]

    def at(self, name):
        return [e[2] for e in self.events if e[0] == name]


async def play(script, seconds):
    mic, log = Mic(script), Log()
    ears = Ears(mic, Recogniser())
    ears.attach(log)
    task = asyncio.create_task(ears.listen())
    await asyncio.sleep(seconds)
    assert not task.done(), task.exception()
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
    return mic, log


async def test_pause_flushes_the_last_word_before_settling():
    mic, log = await play([(False, .3), (True, 1.0)], 2.0)
    assert log.names("on_words") == ["on_speech_start", "on_pause", "on_settled"]
    assert [e[1][0] for e in log.events if e[0] == "on_words"][-1] == "w0 w1"
    end_of_speech = mic.start + 1.3
    assert 0.12 < log.at("on_pause")[0] - end_of_speech < 0.25
    assert 0.30 < log.at("on_settled")[0] - end_of_speech < 0.45


async def test_short_gap_inside_a_sentence_does_not_settle():
    _, log = await play([(True, 1.0), (False, .22), (True, 1.0)], 3.0)
    assert log.names("on_words").count("on_settled") == 1
    assert log.names("on_words")[-1] == "on_settled"


async def test_quick_follow_up_continues_the_request_but_a_later_one_is_new():
    _, log = await play([(True, .6), (False, .8), (True, .6), (False, 2.4), (True, .6)], 5.8)
    assert [e[1][0] for e in log.events if e[0] == "on_speech_start"] == [True, False, True]


async def test_silence_and_clicks_do_nothing():
    _, log = await play([(False, .5), (True, .02), (False, .5)], 1.2)
    assert log.events == []

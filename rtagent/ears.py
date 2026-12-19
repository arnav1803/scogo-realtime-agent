"""Streaming speech: audio in, a continuously updated intent out.

Timeline for one request (silence measured from the last voiced audio):

    speech starts   -> on_speech_start: the agent can warm the model's cache
    while speaking  -> on_words with each partial transcript
    + pause_ms      -> flush the recogniser, on_pause: start inference speculatively
    + settle_ms     -> on_settled: commands may now run
"""
import asyncio
from pathlib import Path

import numpy as np
import sherpa_onnx

from .clock import now

RATE = 16000
WINDOW = RATE // 50        # 20 ms
DEFAULT_MODEL = Path(__file__).resolve().parent.parent / \
    "models/stt/sherpa-onnx-streaming-zipformer-en-kroko-2025-08-06"


class STT:
    def __init__(self, model_dir=DEFAULT_MODEL, threads=2):
        d = Path(model_dir)
        self._rec = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(d / "tokens.txt"), encoder=str(d / "encoder.onnx"),
            decoder=str(d / "decoder.onnx"), joiner=str(d / "joiner.onnx"),
            num_threads=threads, sample_rate=RATE, feature_dim=80, provider="cpu")
        self.reset()
        self.feed(np.zeros(RATE, np.float32))   # first inference is slow; get it over with
        self.reset()

    def reset(self):
        self._stream = self._rec.create_stream()

    def feed(self, pcm) -> str:
        self._stream.accept_waveform(RATE, pcm)
        while self._rec.is_ready(self._stream):
            self._rec.decode_stream(self._stream)
        return self._rec.get_result(self._stream).strip()

    def flush(self) -> str:
        """The recogniser works in ~640 ms blocks, so the last word can sit unread until
        more audio arrives. Hand it 1.6 s of silence now (80-200 ms of CPU) instead of
        waiting for real silence. Less than that sometimes loses the last word."""
        return self.feed(np.zeros(int(RATE * 1.6), np.float32))


class VoiceDetector:
    """Energy threshold over a tracked noise floor."""

    def __init__(self):
        self.floor = 0.003

    def __call__(self, window) -> bool:
        rms = float(np.sqrt(np.mean(window ** 2)) + 1e-9)
        if rms < self.floor:
            self.floor = rms * 0.5 + self.floor * 0.5
        else:
            self.floor = min(self.floor * 1.005, 0.02)
        return rms > max(0.006, self.floor * 3)


class Ears:
    def __init__(self, mic, stt, pause_ms=140, settle_ms=320, new_request_ms=2000):
        self.mic, self.stt = mic, stt
        self.pause, self.settle, self.gap = pause_ms / 1e3, settle_ms / 1e3, new_request_ms / 1e3
        self.last_voice = 0.0

    def attach(self, agent):
        self.agent = agent

    async def listen(self):
        """mic.read() returns (all audio since the last read, time its end arrived)."""
        voiced = VoiceDetector()
        pending = np.zeros(0, np.float32)
        preroll = np.zeros(0, np.float32)
        speaking = flushed = False
        onset_run = 0
        while True:
            pcm, t_end = await self.mic.read()
            pending = np.concatenate([pending, pcm])
            n = len(pending) // WINDOW * WINDOW
            chunk, pending = pending[:n], pending[n:]
            if not n:
                continue
            t_chunk = t_end - (n + len(pending)) / RATE
            onset = False
            for i in range(0, n, WINDOW):
                if voiced(chunk[i:i + WINDOW]):
                    onset_run += 1
                    if onset_run >= 2 or (speaking and not flushed):   # ignore single clicks
                        onset = onset or not speaking or flushed
                        previous, self.last_voice = self.last_voice, t_chunk + (i + WINDOW) / RATE
                        if onset and not speaking:
                            new = previous == 0 or self.last_voice - previous > self.gap
                            if new:
                                self.stt.reset()
                            self.agent.on_speech_start(new_request=new)
                            chunk = np.concatenate([preroll, chunk]) if i < n else chunk
                            speaking = True
                            break
                        speaking, flushed = True, False
                else:
                    onset_run = 0
            if not speaking:
                preroll = np.concatenate([preroll, chunk])[-int(RATE * 0.4):]
                continue                       # silence costs neither CPU nor inference
            text = await asyncio.to_thread(self.stt.feed, chunk)
            silence = t_end - self.last_voice
            if silence >= self.pause and not flushed:
                text = await asyncio.to_thread(self.stt.flush)
                flushed = True
                self.agent.on_words(text)
                self.agent.on_pause()
            elif not flushed:
                self.agent.on_words(text)
            if flushed and now() - self.last_voice >= self.settle and silence >= self.pause:
                self.agent.on_settled()
                speaking = flushed = False
                preroll = np.zeros(0, np.float32)

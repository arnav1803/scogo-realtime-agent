"""Screen and microphone over one WebRTC connection; telemetry back over a data channel."""
import asyncio
import json
from pathlib import Path

import av
import numpy as np
from aiohttp import web
from aiortc import MediaStreamError, RTCPeerConnection, RTCSessionDescription, rtcrtpreceiver

from .clock import now

WEB = Path(__file__).resolve().parent.parent / "web"


class _FlooredEstimator(rtcrtpreceiver.RemoteBitrateEstimator):
    """aiortc estimates bandwidth from recent traffic. A still screen sends next to nothing,
    so the estimate collapses to ~150 kbps and the next real change then takes 300-500 ms
    to trickle out. The browser is on this machine, so never report less than this."""

    FLOOR = 20_000_000

    def add(self, *args, **kwargs):
        estimate = super().add(*args, **kwargs)
        return estimate and (max(estimate[0], self.FLOOR), estimate[1])


rtcrtpreceiver.RemoteBitrateEstimator = _FlooredEstimator


class ScreenTrack:
    """Always drains the track, converts only the newest frame. aiortc's own queue is
    unbounded, so a consumer that reads at its own pace would drift ever further behind."""

    def __init__(self):
        self.received = 0
        self._newest = None
        self._ready = asyncio.Event()

    async def pump(self, track):
        while True:
            self._newest = (await track.recv(), now())
            self.received += 1
            self._ready.set()

    async def frames(self):
        while True:
            await self._ready.wait()
            self._ready.clear()
            frame, t = self._newest
            yield await asyncio.to_thread(frame.to_ndarray, format="bgr24"), t


class MicTrack:
    """read() returns everything heard since the last call, as 16 kHz mono float."""

    def __init__(self):
        self._chunks, self._t_end = [], 0.0
        self._ready = asyncio.Event()

    async def pump(self, track):
        resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
        while True:
            frame = await track.recv()
            for out in resampler.resample(frame):
                self._chunks.append(out.to_ndarray().reshape(-1))
            self._t_end = now()
            self._ready.set()

    async def read(self):
        await self._ready.wait()
        self._ready.clear()
        chunks, self._chunks = self._chunks, []
        return np.concatenate(chunks) if chunks else np.zeros(0, np.float32), self._t_end


class Server:
    """Serves the client page and runs one agent per connection."""

    def __init__(self, make_agent, host="127.0.0.1", port=8090):
        self.make_agent, self.host, self.port = make_agent, host, port
        self.agent = None
        self.connected = asyncio.Event()
        self._peer = self._task = None

    async def start(self):
        app = web.Application()
        app.router.add_get("/", lambda r: web.FileResponse(WEB / "client.html"))
        app.router.add_get("/helpdesk", lambda r: web.FileResponse(WEB / "helpdesk.html"))
        app.router.add_post("/offer", self._offer)
        self._runner = web.AppRunner(app, access_log=None)
        await self._runner.setup()
        await web.TCPSite(self._runner, self.host, self.port).start()

    async def stop(self):
        await self._hang_up()
        await self._runner.cleanup()

    async def _hang_up(self):
        self.connected.clear()
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
        if self._peer:
            await self._peer.close()
        self._task = self._peer = None

    async def _offer(self, request):
        # The page can drive this computer, so only accept it from our own origin.
        if request.headers.get("Origin") not in (f"http://{h}:{self.port}" for h in (self.host, "localhost")):
            raise web.HTTPForbidden()
        offer = await request.json()
        await self._hang_up()
        peer = self._peer = RTCPeerConnection()
        screen, mic, pumps = ScreenTrack(), MicTrack(), []
        agent = self.agent = self.make_agent(screen, mic)

        @peer.on("track")
        def on_track(track):
            pumps.append((screen if track.kind == "video" else mic).pump(track))

        @peer.on("datachannel")
        def on_channel(channel):
            def send(event):
                if channel.readyState == "open":
                    channel.send(json.dumps(event))
            agent.trace.listeners.append(send)

            @channel.on("message")
            def on_message(text):
                agent.say(text)

        await peer.setRemoteDescription(RTCSessionDescription(offer["sdp"], offer["type"]))
        await peer.setLocalDescription(await peer.createAnswer())
        self._task = asyncio.create_task(self._session(agent, pumps))
        self.connected.set()
        return web.json_response({"sdp": peer.localDescription.sdp, "type": peer.localDescription.type})

    async def _session(self, agent, pumps):
        tasks = [asyncio.create_task(c) for c in (agent.run(), *pumps)]
        try:
            await asyncio.gather(*tasks)
        except MediaStreamError:
            print("Screen sharing stopped.")
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

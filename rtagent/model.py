"""Streaming client for any OpenAI-compatible vision endpoint (llama.cpp, or a cloud API)."""
import json
import os

import httpx

# The model names its target before giving coordinates. That costs ~5 tokens (~80 ms) and
# is what makes a small model reliable: it commits to *what* before working out *where*.
SYSTEM = """You control a computer for a user who is speaking. You get a screenshot and the transcript of their speech.
Reply only with commands, one per line:
click NAME @ X Y
type TEXT
key NAME
scroll up
scroll down
look
wait
done
NAME is the visible text of the target. X and Y are its centre, from 0 to 1000 across the width and height of the screenshot. key NAME is one of Enter, Escape, Tab, Backspace.
Rules:
- Give every command the request needs, then end with done.
- Only if the request has a later step whose target is not on screen yet, end with look instead. You will then get a new screenshot.
- To search or fill in a field, always click the field first, then type.
- People correct themselves while speaking. Whatever comes before "no", "no wait", "sorry" or "I mean" is cancelled: do only what comes after.
- For a button inside a row, NAME is the button and the row, and Y is the height of that row.
- Never repeat a command listed under "Already done".
- If the request is unfinished or nothing on screen matches it, reply only: wait

Examples (for other screens):
Request: search for shoes
click Search box @ 420 80
type shoes
done
Request: Open the blue folder. No wait. The red one
click Red folder @ 310 655
done
Request: show the maps, no, show photos
click Photos @ 130 92
done
Request: delete the March invoice
click Delete, March invoice @ 905 512
done
Request: open settings and turn on dark mode
click Settings @ 940 40
look
Request: click on the
wait"""


def prompt(text, history):
    """Goes after the image, so new words never invalidate the cached image tokens."""
    done = "; ".join(map(str, history)) or "nothing"
    return f"Already done: {done}\nRequest: {text}"


class Model:
    def __init__(self, base_url="http://127.0.0.1:8091/v1", name="local", api_key=None, *,
                 width=960, keep_alive=True, cache=True):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.name, self.width = name, width
        self.keep_alive, self.cache = keep_alive, cache
        self.local = "127.0.0.1" in base_url or "localhost" in base_url
        key = api_key or os.environ.get("MODEL_API_KEY")
        self._headers = {"Authorization": f"Bearer {key}"} if key else {}
        self._client = self._new_client() if keep_alive else None

    def _new_client(self):
        return httpx.AsyncClient(headers=self._headers, timeout=60)

    def _body(self, frame, text, **extra):
        body = {
            "model": self.name, "temperature": 0, "max_tokens": 120,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": frame.data_url(self.width)}},
                    {"type": "text", "text": text}]}],
            **extra}
        if self.local:
            body["cache_prompt"] = self.cache
        return body

    async def stream(self, frame, text, usage: dict):
        """Yield text as it is generated. Closing the generator cancels the generation."""
        client = self._client or self._new_client()
        body = self._body(frame, text, stream=True, stream_options={"include_usage": True})
        try:
            async with client.stream("POST", self.url, json=body) as r:
                if r.status_code != 200:
                    raise RuntimeError(f"model returned {r.status_code}: {(await r.aread())[:300]!r}")
                async for line in r.aiter_lines():
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    msg = json.loads(line[6:])
                    if msg.get("usage"):
                        usage.update(msg["usage"])
                    if msg.get("timings"):
                        usage["timings"] = msg["timings"]
                    for choice in msg.get("choices", []):
                        if delta := choice["delta"].get("content"):
                            yield delta
        finally:
            if client is not self._client:
                await client.aclose()

    async def complete(self, frame, text, usage: dict) -> str:
        client = self._client or self._new_client()
        try:
            r = await client.post(self.url, json=self._body(frame, text))
            r.raise_for_status()
            msg = r.json()
            usage.update(msg.get("usage") or {}, timings=msg.get("timings"))
            return msg["choices"][0]["message"]["content"]
        finally:
            if client is not self._client:
                await client.aclose()

    async def warm(self, frame, usage: dict):
        """Put the screenshot in the server's prompt cache while the user is still talking."""
        r = await self._client.post(self.url, json=self._body(frame, prompt("", []), max_tokens=1))
        r.raise_for_status()
        usage.update(r.json().get("usage") or {}, timings=r.json().get("timings"))

    async def aclose(self):
        if self._client:
            await self._client.aclose()

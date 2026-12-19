"""What does it cost to just watch? 30 FPS of constant screen motion, nobody speaking.

Compares this agent with two always-on loops that send the screen to the model as fast as
it will take it: one reading frames in order from a queue, one always taking the newest.
"""
import argparse
import asyncio
import json
import sys
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run
from rtagent.clock import now
from rtagent.ears import STT
from rtagent.model import Model, prompt
from rtagent.state import Frame

MOTION = """() => { const d = document.createElement('div'); let i = 0;
  d.style = 'position:fixed;right:40px;bottom:40px;width:340px;height:120px;border-radius:8px';
  document.body.append(d);
  (function f() { d.style.background = `hsl(${i++ * 7 % 360} 60% 60%)`; requestAnimationFrame(f); })(); }"""


async def main(args):
    result = {"seconds": args.seconds, "power": run.power()}
    async with run.Rig(STT(), args.url) as rig:
        await rig.desk.evaluate(MOTION)
        await rig.connect("concurrent")
        agent, screen = rig.agent, rig.agent.screen

        got, t = rig.track.received, now()
        await asyncio.sleep(args.seconds)
        counts = agent.trace.counts
        result["this agent"] = {"fps_in": (rig.track.received - got) / (now() - t), "keyframes": screen.keyframes,
                                "calls": counts["infer_start"] + counts["warm_start"], "input_tokens": 0}

        for name in ("always on, frames queued", "always on, newest frame"):
            model, queue, calls, tokens, ages = Model(args.url), deque(), 0, 0, []
            push = screen.push
            screen.push = lambda img, t: (push(img, t), queue.append((img, t)))[0]
            start = now()
            while now() < start + args.seconds:
                if not queue:
                    await asyncio.sleep(0.005)
                    continue
                img, t = queue.popleft()
                if name.endswith("newest frame"):
                    img, t = queue.pop() if queue else (img, t)
                    queue.clear()
                ages.append(now() - t)
                usage = {}
                await model.complete(Frame(img, t, 0), prompt("", []), usage)
                calls, tokens = calls + 1, tokens + usage["prompt_tokens"]
            screen.push = push
            await model.aclose()
            result[name] = {"calls": calls, "input_tokens": tokens, "calls_per_s": calls / (now() - start),
                            "frame_age_first_s": ages[0], "frame_age_last_s": ages[-1]}
    print(json.dumps(result, indent=1))
    Path(args.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--url", default="http://127.0.0.1:8091/v1")
    ap.add_argument("--out", default=str(run.ROOT / "bench/idle.json"))
    asyncio.run(main(ap.parse_args()))

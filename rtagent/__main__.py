"""python -m rtagent --sandbox    safe demo: the agent controls a helpdesk page it opens itself
python -m rtagent --desktop    the agent controls your real mouse and keyboard
"""
import argparse
import asyncio

from .agent import Agent
from .ears import STT, Ears
from .hands import BrowserHands, DesktopHands
from .model import Model
from .sequential import SequentialAgent
from .webrtc import Server


async def main(args):
    model = Model(args.model_url, args.model, width=args.width)
    if args.sequential:
        model = Model(args.model_url, args.model, width=args.width, keep_alive=False, cache=False)
    stt = STT()
    hands = DesktopHands() if args.desktop else None
    kind = SequentialAgent if args.sequential else Agent

    def make_agent(screen, mic):
        agent = kind(screen, model, hands, Ears(mic, stt))
        agent.trace.listeners.append(show)
        return agent

    server = Server(make_agent, port=args.port)
    await server.start()
    url = f"http://127.0.0.1:{args.port}/"
    if args.desktop:
        print(f"Open {url} in your browser, press Start and share your ENTIRE screen.\n"
              "The agent will move your real mouse. Ctrl+C here stops it.")
        await asyncio.Event().wait()
    from playwright.async_api import async_playwright
    async with async_playwright() as p:
        browser = await p.chromium.launch(channel=args.channel, headless=False, args=[
            "--auto-select-tab-capture-source-by-title=Service Desk", "--window-size=1300,860"])
        desk = await (await browser.new_context(viewport={"width": 1280, "height": 720})).new_page()
        await desk.goto(url + "helpdesk")
        hands = BrowserHands(desk)
        panel = await (await browser.new_context(
            viewport={"width": 460, "height": 720}, permissions=["microphone"])).new_page()
        await panel.goto(url)
        print("Press Start in the small window, then speak. Close the browser to quit.")
        closed = asyncio.Event()
        browser.on("disconnected", lambda _: closed.set())
        desk.on("close", lambda _: closed.set())
        await closed.wait()
    await server.stop()


def show(event):
    kind = event["kind"]
    if kind in ("settled", "executed", "moved", "dropped", "error", "gave_up", "waiting"):
        detail = {k: v for k, v in event.items() if k not in ("t", "kind", "epoch")}
        print(f"{kind:9}", "  ".join(f"{k}={v}" for k, v in detail.items()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument("--sandbox", action="store_true")
    where.add_argument("--desktop", action="store_true")
    ap.add_argument("--sequential", action="store_true", help="run the baseline loop instead, for comparison")
    ap.add_argument("--model-url", default="http://127.0.0.1:8091/v1", help="any OpenAI-compatible endpoint")
    ap.add_argument("--model", default="local", help="model name sent to the endpoint")
    ap.add_argument("--width", type=int, default=960, help="screenshot width sent to the model")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--channel", default="chrome", help="browser for --sandbox: chrome, msedge or chromium")
    try:
        asyncio.run(main(ap.parse_args()))
    except KeyboardInterrupt:
        pass

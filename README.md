# Realtime computer-use agent

You speak, it watches your screen, and it acts about half a second after your last word. Everything runs locally on an 8 GB laptop GPU.

Most computer-use agents loop: screenshot, wait for the model, act, repeat. This one runs four loops at once (observe, listen, infer, execute), so most of the waiting overlaps with you talking.

| | Last word to first action (median) | Under 1 s | Correct |
|---|---|---|---|
| Sequential loop | 1,645 ms | 0 of 20 | 25 of 40 |
| **This agent** | **570 ms** | **27 of 29** | **34 of 40** |

Same model, prompt, speech recogniser and machine in both rows. How it was measured, what helped most and what it costs: **[FINDINGS.md](FINDINGS.md)**.

## Run it

You need Windows, Python 3.12, Google Chrome, a GPU with about 5 GB free, and [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) (`llama-server` on your PATH, in `~/llama.cpp`, or pointed to by `LLAMA_SERVER`).

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python scripts\download_models.py
```

Start the model and leave it running:

```powershell
.venv\Scripts\python scripts\serve_model.py
```

In a second terminal, start the demo:

```powershell
.venv\Scripts\python -m rtagent --sandbox
```

Two windows open: a helpdesk app, and a small panel. Press **Start** in the panel and talk:

- "Open the ticket about the VPN"
- "Show only the high priority tickets"
- "Open the printer ticket, no wait, the laptop one"

The panel shows what it heard, what it did, and the time from your last word to the first action. You can also type instructions there. Add `--sequential` to feel the old loop on the same setup.

### On your real desktop

```powershell
.venv\Scripts\python -m rtagent --desktop
```

Open the address it prints, press Start, and share your **entire** primary screen. The agent then moves your real mouse and keyboard, with no confirmation step. Ctrl+C in the terminal stops it. Use the sandbox first.

### With a cloud model

Any OpenAI-compatible vision endpoint works if it returns coordinates on a 0-1000 scale. Set `MODEL_API_KEY`, then pass `--model-url https://.../v1 --model name`. Only the local setup has been tested.

## How it works

```
 browser                          agent (one asyncio process)
┌────────────┐  WebRTC   ┌─────────────────────────────────────────────┐
│ screen 30fps├─────────►│ observe ──► [ newest frame ]──┐              │
│ microphone ├──────────►│ listen  ──► [ intent, epoch ]─┤              │   stream
│            │           │                               ├─► infer ◄────┼──────────► model
│ status     │◄──────────┤                               │     │        │
└────────────┘ data chan │   hands ◄── execute ◄─────[ actions ]        │
                         └─────────────────────────────────────────────┘
```

| File | What it does |
|---|---|
| `rtagent/agent.py` | The concurrent loops and how they cancel each other |
| `rtagent/state.py` | One-slot newest frame, change detection, versioned intent |
| `rtagent/ears.py` | Streaming speech, pause and end-of-request timing |
| `rtagent/guard.py` | Is the click target still there? Follow it if it moved |
| `rtagent/commands.py` | One-command-per-line language and its streaming parser |
| `rtagent/model.py` | Prompt and streaming client |
| `rtagent/webrtc.py` | Receives the screen and microphone |
| `rtagent/sequential.py` | The baseline loop |

## Test and benchmark

```powershell
.venv\Scripts\python -m pytest
.venv\Scripts\python bench\run.py
```

The tests need no GPU. The benchmark needs the model server, takes about 40 minutes and writes `bench/results.json`. For a quick look, use `bench\run.py --modes concurrent sequential --repeats 1`. `bench\accuracy.py` scores clicks, and `bench\idle.py` measures the cost of just watching. Plug the laptop in first: on battery everything is slower.

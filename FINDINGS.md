# Findings

With the same model, running perception, inference and execution concurrently cut the median time from the user's last word to the first action from **1,645 ms to 570 ms**, 2.9x faster. 27 of the 29 correct first actions landed in under a second. The sequential loop never managed it.

| | Sequential | Concurrent |
|---|---|---|
| Median, last word to first action | 1,645 ms | **570 ms** |
| 90th percentile | 1,796 ms | **604 ms** |
| First actions under 1 s | 0 of 20 | **27 of 29** |
| Requests done correctly | 25 of 40 | **34 of 40** |
| Model calls per request | 1.5 | 3.0 |

Latency covers correct runs only. The weakest result is multi-step requests, which failed every time in both designs (see [What doesn't work](#what-doesnt-work)).

## How it was measured

- **Setup:** RTX 4060 Laptop (8 GB), Core Ultra 7 155H, Windows 11, on mains power. Qwen3-VL-4B (Q4) on llama.cpp, with Kroko streaming speech recognition on the CPU.
- **Input:** synthesised speech is played into the WebRTC audio track, so it takes the same network and recognition path as a microphone.
- **Clock:** starts when the last audible sample is sent and stops when the *web page* receives the click. The agent doesn't time itself. The page and Python clocks agree to within 1 ms.
- **Runs:** 8 tasks x 5 rounds x 8 configurations = 320 trials, in random order, with the tickets reshuffled each time so no screenshot is already cached.
- **Fairness:** both agents share the same model, prompt, image size, speech recogniser, end-of-speech rule and executor. The baseline also gets its screenshot free from the video stream.

Raw data is in `bench/results.json`. `python bench/report.py` rebuilds the tables.

## Architecture

Four loops share three small pieces of state: the newest frame, the current intent, and a queue of actions.

| Milliseconds after the last word | What happens |
|---|---|
| before 0 | Speech starts: the screenshot goes to the model, so it's cached before it's needed |
| ~310 | A 140 ms pause is confirmed, the recogniser is flushed, and inference starts on a guess that the user has finished |
| ~360 | First token |
| ~420 | 320 ms of silence: the request counts as finished and actions may run |
| ~550 | First complete command arrives and runs at once |

### The four hard parts

**Back pressure.** There is no frame queue, only one slot holding the newest frame. With 30 FPS coming in and the model managing 1.7 frames a second, a loop that queued frames was looking at a screen **18.7 s old** after 20 seconds. Taking the newest kept that at 0.02 s.

**The screen changing mid-answer.** Before each click, the row around the target is compared with the newest frame. If it moved, the click follows it. If it's gone or ambiguous, the click is dropped and the model looks again. In the test, a new ticket pushed every row down 80 ms after inference began: **5 of 5 correct with the check, 0 of 5 without it**. Three runs followed the row (~600 ms) and two looked again (~1,250 ms).

**Changing your mind mid-sentence.** Every change of wording gets a new version number. That cancels the running generation and clears queued actions. Speaking again also freezes anything not yet executed. "Open the printer ticket, no wait, the laptop one" opened only the laptop ticket in 4 of 5 runs, against 0 of 5 for the baseline, which had already opened the printer ticket.

**Watching without paying.** The model runs only when there is a request. During 20 seconds of constant on-screen motion with nobody speaking, this agent made **0 calls**. An always-on loop used 32,305 input tokens, about 5.8 million an hour.

## What helped most

Each technique was switched off on its own:

| Configuration | Median | Cost of removing it | Correct |
|---|---|---|---|
| Everything on | 570 ms | | 34/40 |
| No cache warm-up while speaking | 1,124 ms | **+554 ms** | 35/40 |
| No warm-up and no prompt cache | 1,220 ms | +650 ms | 34/40 |
| No early inference at the first pause | 678 ms | +108 ms | 34/40 |
| No streaming of commands | 598 ms | +28 ms | 35/40 |
| No target check | 560 ms | -10 ms | **29/40** |
| *Sequential, with cache and a kept-open connection* | 1,336 ms | | 25/40 |

1. **Warming the cache while the user talks** is about half the gain. Reading a screenshot is the slowest step, and speech gives a free second or more to do it in. This only works because the image comes *before* the words in the prompt, so new words don't invalidate it.
2. **Starting inference before being sure the user has finished** hides most of the thinking inside the silence we have to wait through anyway.
3. **Streaming commands** helped little here because replies are about 12 tokens. It should matter more with longer plans.
4. **The target check** costs about 10 ms and buys correctness, not speed.

### Less obvious lessons

- **Naming the target before its coordinates** made a 4B model usable. With `click 120 138` it often hit the neighbouring button. With `click High @ 177 140` the coordinates were nearly always right, for ~50 ms more.
- **The video link was a hidden 200-450 ms.** The receiver estimated bandwidth from recent traffic, and a still screen sends almost none, so each sudden change trickled out slowly. A floor on that estimate cut the delay from 270-500 ms to about 55 ms.
- **The recogniser holds back its last word** until more audio arrives. Feeding it silence at the first pause releases the word immediately.

## Trade-offs

- **More calls for less latency.** 3.0 calls per request instead of 1.5. Locally that's free. On a paid API most of the extra input would be cached, but not free.
- **Quick or patient.** 320 ms of silence ends a request. Someone who pauses longer mid-sentence sees the agent act on the first half, then correct itself. Raising `settle_ms` trades speed for patience.
- **Small local model.** The 4B got 22 of 24 tuning requests and **13 of 16 unseen ones** right. The 2B answered ~100 ms sooner but got only 6 of 16 unseen ones.
- **Cautious clicks.** The check sometimes drops a click that would have been fine, costing one more look (~650 ms).

## What doesn't work

- **Multi-step requests: 0 of 40, in every configuration.** For "open the email server ticket and then escalate it", the model opens the ticket and declares itself done. A clearer prompt fixed this, but broke self-correction and once clicked Resolve unasked, so it was not kept. Next to try: a larger model, or having the loop check for unfinished steps.
- **Blind spot of about 55 ms.** A change on screen in the last instant before a click can't be seen yet.
- **No confirmation for risky actions.** The agent will click Delete if it believes you asked.

## Limits of this evidence

- One app built for the test, eight requests, five rounds each, on one laptop.
- Clear synthetic voices and no background noise. Real accents and rooms will do worse. The voice detector is a simple loudness threshold.
- Desktop mode starts, and its input events are unit-tested, but it has not been used to drive a real desktop.
- Cloud models are supported in code and untested. Network time would add to every figure here.

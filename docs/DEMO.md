# Demo recording: about 90 seconds

**Before recording:** plug in, start `scripts\serve_model.py`, run `python -m rtagent --sandbox`, put the two windows side by side, press Start, and say one throwaway command. Keep the panel's millisecond counter in shot. Record with sound (Win+Alt+R, or OBS).

| Time | Say | What to point out |
|---|---|---|
| 0:00 | *(to the viewer)* "Most computer-use agents take a screenshot, wait for the model, then act. This one sees, listens, thinks and acts at the same time." | Both windows visible |
| 0:12 | "Open the ticket about the VPN" | The counter: time from your last word to the click |
| 0:22 | "Show only the high priority tickets" … "Show all tickets" | Words appear while you are still speaking |
| 0:35 | "Open the printer ticket, no wait, the laptop one" *(in one breath)* | Only the laptop ticket opens. The panel says "dropped the old plan" |
| 0:48 | *(to the viewer)* "And if the screen changes while it's thinking?" Type `setTimeout(desk.arrive, 2500)` in the helpdesk page's DevTools console, press Enter, then say "Open the email server ticket" | A new ticket pushes every row down. The click still lands on the right one |
| 1:05 | "Search for laptop" | Clicks the field, then types |
| 1:15 | Stop and restart with `--sequential`, then "Open the ticket about the VPN" | Same model, same machine: compare the counter |
| 1:28 | *(to the viewer)* "Same model. The difference is the loop." | End on the results table |

**If something goes wrong on camera:** pausing for more than a third of a second ends a request, so say corrections in one breath. Multi-step requests ("open it and then escalate it") are the least reliable, so leave them out.

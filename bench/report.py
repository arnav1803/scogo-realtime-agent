"""Tables for FINDINGS.md from bench/results.json: python bench/report.py"""
import json
from collections import Counter
from pathlib import Path

from run import MODES, TASKS, pct

data = json.loads((Path(__file__).parent / "results.json").read_text())
trials = data["trials"]
print(data["meta"])
print("\n| Mode | Correct | p50 | p90 | Under 1 s |\n|---|---|---|---|---|")
for mode in MODES:
    ts = [t for t in trials if t["mode"] == mode]
    ms = [t["first_ms"] for t in ts if t["ok"] and t["task"] != "late_correct"]
    print(f"| {mode} | {sum(t['ok'] for t in ts)}/{len(ts)} | {pct(ms, .5):.0f} ms | {pct(ms, .9):.0f} ms | "
          f"{sum(m < 1000 for m in ms)}/{len(ms)} |")
print("\n| Task | " + " | ".join(MODES) + " |\n|---" * 1 + "|---" * len(MODES) + "|")
for task in TASKS:
    cells = []
    for mode in MODES:
        ts = [t for t in trials if t["mode"] == mode and t["task"] == task]
        ms = [t["last_ms"] for t in ts if t["ok"]]
        cells.append(f"{sum(t['ok'] for t in ts)}/{len(ts)}" + (f", {pct(ms, .5):.0f}" if ms else ""))
    print(f"| {task} | " + " | ".join(cells) + " |")
print("\nWhere the time goes in the concurrent mode, ms after speech ended (medians):")
full = [t for t in trials if t["mode"] == "concurrent" and t["ok"] and t["task"] in ("open", "filter", "assign", "search")]
for kind in ("infer_start", "settled", "first_token", "command", "executed"):
    at = [next((e[0] for e in reversed(t["timeline"]) if e[1] == kind), None) if kind in ("infer_start", "settled", "first_token")
          else next((e[0] for e in t["timeline"] if e[1] == kind and e[0] > 0), None) for t in full]
    print(f"  {kind:12} {pct([a for a in at if a is not None], .5):.0f}")
print("\nFailures:")
for (mode, task, got), n in sorted(Counter((t["mode"], t["task"], str(t["got"])) for t in trials if not t["ok"]).items()):
    print(f"  {n}x {mode:17} {task:13} {got}")
print("heard wrong:", Counter((t["task"], t["heard"]) for t in trials))

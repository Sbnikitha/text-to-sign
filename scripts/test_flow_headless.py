"""Headless smoke test of the flow UI backend (no browser)."""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pipeline_flow_app as app  # noqa: E402

sentences = sys.argv[1:] or ["My name is Nikitha", "Where is the library?"]
for s in sentences:
    t0 = time.time()
    out = app.reset_flow(s)
    step, sent, trail = out[0], out[1], out[-1]
    for _ in range(4):
        out = app.run_next(step, sent, 96, trail)
        step, trail = out[0], out[-1]
        print(f"  step {step} ok  {time.time() - t0:.1f}s")
    vids = out[6:10]
    print(s, "->", [Path(str(v)).name if v else None for v in vids])
    print("  gloss html:", out[5][:200].replace("\n", " "))
    print("  asl html chars:", len(out[10]), "| has FS grid:", "fs-grid" in out[10])

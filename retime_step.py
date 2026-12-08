"""Re-times a recorded teaching step from its capture's headset log, writing a unix time column"""

import argparse
import json
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import postprocess as pp                 # noqa: E402


def retime(tutorial, step, capture, write=False, say=print):
    with open(os.path.join(tutorial, "tutorial.json"), encoding="utf-8") as f:
        tut = json.load(f)
    s = tut["steps"][step - 1]
    path = os.path.join(tutorial, s["framesFile"])
    manifest = pp.read_manifest(capture)
    if s.get("take") and manifest.get("recorded", {}).get("id") not in (None, s["take"]):
        raise ValueError(f"The capture is take {manifest['recorded']['id']}; the step's take is {s['take']}.")
    header, rows, t, J = pp.read_step_csv(path)
    if pp.UNIX_COLUMN in header:
        say(f"{path} already has its rows' real times.")
        return None
    start = float(s.get("kept_from_unix") or s.get("started_unix") or manifest["step"]["start"])
    real, clock = pp.row_times(header, rows, t, start, pp.head_stream(capture, manifest))
    say(f"{os.path.basename(path)}: {len(rows)} rows, {clock}")
    if clock["method"] != "headset":
        say("Not re-timed: the headset log can't tell the rows' real times (nothing written).")
        return clock
    if write:
        keep = path + time.strftime(".before_retime_%Y%m%d_%H%M")
        shutil.copy2(path, keep)
        out = [list(r) + [f"{u:.4f}"] for r, u in zip(rows, real)]
        pp.write_step_csv(path, header + [pp.UNIX_COLUMN], out)
        say(f"written; the step as it was is kept as {os.path.basename(keep)}")
    return clock


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tutorial")
    ap.add_argument("step", type=int)
    ap.add_argument("capture")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    retime(a.tutorial, a.step, a.capture, a.write)

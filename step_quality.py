"""How good a recorded teaching step's motion is"""

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import postprocess as pp                 # noqa: E402


def to_room(J, manifest):
    R, t = np.array(manifest["room_to_kinect"]["R"], float), np.array(manifest["room_to_kinect"]["t"], float)
    return (J - t) @ R


def head_log(capture, manifest):
    import csv
    with open(os.path.join(capture, manifest["head"]), encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if str(r.get("worn", "1")).lower() in ("1", "true")]
    return np.array([float(r["t"]) for r in rows]), np.array([[float(r["x"]), float(r["y"]), float(r["z"])] for r in rows])


def head_error(times, head, ht, H):
    best = None
    for lag in np.arange(-0.2, 1.0, 0.01):
        Hs = np.stack([np.interp(times - lag, ht, H[:, k], left=np.nan, right=np.nan) for k in range(3)], 1)
        e = head - Hs
        ok = np.isfinite(e).all(1)
        if ok.sum() < 20:
            continue
        e = e[ok] - np.median(e[ok], 0)
        d = np.linalg.norm(e, axis=1)
        if best is None or np.median(d) < best[0]:
            best = (float(np.median(d)), float(np.percentile(d, 95)), lag)
    return (round(best[0] * 100, 1), round(best[1] * 100, 1), round(best[2] * 1000)) if best else (None, None, None)


def jitter(times, J):
    out = np.empty_like(J)
    for i, ti in enumerate(times):
        m = np.abs(times - ti) <= 0.15
        out[i] = J[m].mean(0)
    return round(float(np.percentile(np.linalg.norm(J - out, axis=2), 95)) * 100, 2)


def measure(tutorial, step, capture, refined=None):
    with open(os.path.join(tutorial, "tutorial.json"), encoding="utf-8") as f:
        s = json.load(f)["steps"][step - 1]
    manifest = pp.read_manifest(capture)
    header, rows, t, J = pp.read_step_csv(os.path.join(tutorial, s["framesFile"]))
    start = float(s.get("kept_from_unix") or s.get("started_unix") or manifest["step"]["start"])
    real, clock = pp.row_times(header, rows, t, start, pp.head_stream(capture, manifest))
    ht, H = head_log(capture, manifest)
    out = {"step": s.get("title", ""), "take": s.get("take", ""), "rows": len(rows), "row_clock": clock}
    new = np.r_[True, np.any(np.abs(np.diff(J, axis=0)) > 1e-6, axis=(1, 2))]
    tn = real[new]
    gaps = np.diff(tn) if len(tn) > 1 else np.zeros(1)
    live = to_room(J, manifest)
    hm, hp, lag = head_error(real, live[:, 3], ht, H)
    out["live"] = {"head_median_cm": hm, "head_p95_cm": hp, "delay_ms": lag, "jitter_p95_cm": jitter(real, live),
                   "new_bodies_per_s": round(float(new.sum() / max(real[-1] - real[0], 1e-6)), 1),
                   "holds_over_0_3s": int(np.sum(gaps >= 0.3)), "longest_hold_s": round(float(gaps.max()), 2)}
    for label, path in (refined or {}).items():
        _, _, _, JR = pp.read_step_csv(path)
        R = to_room(JR, manifest)
        hm, hp, lag = head_error(real, R[:, 3], ht, H)
        out[label] = {"head_median_cm": hm, "head_p95_cm": hp, "delay_ms": lag, "jitter_p95_cm": jitter(real, R)}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tutorial")
    ap.add_argument("step", type=int)
    ap.add_argument("capture")
    ap.add_argument("refined", nargs="*", help="label=path of a refined step CSV")
    ap.add_argument("--json")
    a = ap.parse_args()
    res = measure(a.tutorial, a.step, a.capture, dict(x.split("=", 1) for x in a.refined))
    print(json.dumps(res, indent=1))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)

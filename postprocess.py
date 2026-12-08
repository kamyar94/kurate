"""Offline processing of teaching steps"""

import csv
import json
import math
import os
import time

import numpy as np

FORMAT = "xre-capture-1"
FPS = 30.0
MIN_COVER = 0.5
# The floor board's room to RGB MoCap's Z-up world
ROOM_TO_ZUP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])

KINECT_JOINTS = ["SpineBase", "SpineMid", "Neck", "Head", "ShoulderLeft", "ElbowLeft", "WristLeft", "HandLeft",
                 "ShoulderRight", "ElbowRight", "WristRight", "HandRight", "HipLeft", "KneeLeft", "AnkleLeft", "FootLeft",
                 "HipRight", "KneeRight", "AnkleRight", "FootRight", "SpineShoulder", "HandTipLeft", "ThumbLeft",
                 "HandTipRight", "ThumbRight"]
TRACKED = 2


class CaptureError(ValueError):
    """Describes what is wrong with a capture, in words for the job's status"""


def read_manifest(folder):
    path = os.path.join(folder, "manifest.json")
    try:
        with open(path, encoding="utf-8") as f:
            m = json.load(f)
    except (OSError, ValueError) as e:
        raise CaptureError(f"The capture has no readable manifest.json ({e}).") from None
    if m.get("format") != FORMAT:
        raise CaptureError(f'The capture\'s manifest is not "{FORMAT}".')
    cams = m.get("cameras") or []
    usable = []
    for c in cams:
        need = ("name", "video", "times", "size", "focal_px", "R", "p")
        missing = [k for k in need if not c.get(k)]
        if missing:
            continue
        if not os.path.exists(os.path.join(folder, c["video"])) or not os.path.exists(os.path.join(folder, c["times"])):
            continue
        usable.append(c)
    if len(usable) < 2:
        raise CaptureError(f"The capture has {len(usable)} usable camera video(s); at least 2 are needed.")
    step = m.get("step") or {}
    if not isinstance(step.get("start"), (int, float)):
        raise CaptureError("The capture doesn't say when the step started (step.start, laptop clock).")
    m["cameras"] = usable
    return m


def read_times(path):
    """A camera's frame times"""
    with open(path, encoding="utf-8", newline="") as f:
        return np.array([float(r["t"]) for r in csv.DictReader(f)])


def align_plan(folder, manifest, fps=FPS):
    times = {c["name"]: read_times(os.path.join(folder, c["times"])) for c in manifest["cameras"]}
    for name, t in times.items():
        if len(t) < 2:
            raise CaptureError(f"{name} has fewer than 2 frames.")
    start = max(t[0] for t in times.values())
    end = min(t[-1] for t in times.values())
    if end - start < 4 / fps:
        raise CaptureError("The cameras' videos don't overlap in time.")
    plan = []
    for c in manifest["cameras"]:
        t = times[c["name"]]
        plan.append({"name": c["name"], "video": c["video"], "offset_s": round(float(start - t[0]), 4),
                     "fps_seen": round(float((len(t) - 1) / (t[-1] - t[0])), 2)})
    return {"start": float(start), "end": float(end), "frames": int(math.floor((end - start) * fps)) + 1, "cameras": plan}


def check_take(manifest, t, window, min_cover=MIN_COVER):
    """CaptureError when the videos can't be this step's"""
    if manifest.get("discarded"):
        raise CaptureError("These videos were discarded when the step was recorded again.")
    if len(t) < 2:
        return
    start = float(manifest["step"]["start"])
    a, b = start + float(t[0]), start + float(t[-1])
    overlap = max(0.0, min(b, window["end"]) - max(a, window["start"]))
    if overlap < min_cover * max(b - a, 1e-6):
        raise CaptureError("The videos found are from another take of this step.")


def clip_name(i):
    return f"camera_{i + 1:02d}"


def nearest_rotation(R):
    """The rotation nearest R"""
    U, _, Vt = np.linalg.svd(R)
    Q = U @ Vt
    if np.linalg.det(Q) < 0:
        U[:, -1] *= -1
        Q = U @ Vt
    return Q


def mamma_calibration(manifest, sizes=None):
    out = {"units": "metres", "extrinsics_convention": "world_to_camera", "cameras": {}}
    for i, c in enumerate(manifest["cameras"]):
        R_room = nearest_rotation(np.array(c["R"], float))
        p_room = np.array(c["p"], float)
        R_w = ROOM_TO_ZUP @ R_room                 # camera axes in the Z-up world
        p_w = ROOM_TO_ZUP @ p_room
        R_wc = R_w.T
        t = -R_wc @ p_w
        w0, h0 = c["size"]
        w, h = (sizes or {}).get(c["name"], (w0, h0))
        f = float(c["focal_px"]) * w / float(w0)
        out["cameras"][clip_name(i)] = {
            "intrinsic_matrix": [[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]],
            "extrinsics_matrix": [[float(R_wc[r, 0]), float(R_wc[r, 1]), float(R_wc[r, 2]), float(t[r])] for r in range(3)],
            "image_size": [int(w), int(h)], "distortion_coeffs": [0.0, 0.0, 0.0, 0.0]}
    return out


def read_bvh(path_or_text):
    """A BVH file"""
    text = path_or_text
    if "\n" not in path_or_text and os.path.exists(path_or_text):
        with open(path_or_text, encoding="utf-8") as f:
            text = f.read()
    tokens = text.split()
    i, joints, stack = 0, [], []
    while i < len(tokens) and tokens[i] != "MOTION":
        tok = tokens[i]
        if tok in ("ROOT", "JOINT"):
            joints.append({"name": tokens[i + 1], "parent": stack[-1] if stack else -1, "offset": None, "channels": []})
            i += 2
        elif tok == "End":                          # End Site
            depth = 0
            i += 2
            while True:
                if tokens[i] == "{":
                    depth += 1
                elif tokens[i] == "}":
                    depth -= 1
                    if depth == 0:
                        break
                i += 1
            i += 1
        elif tok == "{":
            stack.append(len(joints) - 1)
            i += 1
        elif tok == "}":
            stack.pop()
            i += 1
        elif tok == "OFFSET":
            joints[stack[-1]]["offset"] = [float(x) for x in tokens[i + 1:i + 4]]
            i += 4
        elif tok == "CHANNELS":
            n = int(tokens[i + 1])
            joints[stack[-1]]["channels"] = tokens[i + 2:i + 2 + n]
            i += 2 + n
        else:
            i += 1
    if i >= len(tokens):
        raise ValueError("no MOTION section")
    nframes = int(tokens[i + 2])
    frame_time = float(tokens[i + 5])
    values = np.array([float(x) for x in tokens[i + 6:]], float)
    width = sum(len(j["channels"]) for j in joints)
    if width == 0 or values.size != nframes * width:
        raise ValueError(f"the motion has {values.size} values for {nframes} frames of {width} channels")
    return {"joints": joints, "frames": values.reshape(nframes, width), "frame_time": frame_time}


def _axis_rotation(axis, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    if axis == "X":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "Y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def bvh_positions(bvh, scale=1.0):
    """Every joint's position in the BVH's world, F x J x 3, and the names"""
    joints, frames = bvh["joints"], bvh["frames"]
    F, J = frames.shape[0], len(joints)
    out = np.zeros((F, J, 3))
    for f in range(F):
        col = 0
        world_R, world_p = [None] * J, [None] * J
        for j, jt in enumerate(joints):
            R, pos = np.eye(3), np.array(jt["offset"] or [0.0, 0.0, 0.0], float)
            if jt["parent"] < 0 and any(ch.endswith("position") for ch in jt["channels"]):
                pos = np.zeros(3)
            for ch in jt["channels"]:
                v = frames[f, col]
                col += 1
                if ch.endswith("position"):
                    pos = pos + np.array([v if ch[0] == "X" else 0.0, v if ch[0] == "Y" else 0.0, v if ch[0] == "Z" else 0.0])
                else:
                    R = R @ _axis_rotation(ch[0], v)
            if jt["parent"] < 0:
                world_R[j], world_p[j] = R, pos
            else:
                pr, pp = world_R[jt["parent"]], world_p[jt["parent"]]
                world_R[j], world_p[j] = pr @ R, pp + pr @ pos
            out[f, j] = world_p[j]
    return out * scale, [j["name"] for j in joints]


# SMPL-X to the Kinect's 25 joints

def _norm(name):
    return "".join(ch for ch in name.lower() if ch.isalnum())


_CANDIDATES = {
    "pelvis": ["pelvis", "hips", "hip", "root"],
    "spine1": ["spine1", "spine"], "spine2": ["spine2", "spine1spine2", "chest"], "spine3": ["spine3", "upperchest", "spine2upper"],
    "neck": ["neck"], "head": ["head"],
    "lshoulder": ["leftshoulder", "lshoulder", "leftarm", "shoulderl"], "rshoulder": ["rightshoulder", "rshoulder", "rightarm", "shoulderr"],
    "lelbow": ["leftelbow", "lelbow", "leftforearm"], "relbow": ["rightelbow", "relbow", "rightforearm"],
    "lwrist": ["leftwrist", "lwrist", "lefthand"], "rwrist": ["rightwrist", "rwrist", "righthand"],
    "lhip": ["lefthip", "lhip", "leftupleg"], "rhip": ["righthip", "rhip", "rightupleg"],
    "lknee": ["leftknee", "lknee", "leftleg"], "rknee": ["rightknee", "rknee", "rightleg"],
    "lankle": ["leftankle", "lankle", "leftfoot"], "rankle": ["rightankle", "rankle", "rightfoot"],
    "lfoot": ["leftfoot", "lfoot", "lefttoebase", "lefttoe"], "rfoot": ["rightfoot", "rfoot", "righttoebase", "righttoe"],
    "lmiddle1": ["leftmiddle1", "lmiddle1", "lefthandmiddle1"], "rmiddle1": ["rightmiddle1", "rmiddle1", "righthandmiddle1"],
    "lmiddle3": ["leftmiddle3", "lmiddle3", "lefthandmiddle3"], "rmiddle3": ["rightmiddle3", "rmiddle3", "righthandmiddle3"],
    "lthumb3": ["leftthumb3", "lthumb3", "lefthandthumb3"], "rthumb3": ["rightthumb3", "rthumb3", "righthandthumb3"],
}
_KINECT_FROM = {
    "SpineBase": ["pelvis"], "SpineMid": ["spine2"], "Neck": ["neck"], "Head": ["head"],
    "ShoulderLeft": ["lshoulder"], "ElbowLeft": ["lelbow"], "WristLeft": ["lwrist"], "HandLeft": ["lmiddle1"],
    "ShoulderRight": ["rshoulder"], "ElbowRight": ["relbow"], "WristRight": ["rwrist"], "HandRight": ["rmiddle1"],
    "HipLeft": ["lhip"], "KneeLeft": ["lknee"], "AnkleLeft": ["lankle"], "FootLeft": ["lfoot"],
    "HipRight": ["rhip"], "KneeRight": ["rknee"], "AnkleRight": ["rankle"], "FootRight": ["rfoot"],
    "SpineShoulder": ["spine3", "neck"], "HandTipLeft": ["lmiddle3"], "ThumbLeft": ["lthumb3"],
    "HandTipRight": ["rmiddle3"], "ThumbRight": ["rthumb3"],
}
# Without the finger joints
_HAND_FALLBACK = {"HandLeft": ("lelbow", "lwrist", 0.08), "HandTipLeft": ("lelbow", "lwrist", 0.17),
                  "ThumbLeft": ("lelbow", "lwrist", 0.10), "HandRight": ("relbow", "rwrist", 0.08),
                  "HandTipRight": ("relbow", "rwrist", 0.17), "ThumbRight": ("relbow", "rwrist", 0.10)}


def _find(names):
    idx = {_norm(n): i for i, n in enumerate(names)}
    ankle_named = any(a in idx for a in ("leftankle", "lankle", "rightankle", "rankle"))
    over = {}
    if "leftupleg" in idx or "rightupleg" in idx:              # a Mixamo rig
        over.update(lshoulder=["leftarm"], rshoulder=["rightarm"])
        if "spine3" not in idx:
            over.update(spine1=["spine"], spine2=["spine1"], spine3=["spine2"])
    found = {}
    for part, cands in _CANDIDATES.items():
        for c in over.get(part, cands):
            if c not in idx:
                continue
            if part in ("lfoot", "rfoot") and c in ("leftfoot", "rightfoot") and not ankle_named:
                continue
            found[part] = idx[c]
            break
    return found


def kinect25(positions, names):
    """F x J x 3 joints to F x 25 x 3 Kinect joints"""
    found = _find(names)
    F = positions.shape[0]
    out = np.zeros((F, 25, 3))
    for k, kname in enumerate(KINECT_JOINTS):
        parts = _KINECT_FROM[kname]
        if all(p in found for p in parts):
            out[:, k] = np.mean([positions[:, found[p]] for p in parts], axis=0)
        elif kname in _HAND_FALLBACK:
            a, b, d = _HAND_FALLBACK[kname]
            if a not in found or b not in found:
                raise KeyError(f"no {a} or {b} for {kname}")
            pa, pb = positions[:, found[a]], positions[:, found[b]]
            along = (pb - pa) / np.maximum(np.linalg.norm(pb - pa, axis=1, keepdims=True), 1e-9)
            out[:, k] = pb + d * along
        elif kname in ("FootLeft", "FootRight"):
            ankle = "lankle" if kname == "FootLeft" else "rankle"
            if ankle not in found:
                raise KeyError(f"no {ankle} for {kname}")
            out[:, k] = positions[:, found[ankle]]
        else:
            raise KeyError(f"no {'/'.join(parts)} for {kname}")
    return out


# The avatar's joints as live makes them
HIP_WIDEN = 1.3
KNEE_AHEAD_MIN = 0.05
KNEE_MOVE_MAX = 0.08
KNEE_IN = 0.027


def avatar_joints(K):
    K = np.array(K, float, copy=True)
    hl, hr = K[..., 12, :].copy(), K[..., 16, :].copy()
    mid = 0.5 * (hl + hr)
    K[..., 12, :] = mid + HIP_WIDEN * (hl - mid)
    K[..., 16, :] = mid + HIP_WIDEN * (hr - mid)
    K[..., 0, :] = mid
    K[..., 20, :] = 0.5 * (K[..., 4, :] + K[..., 8, :])
    K[..., 1, :] = 0.5 * (K[..., 0, :] + K[..., 20, :])
    unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
    across = unit(hl - hr)                                          # the hip line, toward the left
    for hip, knee, ankle, foot, out in ((12, 13, 14, 15, across), (16, 17, 18, 19, -across)):
        leg = unit(K[..., ankle, :] - K[..., hip, :])
        ahead = unit(np.cross(across, leg))
        toes = K[..., foot, :] - K[..., ankle, :]
        ahead = ahead * np.where(np.sum(ahead * toes, axis=-1, keepdims=True) < 0, -1.0, 1.0)
        side = unit(out - np.sum(out * leg, axis=-1, keepdims=True) * leg)
        now = np.sum((K[..., knee, :] - K[..., hip, :]) * ahead, axis=-1, keepdims=True)
        move = np.clip(KNEE_AHEAD_MIN - now, 0.0, KNEE_MOVE_MAX)
        K[..., knee, :] = K[..., knee, :] + move * ahead - KNEE_IN * side
    return K


def read_step_csv(path):
    """The live step CSV"""
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    header, body = rows[0], [r for r in rows[1:] if r]
    t = np.array([float(r[0]) for r in body])
    J = np.array([[[float(r[5 + 4 * k]), float(r[6 + 4 * k]), float(r[7 + 4 * k])] for k in range(25)] for r in body])
    return header, body, t, J


def at_times(times, frames, t0, fps=FPS):
    """frames at the given laptop times, linear between frames"""
    out = np.full((len(times), 25, 3), np.nan)
    x = (np.asarray(times) - t0) * fps
    for i, xi in enumerate(x):
        if xi < 0 or xi > len(frames) - 1:
            continue
        a = int(math.floor(xi))
        b = min(a + 1, len(frames) - 1)
        w = xi - a
        out[i] = (1 - w) * frames[a] + w * frames[b]
    return out


def zup_to_kinect(P, room_to_kinect):
    """Z-up world points to the Kinect's space"""
    R, t = np.array(room_to_kinect["R"], float), np.array(room_to_kinect["t"], float)
    room = P @ ROOM_TO_ZUP           # ROOM_TO_ZUP is a rotation
    return room @ R.T + t


def pick_person(people, head_track):
    """Which of people is the teacher"""
    if head_track is None or not np.isfinite(head_track).any():
        return 0
    best, best_d = 0, float("inf")
    for i, P in enumerate(people):
        d = np.linalg.norm(P[:, 3] - head_track, axis=1)
        d = d[np.isfinite(d)]
        if len(d) and float(np.median(d)) < best_d:
            best, best_d = i, float(np.median(d))
    return best


def to_step_rows(header, rows, live_t, live_J, processed, step_start, t0, fps=FPS, head_track=None, times=None):
    """The step CSV rows with the processed joints at each row's own time"""
    P = at_times(step_start + live_t if times is None else times, processed, t0, fps)
    out, replaced = [], 0
    for r, p in zip(rows, P):
        r = list(r)
        if np.isfinite(p).all():
            for k in range(25):
                r[5 + 4 * k:9 + 4 * k] = [f"{p[k, 0]:.4f}", f"{p[k, 1]:.4f}", f"{p[k, 2]:.4f}", str(TRACKED)]
            replaced += 1
        out.append(r)
    ok = np.isfinite(P).all(axis=(1, 2))
    report = {"rows": len(rows), "replaced": replaced}
    if ok.any():
        d = np.linalg.norm(P[ok] - live_J[ok], axis=2).ravel()
        report.update(live_median_cm=round(float(np.median(d)) * 100, 1), live_p95_cm=round(float(np.percentile(d, 95)) * 100, 1))
    if head_track is not None:
        h = np.linalg.norm(P[:, 3] - head_track, axis=1)
        h = h[np.isfinite(h)]
        if len(h):
            report.update(head_median_cm=round(float(np.median(h)) * 100, 1), head_p95_cm=round(float(np.percentile(h, 95)) * 100, 1))
    return out, report


CAPPED_GAP_S = 0.2
UNIX_COLUMN = "unix"
RETIME_STEP_S = 0.01
RETIME_EXTRA_MAX_S = 2.0
RETIME_START_S = 0.3
RETIME_PENALTY_M = 0.01
RETIME_MATCH_M = 0.03
RETIME_GAIN = 0.7
RETIME_MOVE_M = 0.15
FIT_LAG_RANGE_S = (-0.10, 0.30)
FIT_LAG_RMS_M = 0.05
FIT_LAG_GAIN = 0.9


def head_stream(folder, manifest):
    name = manifest.get("head")
    if not name or not os.path.exists(os.path.join(folder, name)):
        return None
    with open(os.path.join(folder, name), encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if str(r.get("worn", "1")).lower() in ("1", "true")]
    if len(rows) < 2:
        return None
    return np.array([float(r["t"]) for r in rows]), np.array([float(r["y"]) for r in rows])


def _window_min(E, w):
    best, arg = E.copy(), np.arange(len(E))
    for s in range(1, w):
        cand = np.full(len(E), np.inf)
        cand[s:] = E[:-s]
        better = cand < best
        best[better], arg[better] = cand[better], (np.arange(len(E)) - s)[better]
    return best, arg


def _retime(t, U, ht, hy, step_start):
    stamped = step_start + t
    n = len(t)
    capped = np.r_[False, np.abs(np.diff(t) - CAPPED_GAP_S) < 0.002]
    total = min(RETIME_EXTRA_MAX_S * int(capped.sum()), 20.0)
    e = np.arange(-RETIME_START_S, total + RETIME_START_S + RETIME_STEP_S / 2, RETIME_STEP_S)   # hidden time so far
    at_saved = np.interp(stamped, ht, hy, left=np.nan, right=np.nan)
    off = float(np.nanmedian(U - at_saved))
    M, BIG = len(e), 1e9

    def cost(i):
        ref = np.interp(stamped[i] + e, ht, hy, left=np.nan, right=np.nan)
        return np.where(np.isnan(ref), 1.0, np.abs(U[i] - off - ref))
    D = np.where(np.abs(e) <= RETIME_START_S + 1e-9, cost(0), BIG)
    W = int(round(RETIME_EXTRA_MAX_S / RETIME_STEP_S))
    lam = RETIME_PENALTY_M * RETIME_STEP_S
    backs = []
    for i in range(1, n):
        if capped[i]:
            mins, arg = _window_min(D - lam * np.arange(M), W + 1)
            D = cost(i) + np.minimum(mins + lam * np.arange(M), BIG)
            backs.append(arg)
        else:
            D = cost(i) + D
            backs.append(None)
    j = int(np.argmin(D))
    path = [j]
    for i in range(n - 1, 0, -1):
        b = backs[i - 1]
        j = int(b[j]) if b is not None else j
        path.append(j)
    times = stamped + e[np.array(path[::-1])]
    got = np.interp(times, ht, hy, left=np.nan, right=np.nan)
    return times, float(np.nanmean(np.abs(U - off - got))), float(np.nanmean(np.abs(U - off - at_saved)))


def row_times(header, rows, t, step_start, head=None):
    stamped = step_start + np.asarray(t, float)
    idx = {name: k for k, name in enumerate(header)}
    if UNIX_COLUMN in idx:
        try:
            u = np.array([float(r[idx[UNIX_COLUMN]]) for r in rows])
            if np.all(np.isfinite(u)) and np.all(np.diff(u) >= 0) and abs(u[0] - stamped[0]) < 60.0:
                return u, {"method": "saved", "lost_s": round(float((u[-1] - u[0]) - (stamped[-1] - stamped[0])), 2)}
        except (ValueError, IndexError):
            pass
    capped = int(np.sum(np.abs(np.diff(t) - CAPPED_GAP_S) < 0.002)) if len(t) > 1 else 0
    plain = {"method": "stamped", "lost_s": 0.0, "capped_rows": capped}
    if capped == 0 or head is None or "head_py" not in idx:
        return stamped, plain
    try:
        U = np.array([float(r[idx["head_py"]]) for r in rows])
        xr = np.array([float(r[idx["xr"]]) for r in rows]) if "xr" in idx else np.ones(len(rows))
    except (ValueError, IndexError):
        return stamped, plain
    ht, hy = head
    if np.mean(xr > 0.5) < 0.9 or np.ptp(U) < RETIME_MOVE_M or ht[0] > stamped[0] or ht[-1] < stamped[-1]:
        return stamped, plain
    times, match, before = _retime(np.asarray(t, float), U, ht, hy, step_start)
    if match > RETIME_MATCH_M or match > RETIME_GAIN * before:
        return stamped, dict(plain, match_cm=round(match * 100, 1), saved_match_cm=round(before * 100, 1))
    return times, {"method": "headset", "lost_s": round(float((times[-1] - times[0]) - (stamped[-1] - stamped[0])), 2),
                   "capped_rows": capped, "match_cm": round(match * 100, 1), "saved_match_cm": round(before * 100, 1)}


def fit_lag(times, fit_head, head_at):
    """How far the fit's head runs behind the headset log"""
    best, at_zero = None, None
    for L in np.arange(FIT_LAG_RANGE_S[0], FIT_LAG_RANGE_S[1] + 1e-9, 0.005):
        h = head_at(np.asarray(times) - L)
        if h is None:
            return 0.0
        e = fit_head - h
        ok = np.isfinite(e).all(axis=1)
        if ok.sum() < 30:
            continue
        e = e[ok] - np.median(e[ok], axis=0)
        rms = float(np.sqrt(np.mean(np.sum(e * e, axis=1))))
        if abs(L) < 1e-9:
            at_zero = rms
        if best is None or rms < best[0]:
            best = (rms, float(L))
    if best is None or at_zero is None or best[0] > FIT_LAG_RMS_M or best[0] > FIT_LAG_GAIN * at_zero:
        return 0.0
    return round(best[1], 3)


def write_step_csv(path, header, rows, patience_s=10.0):
    """The step CSV, written whole and swapped in"""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
    end = time.time() + patience_s
    while True:
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if time.time() >= end:
                raise
            time.sleep(0.2)


def head_track(folder, manifest, times):
    name = manifest.get("head")
    if not name or not os.path.exists(os.path.join(folder, name)):
        return None
    with open(os.path.join(folder, name), encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if str(r.get("worn", "1")).lower() in ("1", "true")]
    if len(rows) < 2:
        return None
    ht = np.array([float(r["t"]) for r in rows])
    room = np.array([[float(r["x"]), float(r["y"]), float(r["z"])] for r in rows])
    R, t = np.array(manifest["room_to_kinect"]["R"], float), np.array(manifest["room_to_kinect"]["t"], float)
    k = room @ R.T + t
    out = np.full((len(times), 3), np.nan)
    for i, ti in enumerate(times):
        j = int(np.searchsorted(ht, ti))
        if 0 < j < len(ht) and ht[j] - ht[j - 1] <= 0.5:
            w = (ti - ht[j - 1]) / max(ht[j] - ht[j - 1], 1e-9)
            out[i] = (1 - w) * k[j - 1] + w * k[j]
    return out

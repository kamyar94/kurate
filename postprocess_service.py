"""The teaching-step processing service, on the GPU computer"""

import argparse
import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

import postprocess as pp

PORT = 8495
MIN_FREE_GB = 7.0
RECORDINGS = "http://127.0.0.1:8444"
FIT_S_PER_CLIP_S = 55.0
WAIT_VIDEOS_S = 30 * 60
TRACKING = "http://127.0.0.1:8452"
CHECK_S = 120.0
SAVE_RETRY_S = 2.0
UNUSED_WITH_CALIBRATION = ("Scene Camera / VGGT-Omega 512", "Scene Gravity / GeoCalib")
ESTIMATE = {"seconds_per_second": [55.0, 70.0], "fixed_seconds": 365.0, "cameras": 3, "measured": True}
STAGE_ORDER = ["reading", "lining_up", "fitting", "saving"]
PAUSE_LEASE_S, PAUSE_RENEW_S = 30, 10
# Each stage's key, for the trainer's own words for it
STAGES = {"queued": "waiting", "reading the capture": "reading", "fetching the videos": "reading",
          "waiting for the videos to finish saving": "reading", "lining the cameras up": "lining_up",
          "waiting for the GPU": "waiting_gpu", "fitting the body to every camera": "fitting", "writing the step": "saving",
          "done": "done", "failed": "failed", "cancelled": "cancelled"}


class Plain(Exception):
    """A failure in plain words for the teacher, with the technical detail apart"""

    def __init__(self, message, detail=""):
        super().__init__(message)
        self.message, self.detail = message, detail


class StandIn:
    """No model"""
    name = "stand-in"
    real = False

    def check(self):
        return True, "Stand-in: no model; for tests only."

    def run(self, job_dir, clips, calibration, window, capture, manifest, log):
        live = manifest.get("_live")
        if live is None:
            raise RuntimeError("The stand-in needs the live step.")
        header, rows, t, J = live
        rel = window["start"] + np.arange(window["frames"]) / pp.FPS - float(manifest["step"]["start"])
        flat = J.reshape(len(t), -1)
        P = np.stack([np.interp(rel, t, flat[:, c]) for c in range(flat.shape[1])], axis=1).reshape(len(rel), 25, 3)
        k = np.ones(5) / 5.0
        P = np.apply_along_axis(lambda v: np.convolve(np.pad(v, 2, mode="edge"), k, mode="valid"), 0, P)
        R, tt = np.array(manifest["room_to_kinect"]["R"], float), np.array(manifest["room_to_kinect"]["t"], float)
        room = (P - tt) @ R                       # Kinect back to the board's room
        zup = room @ pp.ROOM_TO_ZUP.T
        return [zup]


class RGBMoCap:
    """RGB MoCap's command line"""
    name = "RGB MoCap (MAMMA)"
    real = True

    def __init__(self, root, timeout_s=4 * 3600):
        self.root, self.timeout_s = root, timeout_s
        self.cli = os.path.join(root, "RGBMoCapCLI.cmd")
        self.proc, self.stopped = None, False

    def stop(self):
        """Stops the running RGB MoCap step and everything it started"""
        self.stopped = True
        proc = self.proc
        if proc is not None and proc.poll() is None:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def call(self, args, log, cwd=None):
        if self.stopped:
            raise Cancelled()
        cmd = ["cmd", "/c", self.cli] + args
        log("running " + " ".join(args[:3]))
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
                                     errors="replace", cwd=cwd or self.root,
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            stdout, stderr = self.proc.communicate(timeout=self.timeout_s)
        except subprocess.TimeoutExpired:
            self.stop()
            self.proc.communicate()
            raise Plain("Refining took far longer than expected and was stopped", f"RGB MoCap ran over {self.timeout_s:.0f} s") from None
        finally:
            code = self.proc.returncode
            self.proc = None
        if self.stopped:
            raise Cancelled()
        out = (stdout or "").strip()
        if code != 0:
            tail = ((stderr or "") + "\n" + out).strip().splitlines()[-6:]
            raise Plain("The body couldn't be fitted to the videos", f"RGB MoCap stopped ({code}): " + " / ".join(tail))
        try:
            return json.loads(out.splitlines()[-1]) if out else {}
        except ValueError:
            return {}

    def check(self, now=None):
        now = time.time() if now is None else now
        cached = getattr(self, "checked", None)
        if cached is not None and now - cached[0] < CHECK_S:
            return cached[1]
        if not os.path.exists(self.cli):
            answer = (False, "RGB MoCap is not installed on this computer.")
        elif not os.path.exists(os.path.join(self.root, "runtime", "python.exe")):
            answer = (False, "RGB MoCap's installation isn't finished on this computer.")
        else:
            try:
                r = subprocess.run(["cmd", "/c", self.cli, "check", "--model", "mamma", "--json"], capture_output=True,
                                   text=True, encoding="utf-8", errors="replace", timeout=120, cwd=self.root,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                last = (r.stdout or "").strip().splitlines()[-1:] or ["{}"]
                res = json.loads(last[0]) if r.returncode == 0 else {"ok": False}
            except (OSError, ValueError, subprocess.SubprocessError):
                res = {"ok": False}
            answer = ready_answer(res, self.root)
        self.checked = (now, answer)
        return answer

    def run(self, job_dir, clips, calibration, window, capture, manifest, log):
        project = os.path.join(job_dir, "project")
        args = ["reconstruct", clips[0], "--model", "mamma", "--project", project, "--calibration", calibration, "--json"]
        for c in clips[1:]:
            args += ["--camera-video", c]
        self.call(args, log)
        out_dir = os.path.join(job_dir, "export")
        os.makedirs(out_dir, exist_ok=True)
        self.call(["export", project, "--model", "mamma", "--all-takes", "--result", "initial", "--format", "bvh",
                   "--output-dir", out_dir, "--json"], log)
        people = [pp.avatar_joints(pp.kinect25(P, names)) for P, names in read_export(out_dir)]
        if not people:
            raise Plain("Nobody was found in the videos", "RGB MoCap exported no person.")
        return people


def read_export(out_dir):
    """Each exported person's joints in the Z-up world MAMMA worked in and their names"""
    people = []
    for f in sorted(os.listdir(out_dir)):
        if f.lower().endswith(".bvh"):
            bvh = pp.read_bvh(os.path.join(out_dir, f))
            P, names = pp.bvh_positions(bvh, scale=bvh_scale(bvh))
            people.append((P @ pp.ROOM_TO_ZUP.T, names))
    return people


def bvh_scale(bvh):
    """Metres per BVH unit"""
    P, _ = pp.bvh_positions({"joints": bvh["joints"], "frames": bvh["frames"][:1], "frame_time": bvh["frame_time"]})
    span = float(np.ptp(P[0], axis=0).max())
    return 1.0 if span < 5.0 else 0.01


class Jobs:
    """The queue, kept in jobs.json under the data folder"""

    def __init__(self, data, engine, gpu_free=None, min_free_gb=MIN_FREE_GB, ffmpeg="ffmpeg", say=print,
                 recordings=RECORDINGS, wait_videos_s=WAIT_VIDEOS_S, poll_s=10.0, tracking="",
                 renew_s=PAUSE_RENEW_S):
        self.data, self.engine, self.say, self.ffmpeg = data, engine, say, ffmpeg
        self.tracking, self.renew_s = (tracking or "").rstrip("/"), renew_s
        self.ended = threading.Event()            # set as each job ends
        self.recordings, self.wait_videos_s, self.poll_s = recordings.rstrip("/"), wait_videos_s, poll_s
        self.gpu_free = gpu_free or gpu_free_gb
        self.min_free_gb = min_free_gb
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.path = os.path.join(data, "jobs.json")
        os.makedirs(os.path.join(data, "captures"), exist_ok=True)
        os.makedirs(os.path.join(data, "jobs"), exist_ok=True)
        try:
            with open(self.path, encoding="utf-8") as f:
                self.jobs = json.load(f)
        except (OSError, ValueError):
            self.jobs = []
        for j in self.jobs:
            if j["state"] == "running":
                j.update(state="queued", stage="queued again after a restart", progress=0.0)
        self.save()

    def save(self):
        """jobs.json, written whole and swapped in"""
        tmp = self.path + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.jobs, f, indent=1)
        except OSError as e:
            self.say(f"[postprocess] jobs.json not saved this time: {e}")
            return False
        end = time.time() + SAVE_RETRY_S
        while True:
            try:
                os.replace(tmp, self.path)
                return True
            except PermissionError as e:
                if time.time() >= end:
                    self.say(f"[postprocess] jobs.json not saved this time: {e}")
                    return False
                time.sleep(0.1)

    def get(self, jid):
        return next((j for j in self.jobs if j["id"] == jid), None)

    def add(self, req):
        if req.get("recording"):
            return self.add_recording(req)
        capture = str(req.get("capture") or "")
        folder = os.path.join(self.data, "captures", capture)
        if not capture or os.path.basename(capture) != capture or not os.path.isdir(folder):
            return {"ok": False, "message": "No such capture on this computer."}
        live = str(req.get("live_step") or "")
        if not live or os.path.basename(live) != live or not os.path.exists(os.path.join(folder, live)):
            return {"ok": False, "message": "The capture has no live step file."}
        job = {"id": time.strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6], "capture": capture, "live_step": live,
               "tutorial": str(req.get("tutorial") or ""), "step": req.get("step"), "state": "queued", "stage": "queued",
               "progress": 0.0, "message": "", "engine": self.engine.name, "report": None,
               "times": {"queued": time.strftime("%Y-%m-%d %H:%M:%S")}, "cancel": False,
               "recording": str(req.get("_recording") or ""), "stage_key": "waiting", "detail": "",
               "rows_start": rows_start(req), "stages": list(STAGE_ORDER), "started_at": "", "tracking_paused": False}
        with self.lock:
            self.jobs.append(job)
            self.save()
        self.wake.set()
        return {"ok": True, "id": job["id"]}

    def add_recording(self, req):
        """A step the camera service recorded with the trainer's live step CSV sent along"""
        rec = str(req.get("recording") or "")
        csv_text = req.get("live_step_csv")
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,120}", rec) or rec.startswith("."):
            return {"ok": False, "message": "No such recording."}
        if not isinstance(csv_text, str) or not csv_text.startswith("t,"):
            return {"ok": False, "message": "The live step isn't with the request."}
        folder = os.path.join(self.data, "captures", rec)
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "step.csv"), "w", encoding="utf-8", newline="") as f:
            f.write(csv_text)
        return self.add({"capture": rec, "live_step": "step.csv", "tutorial": req.get("tutorial"), "step": req.get("step"),
                         "_recording": rec, "rows_start_unix": req.get("rows_start_unix")})

    def cancel(self, jid):
        with self.lock:
            j = self.get(jid)
            if j is None:
                return {"ok": False, "message": "No such job."}
            if j["state"] == "queued":
                j.update(state="cancelled", stage="cancelled")
            elif j["state"] == "running":
                j["cancel"] = True
            self.save()
        if j.get("cancel"):
            self.ended.clear()
            if hasattr(self.engine, "stop"):
                self.engine.stop()
            end = time.time() + 10.0
            while j["state"] == "running" and time.time() < end:
                self.ended.wait(0.2)
        return {"ok": True, "state": j["state"], "tracking_paused": bool(j.get("tracking_paused"))}

    def set(self, job, **kw):
        with self.lock:
            job.update(kw)
            self.save()

    def status(self):
        ok, why = self.engine.check()
        running = next((j["id"] for j in self.jobs if j["state"] == "running"), None)
        free = self.gpu_free()
        return {"available": bool(ok), "why": why, "engine": self.engine.name, "real": self.engine.real,
                "queued": sum(1 for j in self.jobs if j["state"] == "queued"), "running": running,
                "gpu_free_gb": None if free is None else round(free, 1), "min_free_gb": self.min_free_gb,
                "jobs_done": sum(1 for j in self.jobs if j["state"] == "done"), "estimate": dict(ESTIMATE)}

    # The worker
    def loop(self):
        while True:
            job = next((j for j in self.jobs if j["state"] == "queued"), None)
            if job is None:
                self.wake.wait(5.0)
                self.wake.clear()
                continue
            try:
                self.run(job)
            except Exception as e:                # noqa: BLE001 - one job's trouble never stops the worker
                if job.get("state") in ("queued", "running"):
                    job.update(state="failed", stage="failed", stage_key="failed",
                               message="Something went wrong on the lab computer", detail=f"{type(e).__name__}: {e}"[:800])
                self.say(f"[postprocess] {job.get('id')}: the worker carried on after {type(e).__name__}: {e}")

    def run(self, job):
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        self.set(job, state="running", stage="starting", progress=0.01, started_at=now, times=dict(job["times"], started=now))
        if hasattr(self.engine, "stopped"):
            self.engine.stopped = False
        lease = Lease(self, job)
        try:
            lease.start()                         # live tracking paused first
            self.process(job)
            self.set(job, state="done", stage="done", progress=1.0, times=dict(job["times"], done=time.strftime("%Y-%m-%d %H:%M:%S")))
        except Cancelled:
            self.set(job, state="cancelled", stage="cancelled", stage_key="cancelled")
        except Exception as e:                    # noqa: BLE001 - every failure ends the job with its reason
            message, detail = plain(e)
            self.set(job, state="failed", stage="failed", stage_key="failed", message=message, detail=detail[:800],
                     times=dict(job["times"], failed=time.strftime("%Y-%m-%d %H:%M:%S")))
            self.say(f"[postprocess] {job['id']}: {message} {detail}")
        finally:
            lease.end()
            self.ended.set()

    def checkpoint(self, job, stage, progress):
        """The job's stage, and its progress, which never goes back"""
        if job.get("cancel"):
            raise Cancelled()
        key = STAGES.get(stage.split(" (")[0], "running")
        self.set(job, stage=stage, stage_key=key, progress=max(float(job.get("progress") or 0.0), progress))

    def process(self, job):
        capture = os.path.join(self.data, "captures", job["capture"])
        job_dir = os.path.join(self.data, "jobs", job["id"])
        os.makedirs(job_dir, exist_ok=True)
        log = lambda text: self.say(f"[postprocess] {job['id']}: {text}")
        if job.get("recording"):
            self.fetch(job, capture)
        self.checkpoint(job, "reading the capture", 0.04)
        manifest = pp.read_manifest(capture)
        if job.get("rows_start"):
            manifest["step"]["start"] = float(job["rows_start"])
        header, rows, t, J = pp.read_step_csv(os.path.join(capture, job["live_step"]))
        step_start = float(manifest["step"]["start"])
        real, clock = pp.row_times(header, rows, t, step_start, pp.head_stream(capture, manifest))
        if clock["method"] != "stamped":
            log(f"the rows' real times ({clock['method']}): the saved clock had lost {clock['lost_s']:.2f} s")
        manifest["_live"] = (header, rows, real - step_start, J)
        window = pp.align_plan(capture, manifest)
        pp.check_take(manifest, real - step_start, window)
        self.checkpoint(job, "lining the cameras up", 0.05)
        clips, sizes = self.align(capture, job_dir, manifest, window)
        calib = os.path.join(job_dir, "calibration.json")
        with open(calib, "w", encoding="utf-8") as f:
            json.dump(pp.mamma_calibration(manifest, sizes), f, indent=1)
        while True:
            free = self.gpu_free()
            if free is None or free >= self.min_free_gb or not self.engine.real:
                break
            if "waiting_gpu" not in job["stages"]:
                self.set(job, stages=["reading", "lining_up", "waiting_gpu", "fitting", "saving"])
            self.checkpoint(job, f"waiting for the GPU ({free:.1f} GB free, {self.min_free_gb:.0f} GB needed)", 0.08)
            time.sleep(30)
        self.checkpoint(job, "fitting the body to every camera", 0.10)
        expected = FIT_S_PER_CLIP_S * (window["end"] - window["start"]) * max(1.0, len(clips) / 3.0)
        if hasattr(self.engine, "timeout_s"):
            self.engine.timeout_s = max(1800.0, 3.0 * expected)
        self.set(job, minutes_left=round(expected / 60.0 + 1.0, 1))
        stop = threading.Event()

        def tick(start=time.time()):
            while not stop.wait(5.0):
                done = min(0.97, (time.time() - start) / max(expected, 1.0))
                self.set(job, progress=max(float(job.get("progress") or 0.0), 0.10 + 0.80 * done),
                         minutes_left=round(max(0.0, expected - (time.time() - start)) / 60.0 + 1.0, 1))
        threading.Thread(target=tick, daemon=True).start()
        try:
            people = self.engine.run(job_dir, clips, calib, window, capture, manifest, log)
        finally:
            stop.set()
        self.checkpoint(job, "writing the step", 0.92)
        self.set(job, minutes_left=0.5)
        kinect_people = [pp.zup_to_kinect(P, manifest["room_to_kinect"]) for P in people]
        n = min(len(P) for P in kinect_people)    # the clips' frames
        kinect_people = [P[:n] for P in kinect_people]
        times = window["start"] + np.arange(n) / pp.FPS
        head = pp.head_track(capture, manifest, times)
        chosen = kinect_people[pp.pick_person(kinect_people, head)]
        lag = pp.fit_lag(times, chosen[:, 3], lambda ts: pp.head_track(capture, manifest, ts)) if self.engine.real else 0.0
        rows_out, report = pp.to_step_rows(header, rows, t, J, chosen, step_start, window["start"],
                                           head_track=pp.head_track(capture, manifest, real), times=real + lag)
        report.update(engine=self.engine.name, real=self.engine.real, people=len(people), cameras=len(clips),
                      window_s=round(window["end"] - window["start"], 2), row_clock=clock,
                      camera_lag_ms=round(lag * 1000))
        name = os.path.splitext(job["live_step"])[0] + "_processed.csv"
        pp.write_step_csv(os.path.join(job_dir, name), header, rows_out)
        with open(os.path.join(job_dir, "report.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1)
        job["result"] = name
        self.set(job, report=report)

    def fetch(self, job, capture):
        """The step's files from the camera service"""
        base = f"{self.recordings}/recordings/{job['recording']}"
        waited = 0.0
        while True:
            self.checkpoint(job, "fetching the videos", 0.02)
            try:
                with urllib.request.urlopen(base + "/manifest.json", timeout=10) as r:
                    m = json.loads(r.read())
            except urllib.error.HTTPError as e:
                if e.code != 404:                 # written last
                    raise Plain("The step's videos couldn't be fetched from the laptop", str(e)) from None
                m = {"state": "not written yet"}
            except (OSError, ValueError) as e:
                raise Plain("The step's videos couldn't be fetched from the laptop", str(e)) from None
            if m.get("state") == "done" and m.get("format") == pp.FORMAT:
                break
            if waited >= self.wait_videos_s:
                raise Plain("The step's videos never finished saving", f"manifest state {m.get('state')!r}")
            self.checkpoint(job, "waiting for the videos to finish saving", 0.02)
            time.sleep(self.poll_s)
            waited += self.poll_s
        files = [n for c in m.get("cameras") or [] for n in (c.get("video"), c.get("times")) if n]
        files += [m["head"]] if m.get("head") else []
        for n in files:
            if os.path.basename(n) != n or n.startswith("."):
                raise Plain("The step's videos couldn't be fetched from the laptop", f"a file name with a folder: {n}")
            download(f"{base}/{n}", os.path.join(capture, n))
        with open(os.path.join(capture, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(m, f)

    def align(self, capture, job_dir, manifest, window):
        """Each camera's video cut to the common window and resampled to 30 fps, named camera_NN.mp4"""
        clips, sizes = [], {}
        dur = window["end"] - window["start"]
        for i, (c, plan) in enumerate(zip(manifest["cameras"], window["cameras"])):
            out = os.path.join(job_dir, pp.clip_name(i) + ".mp4")
            if not self.engine.real:              # the stand-in reads no video
                clips.append(out)
                sizes[c["name"]] = tuple(c["size"])
                continue
            cmd = [self.ffmpeg, "-y", "-loglevel", "error", "-i", os.path.join(capture, c["video"]), "-ss", f"{plan['offset_s']:.4f}",
                   "-t", f"{dur:.4f}", "-vf", f"fps={pp.FPS:g}", "-an", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", out]
            r = subprocess.run(cmd, capture_output=True, text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if r.returncode != 0 or not os.path.exists(out):
                raise Plain(f"{c['name']}'s video couldn't be read", (r.stderr or "").strip()[-300:])
            clips.append(out)
            sizes[c["name"]] = video_size(self.ffmpeg, out) or tuple(c.get("video_size") or c["size"])
        return clips, sizes


class Cancelled(Exception):
    pass


class Lease:
    """Tracking paused on the skeleton service while one job runs"""

    def __init__(self, jobs, job):
        self.jobs, self.job, self.stopped = jobs, job, threading.Event()
        self.thread, self.paused = None, False

    def post(self, path, body=None):
        if not self.jobs.tracking:
            return None
        data = json.dumps(body or {}).encode()
        req = urllib.request.Request(self.jobs.tracking + path, data=data, method="POST",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                return json.loads(r.read())
        except (OSError, ValueError) as e:
            return {"ok": False, "message": str(e)}

    def info(self):
        j = self.job
        return {"job": j["id"], "stage_key": j.get("stage_key", ""), "progress": round(float(j.get("progress") or 0.0), 3),
                "minutes_left": j.get("minutes_left")}

    def start(self):
        res = self.post(f"/pause?by=refine&seconds={PAUSE_LEASE_S}", self.info())
        if res is not None:
            self.paused = bool(res.get("ok"))
            self.jobs.set(self.job, tracking="paused" if self.paused else "not paused: " + str(res.get("message", ""))[:200],
                          tracking_paused=self.paused)
            if not self.paused:
                raise Plain("Live tracking couldn't be paused", str(res.get("message", ""))[:300])
        self.thread = threading.Thread(target=self.renew, daemon=True)
        self.thread.start()

    def renew(self):
        while not self.stopped.wait(self.jobs.renew_s):
            self.post(f"/pause?by=refine&seconds={PAUSE_LEASE_S}", self.info())

    def end(self):
        self.stopped.set()
        res = self.post("/resume?by=refine")
        if res is not None and self.paused:
            self.jobs.set(self.job, tracking="resumed" if res.get("ok") else "resumed by itself", tracking_paused=False)


def ready_answer(res, root):
    """from RGB MoCap's check result"""
    if res.get("ok") is False:
        return False, "RGB MoCap's multi-camera model isn't ready yet."
    base = os.path.join(root, "runtime_mamma")
    installed = os.path.isdir(base) and any(os.path.isfile(os.path.join(base, d, "ready.json")) for d in os.listdir(base))
    if not installed:
        return False, "The multi-camera model's own environment isn't installed on this computer yet."
    missing = [m for m in (res.get("missing_models") or []) if m not in UNUSED_WITH_CALIBRATION]
    if missing:
        return False, "Model files are missing on this computer: " + ", ".join(missing) + "."
    return True, "RGB MoCap's multi-camera model is ready."


def rows_start(req):
    v = req.get("rows_start_unix")
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 1e9 else None


def plain(e):
    if isinstance(e, Plain):
        return e.message, e.detail
    if isinstance(e, pp.CaptureError):
        return str(e).rstrip("."), ""
    return "Something went wrong on the lab computer", f"{type(e).__name__}: {e}"


def download(url, path, chunk=1 << 20):
    """A file over HTTP into path, resumed from what is already there"""
    have = os.path.getsize(path) if os.path.exists(path) else 0
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    try:
        r = urllib.request.urlopen(req, timeout=30)
    except urllib.error.HTTPError as e:
        if e.code == 416:                         # already whole
            return
        raise Plain("The step's videos couldn't be fetched from the laptop", f"{url}: {e}") from None
    except OSError as e:
        raise Plain("The step's videos couldn't be fetched from the laptop", f"{url}: {e}") from None
    with r, open(path, "ab" if have and r.status == 206 else "wb") as f:
        while True:
            block = r.read(chunk)
            if not block:
                break
            f.write(block)


def video_size(ffmpeg, path):
    probe = os.path.join(os.path.dirname(ffmpeg), "ffprobe" + (".exe" if ffmpeg.lower().endswith(".exe") else "")) \
        if os.path.dirname(ffmpeg) else "ffprobe"
    try:
        r = subprocess.run([probe, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                            "-of", "csv=p=0", path], capture_output=True, text=True, timeout=30,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        w, h = (int(x) for x in r.stdout.strip().split(",")[:2])
        return w, h
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def gpu_free_gb():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True,
                           text=True, timeout=10, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return float(r.stdout.strip().splitlines()[0]) / 1024.0
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def serve(jobs, port, host="127.0.0.1"):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def answer(self, obj, code=200, kind="application/json"):
            data = obj if isinstance(obj, bytes) else json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            parts = [p for p in self.path.split("?")[0].split("/") if p]
            if parts == ["status"]:
                return self.answer(jobs.status())
            if parts == ["jobs"]:
                return self.answer({"jobs": [public(j, jobs.jobs) for j in reversed(jobs.jobs)]})
            if len(parts) >= 2 and parts[0] == "jobs":
                j = jobs.get(parts[1])
                if j is None:
                    return self.answer({"ok": False, "message": "No such job."}, 404)
                if len(parts) == 2:
                    return self.answer(public(j, jobs.jobs))
                if parts[2] == "result" and j["state"] == "done" and j.get("result"):
                    with open(os.path.join(jobs.data, "jobs", j["id"], j["result"]), "rb") as f:
                        return self.answer(f.read(), kind="text/csv")
            self.answer({"ok": False, "message": "Not found."}, 404)

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            parts = [p for p in self.path.split("?")[0].split("/") if p]
            try:
                req = json.loads(body or b"{}")
            except ValueError:
                return self.answer({"ok": False, "message": "The request isn't JSON."}, 400)
            if parts == ["jobs"]:
                return self.answer(jobs.add(req))
            if len(parts) == 3 and parts[0] == "jobs" and parts[2] == "cancel":
                return self.answer(jobs.cancel(parts[1]))
            self.answer({"ok": False, "message": "Not found."}, 404)

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def public(job, jobs=None):
    """A job as the trainer sees it, with its place in line while it waits"""
    out = {k: v for k, v in job.items() if k != "cancel"}
    if job["state"] == "queued" and jobs is not None:
        out["place"] = 1 + [j["id"] for j in jobs if j["state"] == "queued"].index(job["id"])
    return out


def find_ffmpeg(given, rgbmocap):
    """FFmpeg for cutting the clips"""
    if given:
        return given
    if shutil.which("ffmpeg"):
        return "ffmpeg"
    bundled = os.path.join(rgbmocap, "tools", "bin", "ffmpeg.exe")
    return bundled if os.path.isfile(bundled) else "ffmpeg"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="captures/ and jobs/ live here")
    p.add_argument("--engine", choices=("rgbmocap", "stand-in"), default="rgbmocap")
    p.add_argument("--rgbmocap", default=r"D:\RGBMoCap", help="RGB MoCap's installation folder")
    p.add_argument("--ffmpeg", default="", help="FFmpeg to use; empty: the one on PATH, else RGB MoCap's own")
    p.add_argument("--port", type=int, default=PORT)
    p.add_argument("--min-free-gb", type=float, default=MIN_FREE_GB)
    p.add_argument("--recordings", default=RECORDINGS, help="the camera service's recordings (through the tunnel)")
    p.add_argument("--tracking", default=TRACKING, help="the skeleton service paused while a step is refined; empty: none")
    a = p.parse_args()
    engine = RGBMoCap(a.rgbmocap) if a.engine == "rgbmocap" else StandIn()
    ffmpeg = find_ffmpeg(a.ffmpeg, a.rgbmocap)
    jobs = Jobs(a.data, engine, min_free_gb=a.min_free_gb, ffmpeg=ffmpeg, recordings=a.recordings, tracking=a.tracking)
    serve(jobs, a.port)
    ok, why = engine.check()
    print(f"[postprocess] serving http://127.0.0.1:{a.port}/status; {why} FFmpeg: {ffmpeg}", flush=True)
    jobs.loop()


if __name__ == "__main__":
    main()

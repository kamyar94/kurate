"""Offline tests"""

import http.client
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import postprocess_service as ps         # noqa: E402
from test_postprocess import write_capture  # noqa: E402


class CameraService:
    """GET /recordings/<id>/<file> from a folder, with Range"""

    def __init__(self, folder, rec):
        self.folder, self.rec, self.done, self.ranges = folder, rec, False, []
        self.manifest_last = False
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                parts = self.path.split("/")
                if len(parts) != 4 or parts[1] != "recordings" or parts[2] != outer.rec:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if parts[3] == "manifest.json" and outer.manifest_last and not outer.done:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                path = os.path.join(outer.folder, parts[3])
                data = open(path, "rb").read()
                if parts[3] == "manifest.json":
                    m = json.loads(data)
                    m["state"] = "done" if outer.done else "recording"
                    data = json.dumps(m).encode()
                rng = self.headers.get("Range")
                if rng:
                    outer.ranges.append(parts[3])
                    start = int(rng.split("=")[1].split("-")[0])
                    if start >= len(data):
                        self.send_response(416)
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    data = data[start:]
                    self.send_response(206)
                else:
                    self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class RecordingJobTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.laptop = os.path.join(self.dir.name, "laptop", "20261202_184402_test_k1_step02")
        write_capture(self.laptop, time.time() - 10.0)
        with open(os.path.join(self.laptop, "cam_1.mp4"), "wb") as f:
            f.write(b"x" * 300000)
        self.live_csv = open(os.path.join(self.laptop, "step_01.csv"), encoding="utf-8").read()
        self.cams = CameraService(self.laptop, "20261202_184402_test_k1_step02")
        self.data = os.path.join(self.dir.name, "host")
        self.jobs = ps.Jobs(self.data, ps.StandIn(), gpu_free=lambda: 9.0, say=lambda *a: None,
                            recordings=self.cams.url, poll_s=0.2, wait_videos_s=5.0)
        self.server = ps.serve(self.jobs, 0)
        self.c = http.client.HTTPConnection("127.0.0.1", self.server.server_address[1], timeout=5)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.cams.close()
        self.dir.cleanup()

    def call(self, method, path, body=None):
        self.c.request(method, path, body=None if body is None else json.dumps(body).encode())
        r = self.c.getresponse()
        return json.loads(r.read())

    def submit(self):
        return self.call("POST", "/jobs", {"recording": "20261202_184402_test_k1_step02", "live_step_csv": self.live_csv,
                                           "tutorial": "20261202_184402_test_k1", "step": 2})

    def wait(self, jid, states=("done", "failed", "cancelled"), seconds=10.0):
        end, seen = time.time() + seconds, []
        while time.time() < end:
            job = self.call("GET", f"/jobs/{jid}")
            seen.append(job["progress"])
            if job["state"] in states:
                return job, seen
            time.sleep(0.05)
        return job, seen

    def test_videos_fetched_once_the_capture_is_done(self):
        res = self.submit()
        self.assertTrue(res["ok"], res)
        threading.Thread(target=self.jobs.loop, daemon=True).start()
        job, _ = self.wait(res["id"], states=("running",))
        time.sleep(0.6)
        job = self.call("GET", f"/jobs/{res['id']}")
        self.assertEqual((job["state"], job["stage_key"]), ("running", "reading"), "waiting while the phones upload")
        self.cams.done = True
        job, progress = self.wait(res["id"])
        self.assertEqual(job["state"], "done", job.get("detail"))
        self.assertEqual(os.path.getsize(os.path.join(self.data, "captures", res and "20261202_184402_test_k1_step02", "cam_1.mp4")), 300000)
        self.assertEqual(progress, sorted(progress), "progress never goes back")
        self.assertGreater(job["report"]["replaced"], 40)

    def test_no_manifest_yet_means_not_ready_yet(self):
        self.cams.manifest_last = True
        res = self.submit()
        threading.Thread(target=self.jobs.loop, daemon=True).start()
        self.wait(res["id"], states=("running",))
        time.sleep(0.6)
        job = self.call("GET", f"/jobs/{res['id']}")
        self.assertEqual((job["state"], job["stage_key"]), ("running", "reading"))
        self.cams.done = True
        job, _ = self.wait(res["id"])
        self.assertEqual(job["state"], "done", job.get("detail"))

    def test_a_copy_cut_short_is_resumed(self):
        os.makedirs(os.path.join(self.data, "captures", "20261202_184402_test_k1_step02"), exist_ok=True)
        with open(os.path.join(self.data, "captures", "20261202_184402_test_k1_step02", "cam_1.mp4"), "wb") as f:
            f.write(b"x" * 1000)
        self.cams.done = True
        ps.download(f"{self.cams.url}/recordings/20261202_184402_test_k1_step02/cam_1.mp4",
                    os.path.join(self.data, "captures", "20261202_184402_test_k1_step02", "cam_1.mp4"))
        self.assertEqual(os.path.getsize(os.path.join(self.data, "captures", "20261202_184402_test_k1_step02", "cam_1.mp4")), 300000)
        self.assertIn("cam_1.mp4", self.cams.ranges)

    def test_videos_that_never_finish_fail_in_plain_words(self):
        res = self.submit()
        threading.Thread(target=self.jobs.loop, daemon=True).start()
        job, _ = self.wait(res["id"], seconds=15.0)
        self.assertEqual(job["state"], "failed")
        self.assertEqual(job["message"], "The step's videos never finished saving")
        self.assertIn("recording", job["detail"])

    def test_the_place_in_line(self):
        a, b = self.submit(), self.submit()
        self.assertEqual(self.call("GET", f"/jobs/{a['id']}")["place"], 1)
        self.assertEqual(self.call("GET", f"/jobs/{b['id']}")["place"], 2)
        self.call("POST", f"/jobs/{a['id']}/cancel")
        self.assertEqual(self.call("GET", f"/jobs/{b['id']}")["place"], 1)
        self.assertEqual(self.call("GET", f"/jobs/{a['id']}")["state"], "cancelled")

    def test_a_bad_recording_or_no_live_step_is_refused(self):
        for rec in ("../x", "..", "a/b", "a\b", ""):
            self.assertFalse(self.call("POST", "/jobs", {"recording": rec, "live_step_csv": self.live_csv})["ok"], rec)
        self.assertFalse(self.call("POST", "/jobs", {"recording": "abc", "live_step_csv": "not a step"})["ok"])


class KeptSpanTest(unittest.TestCase):
    """A step the trainer trimmed"""

    def test_the_kept_span_start_is_used(self):
        seen = {}

        class Watching(ps.StandIn):
            def run(self, job_dir, clips, calibration, window, capture, manifest, log):
                seen["start"] = manifest["step"]["start"]
                return super().run(job_dir, clips, calibration, window, capture, manifest, log)

        with tempfile.TemporaryDirectory() as d:
            start = time.time() - 10.0
            write_capture(os.path.join(d, "captures", "c1"), start)
            jobs = ps.Jobs(d, Watching(), gpu_free=lambda: 9.0, say=lambda *a: None)
            res = jobs.add({"capture": "c1", "live_step": "step_01.csv", "rows_start_unix": start + 0.5})
            jobs.run(jobs.get(res["id"]))
            self.assertEqual(jobs.get(res["id"])["state"], "done", jobs.get(res["id"]).get("detail"))
            self.assertAlmostEqual(seen["start"], start + 0.5)

    def test_only_a_laptop_clock_time_is_taken(self):
        self.assertIsNone(ps.rows_start({"rows_start_unix": "1796254481"}))
        self.assertIsNone(ps.rows_start({"rows_start_unix": 12.5}))
        self.assertIsNone(ps.rows_start({"rows_start_unix": True}))
        self.assertEqual(ps.rows_start({"rows_start_unix": 1796254481.25}), 1796254481.25)


class PlainWordsTest(unittest.TestCase):
    def test_a_failure_in_plain_words_with_the_detail_apart(self):
        self.assertEqual(ps.plain(ps.Plain("The body couldn't be fitted to the videos", "RGB MoCap stopped (1): CUDA"))[0],
                         "The body couldn't be fitted to the videos")
        msg, detail = ps.plain(ZeroDivisionError("x"))
        self.assertEqual(msg, "Something went wrong on the lab computer")
        self.assertIn("ZeroDivisionError", detail)
        for m in (msg, "The step's videos never finished saving"):
            self.assertNotIn("RGB MoCap", m)
            self.assertFalse(m.endswith("."), "the trainer adds the full stop")


if __name__ == "__main__":
    unittest.main()

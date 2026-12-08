"""Offline tests"""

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


class Tracking:
    """POST /pause and /resume, as the skeleton service takes them, recorded"""

    def __init__(self):
        self.calls = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                outer.calls.append((time.time(), self.path, json.loads(body or b"{}")))
                data = json.dumps({"ok": True}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def paths(self):
        return [c[1].split("?")[0] for c in self.calls]

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class Slow(ps.StandIn):
    """The stand-in, taking a while to fit, and stoppable like the real engine"""

    def __init__(self, seconds=0.6, fail=False, block=False):
        self.seconds, self.fail, self.block = seconds, fail, block
        self.stopped, self.gate = False, threading.Event()

    def stop(self):
        self.stopped = True
        self.gate.set()

    def run(self, *a, **k):
        if self.block:
            self.gate.wait(10.0)
        else:
            time.sleep(self.seconds)
        if self.stopped:
            raise ps.Cancelled()
        if self.fail:
            raise ps.Plain("The body couldn't be fitted to the videos", "test")
        return super().run(*a, **k)


class LeaseTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        write_capture(os.path.join(self.dir.name, "captures", "c1"), time.time() - 10.0)
        self.tracking = Tracking()

    def tearDown(self):
        self.tracking.close()
        self.dir.cleanup()

    def jobs(self, engine):
        return ps.Jobs(self.dir.name, engine, gpu_free=lambda: 11.0, say=lambda *a: None, tracking=self.tracking.url, renew_s=0.1)

    def test_paused_renewed_and_resumed_around_a_job(self):
        jobs = self.jobs(Slow(0.6))
        jid = jobs.add({"capture": "c1", "live_step": "step_01.csv"})["id"]
        jobs.run(jobs.get(jid))
        self.assertEqual(jobs.get(jid)["state"], "done", jobs.get(jid).get("detail"))
        paths = self.tracking.paths()
        self.assertEqual(paths[0], "/pause")
        self.assertGreaterEqual(paths.count("/pause"), 4, "renewed while fitting")
        self.assertEqual(paths[-1], "/resume")
        self.assertIn("by=refine", self.tracking.calls[0][1])
        sent = [c[2] for c in self.tracking.calls if c[1].startswith("/pause")]
        self.assertEqual(sent[0]["job"], jid)
        self.assertIn("fitting", [s["stage_key"] for s in sent])
        self.assertEqual(jobs.get(jid)["tracking"], "resumed")

    def test_resumed_when_the_job_fails(self):
        jobs = self.jobs(Slow(0.2, fail=True))
        jid = jobs.add({"capture": "c1", "live_step": "step_01.csv"})["id"]
        jobs.run(jobs.get(jid))
        self.assertEqual(jobs.get(jid)["state"], "failed")
        self.assertEqual(self.tracking.paths()[-1], "/resume")

    def test_cancel_stops_the_step_and_resumes_at_once(self):
        engine = Slow(block=True)
        jobs = self.jobs(engine)
        jid = jobs.add({"capture": "c1", "live_step": "step_01.csv"})["id"]
        t = threading.Thread(target=jobs.run, args=(jobs.get(jid),))
        t.start()
        for _ in range(100):
            if jobs.get(jid).get("stage_key") == "fitting":
                break
            time.sleep(0.02)
        asked = time.time()
        self.assertTrue(jobs.cancel(jid)["ok"])
        t.join(5.0)
        self.assertEqual(jobs.get(jid)["state"], "cancelled")
        resumed = [c[0] for c in self.tracking.calls if c[1].startswith("/resume")]
        self.assertTrue(resumed and resumed[-1] - asked < 2.0, "tracking resumed within 2 s of the cancel")

    def test_without_the_pause_refining_doesnt_start(self):
        jobs = ps.Jobs(self.dir.name, Slow(0.1), gpu_free=lambda: 11.0, say=lambda *a: None,
                       tracking="http://127.0.0.1:9", renew_s=0.1)
        jid = jobs.add({"capture": "c1", "live_step": "step_01.csv"})["id"]
        jobs.run(jobs.get(jid))
        job = jobs.get(jid)
        self.assertEqual((job["state"], job["message"], job["tracking_paused"]), ("failed", "Live tracking couldn't be paused", False))
        self.assertTrue(job["tracking"].startswith("not paused"))

    def test_the_fields_for_the_refining_screen(self):
        jobs = self.jobs(Slow(0.5))
        jid = jobs.add({"capture": "c1", "live_step": "step_01.csv"})["id"]
        self.assertEqual(jobs.get(jid)["stages"], ["reading", "lining_up", "fitting", "saving"])
        seen = []
        t = threading.Thread(target=jobs.run, args=(jobs.get(jid),))
        t.start()
        while t.is_alive():
            j = jobs.get(jid)
            seen.append((j["state"], j.get("tracking_paused"), j.get("started_at")))
            time.sleep(0.05)
        self.assertIn(("running", True), [(a, b) for a, b, _ in seen], "paused while running")
        self.assertTrue(jobs.get(jid)["started_at"].startswith(time.strftime("%Y-")))
        self.assertFalse(jobs.get(jid)["tracking_paused"], "back on when done")
        self.assertEqual(jobs.status()["estimate"]["measured"], True)

    def test_cancel_returns_with_tracking_back_on(self):
        engine = Slow(block=True)
        jobs = self.jobs(engine)
        jid = jobs.add({"capture": "c1", "live_step": "step_01.csv"})["id"]
        t = threading.Thread(target=jobs.run, args=(jobs.get(jid),))
        t.start()
        for _ in range(100):
            if jobs.get(jid).get("stage_key") == "fitting":
                break
            time.sleep(0.02)
        res = jobs.cancel(jid)
        self.assertEqual((res["state"], res["tracking_paused"]), ("cancelled", False))
        self.assertEqual(self.tracking.paths()[-1], "/resume", "resumed before the cancel returned")
        t.join(5.0)

    def test_no_tracking_url_no_requests(self):
        jobs = ps.Jobs(self.dir.name, Slow(0.1), gpu_free=lambda: 11.0, say=lambda *a: None)
        jid = jobs.add({"capture": "c1", "live_step": "step_01.csv"})["id"]
        jobs.run(jobs.get(jid))
        self.assertEqual(jobs.get(jid)["state"], "done")
        self.assertEqual(self.tracking.calls, [])


class ReadyCheckTest(unittest.TestCase):
    """Tests the readiness check runs at most every CHECK_S"""

    def test_an_unfinished_installation_and_the_cache(self):
        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d, "RGBMoCapCLI.cmd"), "w").close()
            engine = ps.RGBMoCap(d)
            self.assertEqual(engine.check(now=100.0), (False, "RGB MoCap's installation isn't finished on this computer."))
            os.makedirs(os.path.join(d, "runtime"))
            open(os.path.join(d, "runtime", "python.exe"), "w").close()
            self.assertEqual(engine.check(now=100.0 + ps.CHECK_S - 1)[1], "RGB MoCap's installation isn't finished on this computer.",
                             "still the cached answer")
            self.assertNotEqual(engine.check(now=100.0 + ps.CHECK_S + 1)[1], "RGB MoCap's installation isn't finished on this computer.")


class TimeLimitTest(unittest.TestCase):
    def test_minutes_left_while_fitting(self):
        with tempfile.TemporaryDirectory() as d:
            write_capture(os.path.join(d, "captures", "c1"), time.time() - 10.0)
            jobs = ps.Jobs(d, Slow(0.2), gpu_free=lambda: 11.0, say=lambda *a: None)
            jid = jobs.add({"capture": "c1", "live_step": "step_01.csv"})["id"]
            jobs.run(jobs.get(jid))
            self.assertEqual(jobs.get(jid)["minutes_left"], 0.5, "written, then done")


if __name__ == "__main__":
    unittest.main()

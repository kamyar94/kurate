"""Offline tests"""

import csv
import http.client
import json
import math
import os
import sys
import tempfile
import time
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import postprocess as pp                 # noqa: E402
import postprocess_service as ps         # noqa: E402

ROOM_TO_KINECT = {"R": [[-0.99822, -0.01338, -0.05814], [0.00394, 0.95759, -0.28809], [0.05953, -0.28781, -0.95584]],
                  "t": [0.53073, -0.72537, 2.61138]}
CAMERAS = [
    {"name": "i phone 13 promax", "source": "phone:cb342fcc", "focal_px": 542.0, "size": [540, 720],
     "R": [[-0.93712, -0.052667, 0.345019], [-0.049757, -0.958285, -0.281435], [0.345463, -0.280912, 0.895391]],
     "p": [-0.229, 1.791, -1.513]},
    {"name": "Galaxy Note9", "source": "phone:e02f4ff4", "focal_px": 545.4, "size": [540, 720],
     "R": [[-0.950257, 0.182986, -0.252096], [-0.032849, -0.863647, -0.503013], [-0.309753, -0.469711, 0.826684]],
     "p": [0.838, 1.814, -1.485]},
]


def header():
    h = ["t", "floor_x", "floor_y", "floor_z", "floor_w"]
    for j in pp.KINECT_JOINTS:
        h += [f"{j}_x", f"{j}_y", f"{j}_z", f"{j}_state"]
    h += ["xr"] + [f"{d}_{c}" for d in ("head", "left", "right") for c in ("px", "py", "pz", "qx", "qy", "qz", "qw")]
    return h + ["trunk_flexion", "knee_left", "knee_right"]


def person_room(t):
    """A person standing 1 m in front of the board, swaying, joints in the board's room"""
    base = np.array([0.4 + 0.1 * math.sin(t), 0.0, 1.0])
    P = np.array([base + [0.0, 0.2 + 0.06 * k, 0.0] for k in range(25)])
    P[3] = base + [0.0, 1.62, 0.0]
    return P


def write_capture(folder, step_start, seconds=4.0, rate=20.0, offsets=(0.3, 0.1)):
    os.makedirs(folder, exist_ok=True)
    R, t = np.array(ROOM_TO_KINECT["R"]), np.array(ROOM_TO_KINECT["t"])
    cams = []
    for i, (c, off) in enumerate(zip(CAMERAS, offsets)):
        video, times = f"cam_{i + 1}.mp4", f"cam_{i + 1}_times.csv"
        open(os.path.join(folder, video), "wb").close()
        with open(os.path.join(folder, times), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame", "t"])
            for n in range(int((seconds - off) * 30)):
                w.writerow([n, step_start + off + n / 30.0])
        cams.append(dict(c, video=video, times=times))
    with open(os.path.join(folder, "head.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "x", "y", "z", "worn"])
        for n in range(int(seconds * 50)):
            tt = n / 50.0
            w.writerow([step_start + tt, *person_room(tt)[3], 1])
    rows = []
    for n in range(int(seconds * rate)):
        tt = n / rate
        K = person_room(tt) @ R.T + t
        r = [f"{tt:.5f}", "0.0106", "0.9604", "-0.2786", "1.375"]
        for k in range(25):
            r += [f"{K[k, 0]:.4f}", f"{K[k, 1]:.4f}", f"{K[k, 2]:.4f}", "2"]
        r += ["1"] + ["0"] * 21 + ["12.5", "3.0", "4.0"]
        rows.append(r)
    with open(os.path.join(folder, "step_01.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header())
        w.writerows(rows)
    manifest = {"format": pp.FORMAT, "step": {"tutorial": "t1", "step": 1, "start": step_start, "end": step_start + seconds},
                "cameras": cams, "room_to_kinect": ROOM_TO_KINECT, "head": "head.csv"}
    with open(os.path.join(folder, "manifest.json"), "w") as f:
        json.dump(manifest, f)
    return manifest


class CalibrationTest(unittest.TestCase):
    def project_room(self, cam, p):
        R, c = pp.nearest_rotation(np.array(cam["R"])), np.array(cam["p"])
        q = R.T @ (p - c)
        return np.array([cam["focal_px"] * q[0] / q[2] + cam["size"][0] / 2, cam["focal_px"] * q[1] / q[2] + cam["size"][1] / 2])

    def test_a_room_point_lands_on_the_same_pixel(self):
        m = {"cameras": CAMERAS}
        cal = pp.mamma_calibration(m)
        for i, cam in enumerate(CAMERAS):
            c = cal["cameras"][pp.clip_name(i)]
            K, E = np.array(c["intrinsic_matrix"]), np.array(c["extrinsics_matrix"])
            for p in ([0.4, 1.0, 1.0], [0.0, 0.0, 0.0], [0.7, 1.6, 0.5]):
                w = pp.ROOM_TO_ZUP @ np.array(p)
                q = E[:, :3] @ w + E[:, 3]
                pix = (K @ q)[:2] / q[2]
                self.assertLess(np.abs(pix - self.project_room(cam, np.array(p))).max(), 1e-6)
            R = E[:, :3]
            self.assertAlmostEqual(float(np.linalg.det(R)), 1.0, places=4)
            self.assertLess(np.abs(-R.T @ E[:, 3] - pp.ROOM_TO_ZUP @ np.array(cam["p"])).max(), 1e-9, "the camera's place")

    def test_the_world_is_z_up_with_the_floor_at_zero(self):
        self.assertEqual(list(pp.ROOM_TO_ZUP @ np.array([0.0, 1.0, 0.0])), [0.0, 0.0, 1.0])
        self.assertAlmostEqual(float(np.linalg.det(pp.ROOM_TO_ZUP)), 1.0)

    def test_a_bigger_video_scales_the_lens(self):
        cal = pp.mamma_calibration({"cameras": CAMERAS}, {"Galaxy Note9": (1080, 1440)})
        c = cal["cameras"]["camera_02"]
        self.assertEqual(c["image_size"], [1080, 1440])
        self.assertAlmostEqual(c["intrinsic_matrix"][0][0], 545.4 * 2)
        self.assertEqual(c["intrinsic_matrix"][0][2], 540.0)


class CaptureTest(unittest.TestCase):
    def test_the_common_window_and_each_cameras_offset(self):
        with tempfile.TemporaryDirectory() as d:
            m = write_capture(d, 1000.0, offsets=(0.3, 0.1))
            plan = pp.align_plan(d, pp.read_manifest(d))
            self.assertAlmostEqual(plan["start"], 1000.3, places=6)
            self.assertEqual([c["offset_s"] for c in plan["cameras"]], [0.0, 0.2])
            self.assertAlmostEqual(plan["cameras"][0]["fps_seen"], 30.0, places=1)

    def test_a_capture_with_one_camera_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            m = write_capture(d, 1000.0)
            m["cameras"] = m["cameras"][:1]
            with open(os.path.join(d, "manifest.json"), "w") as f:
                json.dump(m, f)
            with self.assertRaises(pp.CaptureError):
                pp.read_manifest(d)


class TakeTest(unittest.TestCase):
    """Tests that a step recorded again is refined with its own take's videos"""

    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        write_capture(self.d.name, 1000.0)
        self.m = pp.read_manifest(self.d.name)
        self.window = pp.align_plan(self.d.name, self.m)
        _, _, self.t, _ = pp.read_step_csv(os.path.join(self.d.name, "step_01.csv"))

    def tearDown(self):
        self.d.cleanup()

    def test_this_steps_own_videos_pass(self):
        pp.check_take(self.m, self.t, self.window)

    def test_a_trimmed_step_inside_the_videos_passes(self):
        self.m["step"]["start"] = 1001.0
        pp.check_take(self.m, self.t[self.t <= 2.5], self.window)

    def test_videos_from_another_take_are_refused(self):
        self.m["step"]["start"] = 1060.0
        with self.assertRaises(pp.CaptureError) as e:
            pp.check_take(self.m, self.t, self.window)
        self.assertIn("another take of this step", str(e.exception))

    def test_videos_covering_under_half_the_rows_are_refused(self):
        self.m["step"]["start"] = 1002.5                      # the videos cover the first 1.5 s of 3.95
        with self.assertRaises(pp.CaptureError):
            pp.check_take(self.m, self.t, self.window)

    def test_a_discarded_take_is_refused(self):
        self.m["discarded"] = True
        with self.assertRaises(pp.CaptureError) as e:
            pp.check_take(self.m, self.t, self.window)
        self.assertIn("discarded", str(e.exception))


BVH = """HIERARCHY
ROOT pelvis
{
  OFFSET 0 0 0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  JOINT spine1
  {
    OFFSET 0 10 0
    CHANNELS 3 Zrotation Xrotation Yrotation
    End Site
    {
      OFFSET 0 10 0
    }
  }
}
MOTION
Frames: 2
Frame Time: 0.0333333
100 90 0 0 0 0 0 0 0
100 90 0 90 0 0 0 0 0
"""


class BvhTest(unittest.TestCase):
    def test_positions_from_offsets_and_rotations(self):
        b = pp.read_bvh(BVH)
        self.assertEqual([j["name"] for j in b["joints"]], ["pelvis", "spine1"])
        P, names = pp.bvh_positions(b, scale=0.01)
        self.assertLess(np.abs(P[0, 1] - [1.0, 1.0, 0.0]).max(), 1e-9)
        self.assertLess(np.abs(P[1, 1] - [0.9, 0.9, 0.0]).max(), 1e-9, "turned 90 degrees about z: the spine points -x")
        self.assertEqual(ps.bvh_scale(b), 0.01)

    def test_a_root_with_position_channels_is_where_they_say(self):
        b = pp.read_bvh(BVH.replace("  OFFSET 0 0 0\n  CHANNELS 6", "  OFFSET 0 98 0\n  CHANNELS 6"))
        P, _ = pp.bvh_positions(b, scale=0.01)
        self.assertLess(np.abs(P[0, 0] - [1.0, 0.9, 0.0]).max(), 1e-9)

    def test_rgb_mocaps_y_up_export_is_turned_to_the_z_up_world(self):
        """The export is Y-up, the board's room"""
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "Person 1.bvh"), "w", encoding="utf-8") as f:
                f.write(BVH.replace("100 90 0 0 0 0 0 0 0", "10 90 100 0 0 0 0 0 0"))
            (P, names), = ps.read_export(d)
        self.assertEqual(names, ["pelvis", "spine1"])
        self.assertLess(np.abs(P[0, 0] - [0.1, -1.0, 0.9]).max(), 1e-9)
        room = P[0, 0] @ pp.ROOM_TO_ZUP
        self.assertLess(np.abs(room - [0.1, 0.9, 1.0]).max(), 1e-9)


SMPLX52 = ["pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2", "left_ankle", "right_ankle",
           "spine3", "left_foot", "right_foot", "neck", "left_collar", "right_collar", "head", "left_shoulder",
           "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist"] + \
          [f"{s}_{f}{i}" for s in ("left", "right") for f in ("index", "middle", "pinky", "ring", "thumb") for i in (1, 2, 3)]


class KinectMapTest(unittest.TestCase):
    def test_smplx_52_to_kinect_25(self):
        P = np.arange(len(SMPLX52) * 3, dtype=float).reshape(1, -1, 3)
        K = pp.kinect25(P, SMPLX52)
        idx = {n: i for i, n in enumerate(SMPLX52)}
        self.assertEqual(list(K[0, 0]), list(P[0, idx["pelvis"]]))
        self.assertEqual(list(K[0, 7]), list(P[0, idx["left_middle1"]]))
        self.assertEqual(list(K[0, 19]), list(P[0, idx["right_foot"]]))
        self.assertEqual(list(K[0, 20]), list((P[0, idx["spine3"]] + P[0, idx["neck"]]) / 2))

    def test_without_fingers_the_hands_follow_the_forearm(self):
        names = SMPLX52[:22]
        P = np.zeros((1, 22, 3))
        P[0, 18] = [0.0, 1.2, 0.0]       # left elbow
        P[0, 20] = [0.0, 0.95, 0.0]      # left wrist
        K = pp.kinect25(P, names)
        self.assertLess(np.abs(K[0, 7] - [0.0, 0.87, 0.0]).max(), 1e-9)

    def test_a_mixamo_rig_takes_its_foot_from_the_toe_base(self):
        names = ["Hips", "Spine1", "Spine2", "Neck", "Head", "LeftArm", "LeftForeArm", "LeftHand", "RightArm", "RightForeArm",
                 "RightHand", "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase", "RightUpLeg", "RightLeg", "RightFoot",
                 "RightToeBase", "Spine3"]
        P = np.arange(len(names) * 3, dtype=float).reshape(1, -1, 3)
        K = pp.kinect25(P, names)
        self.assertEqual(list(K[0, 14]), list(P[0, names.index("LeftFoot")]), "the ankle")
        self.assertEqual(list(K[0, 15]), list(P[0, names.index("LeftToeBase")]), "the foot")

    def test_rgb_mocaps_mixamo_export_maps_the_spine_and_shoulders(self):
        names = ("Hips LeftUpLeg LeftLeg LeftFoot LeftToeBase RightUpLeg RightLeg RightFoot RightToeBase Spine Spine1 Spine2 "
                 "Neck Head LeftShoulder LeftArm LeftForeArm LeftHand").split() +                 [f"LeftHand{f}{i}" for f in ("Thumb", "Index", "Middle", "Ring", "Pinky") for i in (1, 2, 3)] +                 "RightShoulder RightArm RightForeArm RightHand".split() +                 [f"RightHand{f}{i}" for f in ("Thumb", "Index", "Middle", "Ring", "Pinky") for i in (1, 2, 3)]
        P = np.arange(len(names) * 3, dtype=float).reshape(1, -1, 3)
        K = pp.kinect25(P, names)
        at = lambda n: list(P[0, names.index(n)])
        self.assertEqual(list(K[0, 0]), at("Hips"))
        self.assertEqual(list(K[0, 1]), at("Spine1"), "SpineMid")
        self.assertEqual(list(K[0, 20]), list((P[0, names.index("Spine2")] + P[0, names.index("Neck")]) / 2), "SpineShoulder")
        self.assertEqual(list(K[0, 4]), at("LeftArm"), "ShoulderLeft is the shoulder joint, not the collarbone")
        self.assertEqual(list(K[0, 8]), at("RightArm"))
        self.assertEqual(list(K[0, 7]), at("LeftHandMiddle1"))
        self.assertEqual(list(K[0, 14]), at("LeftFoot"), "the ankle")

    def test_a_missing_body_joint_is_said(self):
        with self.assertRaises(KeyError):
            pp.kinect25(np.zeros((1, 3, 3)), ["pelvis", "head", "neck"])


class AvatarJointsTest(unittest.TestCase):
    """Tests refined hips and spine base are matched to live's joints for the avatar"""

    def body(self):
        K = np.zeros((2, 25, 3))
        K[:, 0] = [0.0, 1.05, 0.0]                       # SMPL-X's pelvis
        K[:, 12], K[:, 16] = [0.06, 0.95, 0.0], [-0.06, 0.95, 0.0]
        K[:, 4], K[:, 8] = [0.17, 1.42, 0.0], [-0.17, 1.44, 0.0]
        K[:, 20], K[:, 1] = [0.0, 1.40, 0.02], [0.0, 1.20, 0.03]
        K[:, 13], K[:, 3] = [0.08, 0.53, 0.01], [0.0, 1.62, 0.02]
        return K

    def test_hips_spine_base_and_spine_as_live_makes_them(self):
        A = pp.avatar_joints(self.body())
        self.assertAlmostEqual(float(np.linalg.norm(A[0, 12] - A[0, 16])), pp.HIP_WIDEN * 0.12, places=9)
        np.testing.assert_allclose(A[0, 0], [0.0, 0.95, 0.0])
        np.testing.assert_allclose(A[0, 20], [0.0, 1.43, 0.0])
        np.testing.assert_allclose(A[0, 1], [0.0, 1.19, 0.0])

    def test_the_other_joints_stay(self):
        K = self.body()
        A = pp.avatar_joints(K)
        for j in (3, 4, 8, 14, 15, 18, 19):
            np.testing.assert_allclose(A[:, j], K[:, j])
        self.assertEqual(K[0, 0, 1], 1.05, "the input is left as it was")

    def test_a_standing_knee_moves_to_the_front_of_the_knee(self):
        K = self.body()
        K[:, 13], K[:, 14], K[:, 15] = [0.09, 0.53, -0.01], [0.08, 0.10, 0.0], [0.09, 0.03, 0.12]      # left leg, toes +z
        K[:, 17], K[:, 18], K[:, 19] = [-0.09, 0.53, -0.01], [-0.08, 0.10, 0.0], [-0.09, 0.03, 0.12]
        A = pp.avatar_joints(K)
        move = A[0, 13] - K[0, 13]
        self.assertAlmostEqual(float(A[0, 13, 2] - (A[0, 12, 2] + A[0, 14, 2]) / 2), pp.KNEE_AHEAD_MIN, delta=0.005,
                               msg="KNEE_AHEAD_MIN in front of the hip-to-ankle line")
        self.assertGreater(move[2], 0.055, "forward, toward the toes, from 1 cm behind the line")
        self.assertLess(move[0], -0.02, "inward, toward the leg's own line")
        self.assertGreater(A[0, 17, 0] - K[0, 17, 0], 0.02, "the right knee inward too")
        self.assertGreater(A[0, 17, 2], K[0, 17, 2] + 0.055)

    def test_a_squatting_knee_isnt_moved_forward(self):
        """A knee already well in front of its hip-to-ankle line keeps its bend"""
        K = self.body()
        K[:, 12], K[:, 16] = [0.06, 0.45, -0.25], [-0.06, 0.45, -0.25]
        K[:, 13], K[:, 14], K[:, 15] = [0.10, 0.45, 0.20], [0.08, 0.10, 0.0], [0.09, 0.03, 0.12]
        K[:, 17], K[:, 18], K[:, 19] = [-0.10, 0.45, 0.20], [-0.08, 0.10, 0.0], [-0.09, 0.03, 0.12]
        A = pp.avatar_joints(K)
        self.assertAlmostEqual(float(np.linalg.norm(A[0, 13] - K[0, 13])), pp.KNEE_IN, delta=0.002)

    def test_a_knee_far_behind_its_line_moves_at_most_knee_move_max(self):
        """test_3 at 8 to 9 s"""
        K = self.body()
        K[:, 13], K[:, 14], K[:, 15] = [0.09, 0.53, -0.30], [0.08, 0.10, 0.0], [0.09, 0.03, 0.12]
        K[:, 17], K[:, 18], K[:, 19] = [-0.09, 0.53, 0.0], [-0.08, 0.10, 0.0], [-0.09, 0.03, 0.12]
        A = pp.avatar_joints(K)
        self.assertAlmostEqual(float(np.linalg.norm(A[0, 13] - K[0, 13])), np.hypot(pp.KNEE_MOVE_MAX, pp.KNEE_IN), delta=0.002)

    def test_feet_facing_the_other_way_still_put_the_knee_on_the_toes_side(self):
        K = self.body()
        K[:, 13], K[:, 14], K[:, 15] = [0.09, 0.53, 0.0], [0.08, 0.10, 0.0], [0.09, 0.03, -0.12]
        K[:, 17], K[:, 18], K[:, 19] = [-0.09, 0.53, 0.0], [-0.08, 0.10, 0.0], [-0.09, 0.03, -0.12]
        A = pp.avatar_joints(K)
        self.assertAlmostEqual(float(A[0, 13, 2]), -pp.KNEE_AHEAD_MIN, delta=0.005)

    def test_a_job_writes_the_avatars_joints(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as d:
            names = ["pelvis", "left_hip", "right_hip"]
            with mock.patch.object(ps, "read_export", return_value=[(np.zeros((3, 3, 3)), names)]), \
                    mock.patch.object(pp, "kinect25", return_value=self.body()), \
                    mock.patch.object(ps.RGBMoCap, "call", return_value={}):
                engine = ps.RGBMoCap.__new__(ps.RGBMoCap)
                people = engine.run(d, ["a.mp4"], "cal.json", None, None, None, None)
        np.testing.assert_allclose(people[0][0, 0], [0.0, 0.95, 0.0])
        self.assertAlmostEqual(float(np.linalg.norm(people[0][0, 12] - people[0][0, 16])), pp.HIP_WIDEN * 0.12, places=9)


class StepRowsTest(unittest.TestCase):
    def test_back_in_the_kinects_space_at_each_rows_time(self):
        with tempfile.TemporaryDirectory() as d:
            write_capture(d, 1000.0)
            header, rows, t, J = pp.read_step_csv(os.path.join(d, "step_01.csv"))
            R, tt = np.array(ROOM_TO_KINECT["R"]), np.array(ROOM_TO_KINECT["t"])
            frames = np.array([(person_room(x - 1000.0) @ pp.ROOM_TO_ZUP.T) for x in 1000.5 + np.arange(60) / 30.0])
            K = pp.zup_to_kinect(frames, ROOM_TO_KINECT)
            self.assertLess(np.abs(K[0] - (person_room(0.5) @ R.T + tt)).max(), 1e-9)
            out, rep = pp.to_step_rows(header, rows, t, J, K, 1000.0, 1000.5)
            self.assertEqual(rep["rows"], len(rows))
            inside = [(r, o) for r, o, x in zip(rows, out, t) if 0.5 <= x <= 0.5 + 59 / 30.0]
            self.assertEqual(rep["replaced"], len(inside))
            self.assertLess(rep["live_median_cm"], 1.0)
            self.assertEqual(out[0], rows[0], "before the window: as recorded")
            self.assertEqual(out[-1][-3:], rows[-1][-3:], "the angles and the rest as recorded")


class ServiceTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.data = self.dir.name
        write_capture(os.path.join(self.data, "captures", "t1_step1"), time.time() - 10.0)
        self.jobs = ps.Jobs(self.data, ps.StandIn(), gpu_free=lambda: 9.0, say=lambda *a: None)
        self.server = ps.serve(self.jobs, 0)
        import threading
        threading.Thread(target=self.jobs.loop, daemon=True).start()
        self.c = http.client.HTTPConnection("127.0.0.1", self.server.server_address[1], timeout=5)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.dir.cleanup()

    def call(self, method, path, body=None):
        self.c.request(method, path, body=None if body is None else json.dumps(body).encode())
        r = self.c.getresponse()
        data = r.read()
        return r.status, (json.loads(data) if r.getheader("Content-Type") == "application/json" else data)

    def test_a_step_through_the_queue(self):
        code, st = self.call("GET", "/status")
        self.assertEqual((code, st["available"], st["engine"], st["real"]), (200, True, "stand-in", False))
        code, res = self.call("POST", "/jobs", {"capture": "t1_step1", "live_step": "step_01.csv", "tutorial": "t1", "step": 1})
        self.assertTrue(res["ok"], res)
        for _ in range(100):
            code, job = self.call("GET", f"/jobs/{res['id']}")
            if job["state"] in ("done", "failed"):
                break
            time.sleep(0.05)
        self.assertEqual(job["state"], "done", job.get("message"))
        self.assertGreater(job["report"]["replaced"], 40)
        self.assertLess(job["report"]["live_median_cm"], 3.0, "the stand-in is the live record smoothed")
        self.assertIn("head_median_cm", job["report"])
        code, csv_bytes = self.call("GET", f"/jobs/{res['id']}/result")
        lines = csv_bytes.decode().splitlines()
        self.assertEqual(lines[0].split(","), header())
        code, all_jobs = self.call("GET", "/jobs")
        self.assertEqual(len(all_jobs["jobs"]), 1)

    def test_a_capture_outside_the_captures_folder_is_refused(self):
        for bad in ("../t1_step1", "nope", ""):
            code, res = self.call("POST", "/jobs", {"capture": bad, "live_step": "step_01.csv"})
            self.assertFalse(res["ok"])
        code, res = self.call("POST", "/jobs", {"capture": "t1_step1", "live_step": "..\\manifest.json"})
        self.assertFalse(res["ok"])

    def test_a_broken_capture_fails_with_its_reason(self):
        os.remove(os.path.join(self.data, "captures", "t1_step1", "manifest.json"))
        code, res = self.call("POST", "/jobs", {"capture": "t1_step1", "live_step": "step_01.csv"})
        for _ in range(100):
            code, job = self.call("GET", f"/jobs/{res['id']}")
            if job["state"] in ("done", "failed"):
                break
            time.sleep(0.05)
        self.assertEqual(job["state"], "failed")
        self.assertIn("manifest", job["message"])

    def test_a_step_whose_rows_are_outside_the_videos_fails_as_another_take(self):
        start = pp.read_manifest(os.path.join(self.data, "captures", "t1_step1"))["step"]["start"]
        code, res = self.call("POST", "/jobs", {"capture": "t1_step1", "live_step": "step_01.csv",
                                                "rows_start_unix": start + 600.0})
        for _ in range(100):
            code, job = self.call("GET", f"/jobs/{res['id']}")
            if job["state"] in ("done", "failed"):
                break
            time.sleep(0.05)
        self.assertEqual(job["state"], "failed")
        self.assertEqual(job["message"], "The videos found are from another take of this step")


class QueueTest(unittest.TestCase):
    def test_a_running_job_is_queued_again_after_a_restart_and_a_queued_one_can_be_cancelled(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "captures"))
            with open(os.path.join(d, "jobs.json"), "w") as f:
                json.dump([{"id": "a", "state": "running", "times": {}}, {"id": "b", "state": "queued", "times": {}}], f)
            jobs = ps.Jobs(d, ps.StandIn(), say=lambda *a: None)
            self.assertEqual(jobs.get("a")["state"], "queued")
            self.assertTrue(jobs.cancel("b")["ok"])
            self.assertEqual(jobs.get("b")["state"], "cancelled")

    def test_without_rgb_mocap_the_button_stays_grey_and_says_why(self):
        ok, why = ps.RGBMoCap(r"C:\no\such\folder").check()
        self.assertFalse(ok)
        self.assertIn("not installed", why)


class ReadyTest(unittest.TestCase):
    """Tests the readiness check does not say ok before the environment exists"""

    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.root = self.d.name

    def tearDown(self):
        self.d.cleanup()

    def install_mamma(self):
        os.makedirs(os.path.join(self.root, "runtime_mamma", "9870e4-ab12"))
        open(os.path.join(self.root, "runtime_mamma", "9870e4-ab12", "ready.json"), "w").close()

    def test_without_mammas_environment_it_is_not_ready(self):
        ok, why = ps.ready_answer({"ok": True, "runtime": "verified", "missing_models": []}, self.root)
        self.assertFalse(ok)
        self.assertIn("environment", why)

    def test_only_the_models_a_manual_calibration_never_loads_may_be_missing(self):
        self.install_mamma()
        res = {"ok": True, "missing_models": ["Scene Camera / VGGT-Omega 512", "Scene Gravity / GeoCalib"]}
        self.assertEqual(ps.ready_answer(res, self.root), (True, "RGB MoCap's multi-camera model is ready."))

    def test_a_missing_model_it_needs_is_named(self):
        self.install_mamma()
        ok, why = ps.ready_answer({"ok": True, "missing_models": ["MAMMA Person Detection / YOLO12x"]}, self.root)
        self.assertFalse(ok)
        self.assertIn("YOLO12x", why)

    def test_a_failed_check_is_not_ready(self):
        self.install_mamma()
        self.assertFalse(ps.ready_answer({"ok": False}, self.root)[0])


class ShortClipTest(unittest.TestCase):
    """Tests that a clip with a slightly different frame count than the window still lines up"""

    def test_a_person_one_frame_short_of_the_window_is_used(self):
        class OneShort(ps.StandIn):
            def run(self, *a):
                return [P[:-1] for P in super().run(*a)]
        with tempfile.TemporaryDirectory() as d:
            write_capture(os.path.join(d, "captures", "t1_step1"), time.time() - 10.0)
            jobs = ps.Jobs(d, OneShort(), gpu_free=lambda: 9.0, say=lambda *a: None)
            res = jobs.add({"capture": "t1_step1", "live_step": "step_01.csv", "tutorial": "t1", "step": 1})
            job = jobs.get(res["id"])
            jobs.run(job)
            self.assertEqual(job["state"], "done", job.get("detail"))
            self.assertGreater(job["report"]["replaced"], 40)


class SaveTest(unittest.TestCase):
    """Tests the worker survives a job file held open while swapped, and the service keeps running"""

    def setUp(self):
        from unittest import mock
        self.mock = mock
        self.d = tempfile.TemporaryDirectory()
        write_capture(os.path.join(self.d.name, "captures", "t1_step1"), time.time() - 10.0)
        self.jobs = ps.Jobs(self.d.name, ps.StandIn(), gpu_free=lambda: 9.0, say=lambda *a: None)
        self.real_replace = os.replace

    def tearDown(self):
        self.d.cleanup()

    def test_a_swap_refused_for_a_moment_is_tried_again(self):
        tries = []

        def replace(a, b):
            tries.append(a)
            if len(tries) < 3:
                raise PermissionError(5, "Access is denied")
            return self.real_replace(a, b)
        self.jobs.jobs.append({"id": "x", "state": "queued"})
        with self.mock.patch.object(ps.os, "replace", side_effect=replace):
            self.assertTrue(self.jobs.save())
        self.assertEqual(len(tries), 3)
        with open(self.jobs.path, encoding="utf-8") as f:
            self.assertEqual(json.load(f)[-1]["id"], "x")

    def test_a_job_finishes_while_every_save_is_refused(self):
        res = self.jobs.add({"capture": "t1_step1", "live_step": "step_01.csv", "tutorial": "t1", "step": 1})
        job = self.jobs.get(res["id"])
        def replace(a, b):
            if os.path.basename(b) == "jobs.json":
                raise PermissionError(5, "Access is denied")
            return self.real_replace(a, b)
        with self.mock.patch.object(ps, "SAVE_RETRY_S", 0.05), self.mock.patch.object(ps.os, "replace", side_effect=replace):
            self.jobs.run(job)
        self.assertEqual(job["state"], "done", job.get("detail"))

    def test_the_result_csv_waits_out_a_refused_swap(self):
        tries = []

        def replace(a, b):
            tries.append(b)
            if len(tries) < 3:
                raise PermissionError(5, "Access is denied")
            return self.real_replace(a, b)
        out = os.path.join(self.d.name, "out.csv")
        with self.mock.patch.object(pp.os, "replace", side_effect=replace):
            pp.write_step_csv(out, ["t", "x"], [["0.0", "1.0"]])
        self.assertEqual(len(tries), 3)
        with open(out, encoding="utf-8") as f:
            self.assertEqual(f.read().splitlines(), ["t,x", "0.0,1.0"])

    def test_the_worker_carries_on_after_a_job_raises(self):
        a = self.jobs.add({"capture": "t1_step1", "live_step": "step_01.csv", "tutorial": "t1", "step": 1})["id"]
        b = self.jobs.add({"capture": "t1_step1", "live_step": "step_01.csv", "tutorial": "t1", "step": 1})["id"]
        real_run, calls = self.jobs.run, []

        def run(job):
            calls.append(job["id"])
            if job["id"] == a:
                job["state"] = "running"
                raise RuntimeError("boom")
            return real_run(job)
        import threading
        with self.mock.patch.object(self.jobs, "run", side_effect=run):
            threading.Thread(target=self.jobs.loop, daemon=True).start()
            for _ in range(200):
                if self.jobs.get(b)["state"] == "done":
                    break
                time.sleep(0.05)
        self.assertEqual(self.jobs.get(a)["state"], "failed")
        self.assertEqual(self.jobs.get(b)["state"], "done")


class Utf8OutputTest(unittest.TestCase):
    """Tests UTF-8 output from RGB MoCap is read correctly"""

    def test_rgb_mocaps_utf8_output_is_read(self):
        with tempfile.TemporaryDirectory() as root:
            with open(os.path.join(root, "emit.py"), "w", encoding="utf-8") as f:
                f.write("import sys\n"
                        "sys.stderr.buffer.write('fitting \\u00cf \\u2500\\n'.encode('utf-8'))\n"
                        "sys.stdout.buffer.write('step \\u00cf \\u2026 done\\n{\"ok\": true}\\n'.encode('utf-8'))\n")
            with open(os.path.join(root, "RGBMoCapCLI.cmd"), "w", encoding="utf-8") as f:
                f.write(f'@"{sys.executable}" "{os.path.join(root, "emit.py")}" %*\n')
            engine = ps.RGBMoCap(root)
            self.assertEqual(engine.call(["check"], lambda *a: None), {"ok": True})


class FfmpegTest(unittest.TestCase):
    """Tests falling back to RGB MoCap's own ffmpeg when none is on PATH"""

    def setUp(self):
        self.root = tempfile.mkdtemp()
        from unittest import mock
        self.mock = mock

    def bundled(self):
        os.makedirs(os.path.join(self.root, "tools", "bin"))
        path = os.path.join(self.root, "tools", "bin", "ffmpeg.exe")
        open(path, "wb").close()
        return path

    def test_the_one_given_is_used(self):
        self.bundled()
        self.assertEqual(ps.find_ffmpeg(r"C:	oolsfmpeg.exe", self.root), r"C:	oolsfmpeg.exe")

    def test_without_one_on_path_rgb_mocaps_own_is_used(self):
        path = self.bundled()
        with self.mock.patch.object(ps.shutil, "which", return_value=None):
            self.assertEqual(ps.find_ffmpeg("", self.root), path)

    def test_one_on_path_is_preferred(self):
        self.bundled()
        with self.mock.patch.object(ps.shutil, "which", return_value=r"C:fmpegfmpeg.exe"):
            self.assertEqual(ps.find_ffmpeg("", self.root), "ffmpeg")

    def test_with_none_anywhere_the_name_is_kept(self):
        with self.mock.patch.object(ps.shutil, "which", return_value=None):
            self.assertEqual(ps.find_ffmpeg("", self.root), "ffmpeg")


def bends(tt):
    return 1.6 - 0.35 * (1 - np.cos(2 * np.pi * np.clip(tt - 0.5, 0, 3) / 3)) - 0.35 * (1 - np.cos(2 * np.pi * np.clip(tt - 6.0, 0, 3) / 3))


def capped_rows(seconds=12.0, holds=((2.0, 0.6), (3.4, 0.5), (7.0, 0.7), (8.1, 0.45))):
    real, t = [0.0], 0.0
    while t < seconds:
        hold = next((h for h in holds if h[0] <= t < h[0] + h[1]), None)
        t += 0.45 if hold else 0.055
        real.append(t)
    real = np.array(real)
    saved = np.r_[0.0, np.cumsum(np.minimum(np.diff(real), 0.2))]
    return real, saved


class RowTimesTest(unittest.TestCase):
    """Tests finding each row's real time when the recorder lost time at gaps"""

    def head(self, start):
        ht = start - 1.0 + np.arange(0, 16.0, 1 / 16.0)
        return ht, bends(ht - start)

    def rows(self, saved, real, unix=False):
        h = header() + (["unix"] if unix else [])
        rows = []
        for s, r in zip(saved, real):
            row = [f"{s:.5f}"] + ["0"] * (len(header()) - 1)
            row[h.index("xr")] = "1"
            row[h.index("head_py")] = f"{bends(r) + 0.02:.4f}"
            rows.append(row + ([f"{1000.0 + r:.4f}"] if unix else []))
        return h, rows

    def test_the_rows_real_times_from_the_headset_log(self):
        real, saved = capped_rows()
        h, rows = self.rows(saved, real)
        times, info = pp.row_times(h, rows, saved, 1000.0, self.head(1000.0))
        self.assertEqual(info["method"], "headset", info)
        self.assertGreater(info["lost_s"], 1.0)
        moving = np.abs(np.gradient(bends(real), real)) > 0.2
        self.assertLess(np.abs(times - (1000.0 + real))[moving].max(), 0.04, "within a frame while the head moves")
        self.assertLess(info["match_cm"], 1.0)

    def test_the_trainers_own_times_come_first(self):
        real, saved = capped_rows()
        h, rows = self.rows(saved, real, unix=True)
        times, info = pp.row_times(h, rows, saved, 1000.0, self.head(1000.0))
        self.assertEqual(info["method"], "saved")
        self.assertLess(np.abs(times - (1000.0 + real)).max(), 1e-3)

    def test_nothing_capped_or_no_headset_keeps_the_saved_clock(self):
        real = np.arange(0, 12, 0.05)
        h, rows = self.rows(real, real)
        times, info = pp.row_times(h, rows, real, 1000.0, self.head(1000.0))
        self.assertEqual((info["method"], info["capped_rows"]), ("stamped", 0))
        real, saved = capped_rows()
        h, rows = self.rows(saved, real)
        times, info = pp.row_times(h, rows, saved, 1000.0, None)
        self.assertEqual(info["method"], "stamped")
        self.assertLess(np.abs(times - (1000.0 + saved)).max(), 1e-9)

    def test_a_headset_that_doesnt_match_keeps_the_saved_clock(self):
        real, saved = capped_rows()
        h, rows = self.rows(saved, real)
        ht, hy = self.head(1000.0)
        times, info = pp.row_times(h, rows, saved, 1000.0, (ht, hy[::-1].copy()))   # another person's head
        self.assertEqual(info["method"], "stamped")
        self.assertIn("match_cm", info)

    def test_the_fits_lag_behind_the_headset(self):
        start = 1000.0
        times = start + np.arange(0, 12, 1 / 30)
        ht, hy = self.head(start)
        head_at = lambda ts: np.stack([np.zeros(len(ts)), np.interp(ts, ht, hy, left=np.nan, right=np.nan), np.full(len(ts), 2.0)], 1)
        fit = head_at(times - 0.11) + [0.03, -0.05, 0.08]
        self.assertAlmostEqual(pp.fit_lag(times, fit, head_at), 0.11, delta=0.006)
        noisy = fit + np.random.default_rng(1).normal(0, 0.2, fit.shape)
        self.assertEqual(pp.fit_lag(times, noisy, head_at), 0.0, "a loose match moves nothing")
        self.assertEqual(pp.fit_lag(times, fit, lambda ts: None), 0.0, "no headset log")


class ExportTest(unittest.TestCase):
    """Tests that Refine exports the fit as it is, without floor and foot-lock correction"""

    def test_no_correction_and_the_initial_result_exported(self):
        with tempfile.TemporaryDirectory() as d:
            calls = []
            eng = ps.RGBMoCap(d)
            eng.call = lambda args, log, cwd=None: calls.append(list(args)) or {}
            import unittest.mock as mock
            with mock.patch.object(ps, "read_export", return_value=[(np.zeros((3, 52, 3)), ["Hips"] * 52)]), \
                    mock.patch.object(pp, "kinect25", return_value=np.zeros((3, 25, 3))):
                eng.run(d, ["a.mp4", "b.mp4"], "calibration.json", {}, d, {}, lambda *a: None)
            self.assertEqual([c[0] for c in calls], ["reconstruct", "export"])
            export = calls[1]
            self.assertEqual(export[export.index("--result") + 1], "initial")


class RetimeStepTest(unittest.TestCase):
    def test_a_saved_step_gets_its_rows_real_times(self):
        import retime_step
        real, saved = capped_rows()
        with tempfile.TemporaryDirectory() as d:
            cap = os.path.join(d, "capture")
            write_capture(cap, 1000.0, seconds=14.0)
            with open(os.path.join(cap, "head.csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["t", "x", "y", "z", "worn"])
                for tt in np.arange(-1.0, 15.0, 1 / 16.0):
                    w.writerow([1000.0 + tt, 0.4, bends(tt), 1.0, 1])
            tut = os.path.join(d, "tutorial")
            os.makedirs(os.path.join(tut, "steps"))
            h, rows = RowTimesTest.rows(None, saved, real)
            with open(os.path.join(tut, "steps", "step_01.csv"), "w", newline="") as f:
                csv.writer(f, lineterminator="\n").writerows([h] + rows)
            with open(os.path.join(tut, "tutorial.json"), "w") as f:
                json.dump({"steps": [{"framesFile": "steps/step_01.csv", "kept_from_unix": 1000.0}]}, f)
            said = []
            info = retime_step.retime(tut, 1, cap, write=False, say=said.append)
            self.assertEqual(info["method"], "headset")
            with open(os.path.join(tut, "steps", "step_01.csv")) as f:
                self.assertNotIn("unix", f.readline(), "a dry run writes nothing")
            retime_step.retime(tut, 1, cap, write=True, say=said.append)
            h2, rows2, t2, _ = pp.read_step_csv(os.path.join(tut, "steps", "step_01.csv"))
            self.assertEqual(h2[-1], "unix")
            self.assertEqual([r[:-1] for r in rows2], rows, "the rows as they were, the real time beside them")
            self.assertEqual(len([n for n in os.listdir(os.path.join(tut, "steps")) if ".before_retime_" in n]), 1)
            self.assertIsNone(retime_step.retime(tut, 1, cap, write=True, say=said.append), "done once")


if __name__ == "__main__":
    unittest.main()

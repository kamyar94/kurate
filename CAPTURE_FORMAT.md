# Capture of a teaching step (format "xre-capture-1")

While a teaching step is recorded, the camera service (kamera) saves the video of every fixed camera beside the live
step, one folder per step, and serves it at `/recordings/<id>/`. The Refine service (`postprocess_service.py`) reads
the folder as described here; anything else in it is ignored.

## Folder

```
<tutorial id>_step<NN>/
  manifest.json                  written last, once every video is ready
  cam_1.mp4, cam_1_times.csv     one pair per fixed camera (the phones and the Kinect's colour camera)
  cam_2.mp4, cam_2_times.csv
  ...
  head.csv                       the headset reader's head, when the headset was worn
```

The live step CSV comes with the job (`live_step_csv`) and is saved beside them as `step.csv`.

## manifest.json

```json
{
  "format": "xre-capture-1",
  "state": "done",
  "step": {"tutorial": "<tutorial id>", "step": 2, "start": 1700000000.237, "end": 1700000026.566},
  "cameras": [
    {"name": "Phone 1", "source": "phone:1a2b3c4d", "video": "cam_1.mp4", "times": "cam_1_times.csv",
     "size": [540, 720], "focal_px": 545.4, "video_size": [1080, 1440],
     "R": [[...], [...], [...]], "p": [0.838, 1.814, -1.485]}
  ],
  "room_to_kinect": {"R": [[...], [...], [...]], "t": [0.53, -0.725, 2.611]},
  "recorded": {"start": 1699999999.9, "end": 1700000027.0, "id": "<recording id>", "label": ""},
  "head": "head.csv"
}
```

| Field | Meaning |
|---|---|
| `format` | always `"xre-capture-1"`; another value is refused |
| `state` | `"done"` once the folder is complete; until then the service waits (up to 30 minutes) |
| `step.start`, `step.end` | the laptop clock (seconds since 1970) when the step's recording started and ended; row `t` of the step CSV counts from `step.start` |
| `cameras` | each fixed camera as the skeleton service's `GET /cameras_room` gave it when the step started |
| `cameras[].R` | the camera's axes (x right, y down, z ahead) in the floor board's room |
| `cameras[].p` | the camera's centre in the board's room (metres) |
| `cameras[].size`, `focal_px` | the picture size and focal length those numbers belong to; the focal length is scaled to the video's own width |
| `cameras[].video_size` | optional: the video's size, used when the clip itself can't be probed |
| `room_to_kinect` | the board's room to the Kinect's space (`p_kinect = R p_room + t`), so the result lands in the step CSV's space |
| `recorded.id` | the take the videos belong to; `retime_step.py` checks it against the step's take |
| `discarded` | optional: `true` when the step was recorded again; such a capture is refused |
| `head` | optional: the head file; it picks the teacher when several people are in view and gives the head check in the report |

A camera is used only when it has `name`, `video`, `times`, `size`, `focal_px`, `R` and `p`, and both of its files
exist. At least two usable cameras are needed. Only cameras placed from the floor board are useful; leave out the rest.

## The videos

- **Fixed cameras only, the whole step.** Start before the step starts and stop after it ends: the window all cameras
  cover is used.
- **Upright**, as the camera service shows the picture (the orientation `size` belongs to), with **no lens distortion
  correction applied or needed**. The fit assumes pinhole cameras.
- **Rate and size:** 30 frames a second where the phone allows it, at least 720 pixels on the short side, at the
  phone's native resolution when possible. More pixels help the fit; it works within 1920 by 1080.
- **H.264 MP4.** The frame timestamps inside the file follow the times file (frame n at `t[n] - t[0]` seconds); a
  constant or variable rate both work.
- **Exposure:** a fixed exposure helps (no flicker under room lights); no beauty filters or stabilisation.

## The times files

`cam_N_times.csv` has one row per video frame, in order:

```
frame,t
0,1700000000.912
1,1700000000.945
```

`t` is the **laptop clock** when the frame was taken, as near as the camera service knows it: for a phone, its capture
time moved to the laptop clock by the offset the camera service measures; for the Kinect, the bridge's frame time. An
error of more than about 30 ms between cameras blurs quick moves.

## head.csv

```
t,x,y,z,worn
1700000000.020,0.41210,1.62034,1.05517,1
```

The headset reader's head in the board's room (`/devices` `hmd` `p`), about 50 rows a second, on the laptop clock.
Rows whose `worn` is not `1` (or `true`) are left out.

## The live step CSV

The trainer's step file (`"xre-recording-1"`): the header starts with `t`, and each row holds `t` (seconds from
`step.start`) in column 0 and the Kinect's 25 joints from column 5, four columns a joint (x, y, z, tracking state), in
the Kinect v2 joint order. An optional `unix` column gives each row's real laptop time. The `head_py` and `xr` columns,
when present, let the service re-time rows whose gaps the recorder capped. The refined step keeps this layout.

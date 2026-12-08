# kurate

The Refine service of the Lift Trainer: it reworks the motion of a recorded teaching step from the cameras' saved
videos with a multi-camera body fit on the GPU computer.

Part of [konstruct](https://github.com/kamyar94/konstruct); it lives at `Quest3/03_Tools/PostProcess` there.

## What it does

A teaching step is recorded live: the trainer's step CSV holds the 25 Kinect joints of every row, fused in real time
from the Kinect and the phones. Refine processes the same step again from the cameras' videos with RGB MoCap's
multi-camera model (MAMMA, which fits one SMPL-X body to every view at once) and gives it back in the step's own
format. The teacher then chooses which motion the step keeps.

Each job (`postprocess_service.py`, port 8495, on the GPU computer) runs these stages:

1. **Fetch.** For a recording id, the step's capture is downloaded from the camera service's `/recordings/<id>/`
   (see `CAPTURE_FORMAT.md`). Partial files are resumed, and the job waits up to 30 minutes for the manifest's
   `"state": "done"`.
2. **Read.** The capture is checked and each row's real time is worked out: from the step CSV's `unix` column, else
   re-timed from the headset log where the recorder capped a gap at 0.2 s. Videos from another take of the step (their
   common window covers less than half of the step) or a discarded take are refused.
3. **Line up.** FFmpeg cuts every video to the window all cameras cover and resamples it to 30 frames a second
   (`camera_01.mp4` onwards).
4. **Calibration.** The cameras' placements from the floor board become RGB MoCap's manual camera file: a Z-up world
   (the board room turned, floor at Z = 0), OpenCV camera axes, world to camera, lens scaled to the video. No camera
   estimation runs.
5. **Wait for the GPU** until `--min-free-gb` (7 GB) is free beside the skeleton service.
6. **Fit.** `RGBMoCapCLI.cmd reconstruct --model mamma --calibration ...`, then `export --result initial --format bvh`.
7. **Back to the step.** The BVH joints are mapped to the Kinect's 25 joints in the avatar's conventions and taken into
   the Kinect's space. The teacher is the person whose head stays nearest the headset; the fit is lined up with the
   headset by its measured lag. Each row's joints are written at the row's real time; rows outside the window and all
   other columns stay as recorded.
8. **Report** (`report.json`): rows replaced, distance from the live joints and of the head from the headset (median
   and 95th percentile), the row clock and the camera lag.

While a job runs, live tracking on the skeleton service is paused (`POST /pause?by=refine&seconds=30` on
`--tracking`, renewed every 10 s, then `POST /resume`). If the Refine service stops renewing, tracking resumes by itself
within 30 s, and no pause lasts longer than 4 hours. Jobs run one at a time, in order; a job that was running when the
service stopped is queued again at the next start.

## Using Refine from the trainer

- **Before you start.** The Refine tab's chip says **Lab computer ready** when Refine can run; **Not answering** or
  **Not available** come with the reason under them. Only steps recorded with the phones' own video can be refined;
  others show **No videos**. Nobody should use the headset while steps refine, because live tracking is paused.
- **Refining.** On the laptop's main menu, open **Refine**, pick a tutorial and tick the steps (**Select all that can be
  refined** ticks every step with videos), then press **Refine N steps**. Steps run one at a time; the **Refining**
  screen shows the stage, the percentage and the time left. A step waiting for another shows its place in line.
- **Stopping.** **Cancel Refining**, or **Stop refining** on the Refining screen, stops the step at once; live tracking
  is back on before the screen closes.
- **When it fails.** The step keeps its recorded motion, shows **Failed** with a one-line reason and offers
  **Try again**.
- **Checking.** Finished steps show **To check**. **Check** plays the recorded and the refined motion side by side
  (**Play both**), or each alone. **Use refined** makes the step play the refined motion; **Keep recorded** keeps the
  recorded one and the refined motion stays as **Refined, not used**. **Use recorded instead** and **Use refined**
  switch back later.
- **How long.** About 20 minutes for a 15-second step: roughly 6 minutes, plus just under a minute for each second of
  the step. The tab shows its estimate before you start.
- **Good to know.** Refine runs only when asked. A step recorded again uses its newest take. Keep the laptop awake while
  steps refine: the GPU computer's services are started from the laptop, and closing it stops them.

## Requirements

- Windows 10 or 11, Python 3.11, and the package `numpy`.
- On the GPU computer: an NVIDIA GPU (`nvidia-smi` is read for free memory), with about 7 GB free beside the skeleton
  service.
- RGB MoCap (default folder `D:\RGBMoCap`) with its MAMMA environment installed (`runtime_mamma\<id>\ready.json`) and
  its models. RGB MoCap and its models (MAMMA, SMPL-X and others) are separate, licensed software with their own
  registration and terms; none of it is in this repository. The camera-estimation models (VGGT-Omega, GeoCalib) are
  not needed.
- FFmpeg and ffprobe: `--ffmpeg`, else the ones on `PATH`, else RGB MoCap's own `tools\bin\ffmpeg.exe`.
- The camera service's recordings reachable at `--recordings` (on the GPU computer, the laptop's port 8444 forwarded
  by korpus's starter), and the skeleton service at `--tracking`.

## Run

On the GPU computer:

```bat
python postprocess_service.py --data <state folder> [--rgbmocap D:\RGBMoCap] [--port 8495]
```

From the laptop, through an SSH tunnel to the GPU computer:

```bat
set GPU_HOST=me@192.0.2.10
ssh -o ExitOnForwardFailure=yes -L 8495:127.0.0.1:8495 %GPU_HOST% "<python> <folder>\postprocess_service.py --data <state folder>"
```

koffer starts and stops it this way with `refine_service.py start|stop|state`.

| Option | Default | Meaning |
|---|---|---|
| `--data` | required | folder for `captures/`, `jobs/` and `jobs.json` |
| `--engine` | `rgbmocap` | `stand-in` runs every stage without a model (the live joints smoothed) for tests; its results say `"real": false` |
| `--rgbmocap` | `D:\RGBMoCap` | RGB MoCap's installation folder |
| `--ffmpeg` | empty | FFmpeg to use |
| `--port` | `8495` | HTTP port (127.0.0.1) |
| `--min-free-gb` | `7.0` | GPU memory a fit waits for |
| `--recordings` | `http://127.0.0.1:8444` | the camera service's recordings |
| `--tracking` | `http://127.0.0.1:8452` | the skeleton service to pause while a step refines; empty: none |

Two command-line tools work on a tutorial folder (with its `tutorial.json`) and a capture folder:

```bat
python retime_step.py <tutorial folder> <step number> <capture folder> [--write]
python step_quality.py <tutorial folder> <step number> <capture folder> [label=refined.csv ...] [--json out.json]
```

`retime_step.py` works out an old step's real row times from the capture's headset log and, with `--write`, adds them
as a `unix` column, keeping a copy of the step as it was. `step_quality.py` measures a step's head error against the
headset, jitter, holds and delay, for the live step and any refined versions.

## HTTP endpoints

On `127.0.0.1:8495`:

| Method | Path | What it does |
|---|---|---|
| GET | `/status` | `available` and `why`, the engine, jobs queued and running, free GPU memory and the time estimate |
| GET | `/jobs` | every job, newest first |
| GET | `/jobs/<id>` | one job: `state`, `place` in line, `stage`, `stage_key`, `progress`, `minutes_left`, `message`, `detail`, `report` |
| GET | `/jobs/<id>/result` | the refined step CSV, once the job is done |
| POST | `/jobs` | queue a step: `{"recording", "live_step_csv", "tutorial", "step", "rows_start_unix"}`, or `{"capture", "live_step", "tutorial", "step"}` for a capture already under `captures/` |
| POST | `/jobs/<id>/cancel` | cancel a queued job, or stop a running one |

- `state` is `queued`, `running`, `done`, `failed` or `cancelled`. `stage_key` is `waiting`, `reading`, `lining_up`,
  `waiting_gpu`, `fitting`, `saving`, `done`, `failed` or `cancelled`, for the trainer's own words. `progress` (0 to 1)
  never goes back.
- On failure, `message` is one plain sentence and `detail` the technical cause.
- `rows_start_unix` is the laptop time of the step's row `t = 0` when the step was trimmed; otherwise the capture's
  `step.start` is used.

## Configuration

- No settings file: everything is set by the options above.
- `GPU_HOST`: the GPU computer's `user@address` for the SSH tunnel, for example `set GPU_HOST=me@192.0.2.10`.
- The data folder (`--data`) holds `jobs.json` (the queue, written whole), `captures/<recording>/` (the fetched capture
  and the live step as `step.csv`) and `jobs/<id>/` (`camera_NN.mp4`, `calibration.json`, RGB MoCap's `project/` and
  `export/`, `<step>_processed.csv`, `report.json`). A finished job's folder takes several hundred megabytes; clear
  old ones when the drive runs short.

## Files

| File | What it is |
|---|---|
| `postprocess_service.py` | the Refine service (8495) and its job queue |
| `postprocess.py` | reading captures and step CSVs, the line-up, the calibration, BVH reading, the Kinect's 25 joints, row times |
| `retime_step.py` | writes a step's real row times as a `unix` column |
| `step_quality.py` | measures a step's motion against the headset |
| `CAPTURE_FORMAT.md` | the capture folder the service reads |
| `test_postprocess.py`, `test_refine_jobs.py`, `test_refine_pause.py` | offline tests |

## Tests

From this folder:

```bat
python -m unittest discover -p "test_*.py"
```

The tests use `unittest` and the stand-in engine, with a GPU, RGB MoCap and the other services replaced by stand-ins
of their own.

## Licence

All rights reserved. See LICENSE.md.

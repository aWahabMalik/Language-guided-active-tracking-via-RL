![Language-Guided Active Tracking](assets/cover.jpg)

# Language-Guided Active Tracking via RL

A pan-tilt camera that finds a person from a text description and keeps them in view using a reinforcement learning controller.

YOLO finds the people, CLIP picks the one that fits the description, ByteTrack keeps their identity, and a PPO agent steers the camera. The agent is trained in a simulated camera built from MOT17 video and then runs on a real ONVIF pan-tilt camera. It is compared with center-on-box, PID and Kalman controllers.

## Demo

Left: the camera. Right: what it sees, following "a man in a black hoodie and grey pants". Real time, faces blurred.

![Demo](assets/demo.gif)

Full video, 70 seconds: [assets/demo.mp4](assets/demo.mp4)

## Results

Simulated camera with the real camera's speed and 1.3 s delay, on two test videos with 28 people:

| Controller | Person in view | Tracks completed | Center error | Losses per track |
| --- | --- | --- | --- | --- |
| Center | 76.4% | 75.0% | 0.33 | 1.54 |
| PID | 82.1% | 85.7% | 0.33 | 1.36 |
| Kalman | 90.9% | 92.9% | 0.29 | 0.64 |
| PPO | 89.6% | 92.9% | 0.29 | 0.86 |

- PPO clearly beats center-on-box and PID, and is about equal to the Kalman controller.
- PPO trained without the camera delay drops to 78.9% in view, so the delay has to be in the simulation.
- CLIP ranks the right person first for 41.5% of 41 descriptions and in the first three for 70.7%. A random pick gives 9.8% and 29.3%.
- Text to finished track succeeds for 31.7% of the descriptions, with PPO and with Kalman. Most failures are wrong picks by CLIP.
- On the real camera both PPO and Kalman followed a person around a room.

These numbers come from one training seed and small test sets, so differences of 2 to 3 points are noise. The 41 descriptions were written by an AI assistant from the images, before CLIP was run on them. Step 12 writes all tables and limits to `outputs/results.md`.

## Install

Python 3.11 on Windows with an NVIDIA GPU. In PowerShell:

```
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

Download MOT17 from https://motchallenge.net/data/MOT17.zip and unpack it so that `data/MOT17/train/MOT17-02-FRCNN` exists. The YOLO and CLIP weights download by themselves on first use.

All settings are in `configs/config.yaml`.

## Run

Run everything from the repo root, in this order. Steps 1 and 11 need the camera, all other steps work without it.

Step 0, check CUDA:

```
python -c "import torch; print(torch.cuda.is_available())"
```

Step 1, camera only. Copy `configs/cameras.example.yaml` to `configs/cameras.yaml`, fill in the host and ONVIF login, then test and calibrate:

```
python scripts/calibrate_camera.py --preview
python scripts/calibrate_camera.py --test_moves
python scripts/calibrate_camera.py --fov
python scripts/calibrate_camera.py --speed
python scripts/calibrate_camera.py --delay
```

Copy the printed values into the `camera` section of `configs/config.yaml`. It already holds the values of a Hikvision DS-2DE2C400MWG-E.

Step 2, check the dataset:

```
python -m src.data.mot
```

Step 3, run YOLO and ByteTrack once and cache the detections:

```
python -m src.data.precompute
```

Step 4, check the simulated camera with random actions:

```
python -m src.env.sim_camera_env
```

Step 5, run each baseline on one test episode and save a video. Add `--show` to watch it:

```
python -m src.baselines.controllers
```

Step 6, evaluate the baselines:

```
python -m src.eval.evaluate
```

Step 7, train PPO once with the base settings, about 6 minutes:

```
python -m src.rl.train_ppo
```

Step 8, train all reward variants and the no-delay ablation, about 50 minutes. The best run on the validation video becomes `outputs/ppo_best.zip`. Then evaluate it next to the baselines:

```
python -m src.rl.ablation
python -m src.eval.evaluate --controllers center pid kalman ppo --split test
python -m src.eval.evaluate --controllers center pid kalman ppo --split val
```

Step 9, text grounding. The first command saves an image of every target, the descriptions are in `data/queries.csv`:

```
python scripts/make_query_frames.py
python -m src.grounding.clip_grounder
```

Step 10, full pipeline in simulation:

```
python -m src.eval.pipeline
```

Step 11, real camera:

```
python -m src.live.run_live --query "a man in a black shirt" --controller ppo --aim
python -m src.live.run_live --query "a man in a black shirt" --controller kalman --aim
```

- Keys: space starts or pauses the tracking, a d w x move the camera while aiming and s stops it, g searches again, z zooms the picture, q quits.
- Options: `--record` saves the video, `--blur_others` blurs the faces of everyone except the target, `--blur_all` blurs every face including the target, `--no_move` keeps the camera still.
- If nobody fits the description, the window shows "Not found as described" and the camera does not follow anyone.
- If the description mentions a bag, a person is followed only after a bag is seen on them. They stay followed if they put it down. Other items, like hats or glasses, are not checked separately.
- The camera keeps a point a little above the middle of the person in the center of the view, so the head has room. If the head is cut off at the top, it tilts up in small steps.
- The camera reacts about 1.3 s late (about 0.95 s of video delay inside the camera, the rest is motor start). To make up for it, it keeps panning while the person, at their current walking speed, will be far from the middle by the time the camera reacts.
- Cover or avoid mirrors, the camera can follow a reflection.

Step 12, plots and tables in `outputs/plots` and `outputs/results.md`:

```
python scripts/make_plots.py
```

The real camera table is only written when the logs listed under `results.live_runs` in the config exist.

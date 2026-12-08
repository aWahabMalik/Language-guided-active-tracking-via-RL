# Language-Guided Active Tracking via RL

A pan-tilt camera that finds a person from a text description and keeps them in view using a reinforcement learning controller.

A vision-language model (YOLO + CLIP) picks the described person, ByteTrack keeps their identity, and a PPO agent trained in a simulated camera built from MOT17 video steers a real ONVIF pan-tilt camera. The agent is compared against center-on-box, Kalman and PID controllers.

## Install

Python 3.11 on Windows with an NVIDIA GPU.

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

The camera is controlled over ONVIF directly from `src/ptz/camera.py`. Copy `configs/cameras.example.yaml` to `configs/cameras.yaml` and fill in the camera host and ONVIF login.

All settings are in `configs/config.yaml`.

## Run

Run everything from the repo root.

Step 0, check CUDA:

```
python -c "import torch; print(torch.cuda.is_available())"
```

Step 1, test the camera and calibrate:

```
python scripts/calibrate_camera.py --preview
python scripts/calibrate_camera.py --test_moves
python scripts/calibrate_camera.py --fov
python scripts/calibrate_camera.py --speed
python scripts/calibrate_camera.py --delay
```

Copy the printed values into the `camera` section of `configs/config.yaml`.

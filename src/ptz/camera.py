import asyncio
import threading
import time
from urllib.parse import quote, urlparse, urlunparse

import cv2
import yaml

from src.config import load_config, repo_path

VELOCITY_SPACE = "http://www.onvif.org/ver10/tptz/PanTiltSpaces/VelocityGenericSpace"


def load_camera_entry(cameras_yaml, camera_id):
    # read host and login from a ptzctl style cameras.yaml
    path = repo_path(cameras_yaml)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Copy configs/cameras.example.yaml to it and fill in your camera.")
    with open(path, "r", encoding="utf-8") as f:
        cameras = (yaml.safe_load(f) or {}).get("cameras", [])
    if not cameras:
        raise ValueError(f"No cameras listed in {path}")
    if not camera_id:
        return cameras[0]
    for c in cameras:
        if c["id"] == camera_id:
            return c
    raise ValueError(f"Camera id {camera_id} not found in {path}")


class PTZCamera:
    def __init__(self, cfg=None, open_stream=True):
        cfg = cfg or load_config()
        cam = cfg["camera"]
        self.entry = load_camera_entry(cam["cameras_yaml"], cam["camera_id"])
        self.timeout = float(cam["onvif_timeout_s"])
        self.speed = float(cam["move_speed"])
        self.pan_sign = -1.0 if cam["invert_pan"] else 1.0
        self.tilt_sign = -1.0 if cam["invert_tilt"] else 1.0
        self.motion = (0, 0)

        # one asyncio loop in a background thread runs all onvif calls
        self.loop = asyncio.new_event_loop()
        self.loop_thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.loop_thread.start()

        self.onvif = None
        self.ptz = None
        self.cap = None
        self.frame = None
        self.frame_time = 0.0
        self.frame_id = 0
        self.lock = threading.Lock()
        self.running = False
        try:
            self._connect()
            if open_stream:
                self._open_stream(cam)
        except Exception:
            self.close()
            raise

    def _run(self, coro):
        future = asyncio.run_coroutine_threadsafe(asyncio.wait_for(coro, self.timeout), self.loop)
        return future.result()

    def _connect(self):
        from onvif import ONVIFCamera

        e = self.entry
        print(f"Connecting to camera {e['id']} at {e['host']}:{e.get('port', 80)}")

        async def make_camera():
            # created inside the loop because it opens aiohttp sessions
            # adjust_time handles a camera clock that reset after a power cut
            return ONVIFCamera(e["host"], e.get("port", 80), e["username"], e["password"], adjust_time=True)

        async def connect():
            await self.onvif.update_xaddrs()
            media = await self.onvif.create_media_service()
            profiles = await media.GetProfiles()
            if not profiles:
                raise RuntimeError("Camera returned no media profiles")
            ptz = await self.onvif.create_ptz_service()
            return media, ptz, profiles

        self.onvif = self._run(make_camera())
        self.media, self.ptz, self.profiles = self._run(connect())
        self.profile_token = self.profiles[0].token

    def move(self, pan_dir, tilt_dir):
        # pan_dir +1 is right, tilt_dir +1 is down, same as image coordinates
        if pan_dir not in (-1, 0, 1) or tilt_dir not in (-1, 0, 1):
            raise ValueError("pan_dir and tilt_dir must be -1, 0 or 1")
        if pan_dir != 0 and tilt_dir != 0:
            raise ValueError("this camera moves one axis at a time, pan_dir or tilt_dir must be 0")
        if pan_dir == 0 and tilt_dir == 0:
            self.stop()
            return
        pan = self.pan_sign * pan_dir * self.speed
        tilt = -self.tilt_sign * tilt_dir * self.speed  # onvif positive tilt is up
        # pan-tilt only camera, so no zoom velocity is sent
        request = {
            "ProfileToken": self.profile_token,
            "Velocity": {"PanTilt": {"x": pan, "y": tilt, "space": VELOCITY_SPACE}},
        }
        self._run(self.ptz.ContinuousMove(request))
        self.motion = (pan_dir, tilt_dir)

    def stop(self):
        self._run(self.ptz.Stop({"ProfileToken": self.profile_token, "PanTilt": True, "Zoom": False}))
        self.motion = (0, 0)

    def get_position(self):
        # raw onvif position, usually -1 to 1, or None if not reported
        status = self._run(self.ptz.GetStatus({"ProfileToken": self.profile_token}))
        pos = getattr(status, "Position", None)
        pt = getattr(pos, "PanTilt", None) if pos is not None else None
        if pt is None:
            return None
        return float(pt.x), float(pt.y)

    def _stream_url(self, cam):
        if cam["stream_url"]:
            # fixed rtsp url, {host} is filled from cameras.yaml
            url = cam["stream_url"].format(host=self.entry["host"])
        else:
            token = self.profiles[cam["stream_profile_index"]].token
            request = {"StreamSetup": {"Stream": "RTP-Unicast", "Transport": {"Protocol": "RTSP"}}, "ProfileToken": token}
            url = self._run(self.media.GetStreamUri(request)).Uri
        # put the login into the rtsp url
        p = urlparse(url)
        login = f"{quote(self.entry['username'], safe='')}:{quote(self.entry['password'], safe='')}"
        return urlunparse(p._replace(netloc=f"{login}@{p.hostname}" + (f":{p.port}" if p.port else "")))

    def _open_stream(self, cam):
        url = self._stream_url(cam)
        print("Opening video stream", url.split("@")[-1])
        self.cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            raise RuntimeError("Could not open the video stream")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.running = True
        self.reader = threading.Thread(target=self._read_loop, daemon=True)
        self.reader.start()
        t0 = time.time()
        while self.frame is None and time.time() - t0 < self.timeout:
            time.sleep(0.05)
        if self.frame is None:
            raise RuntimeError("Video stream opened but no frame arrived")

    def _read_loop(self):
        # keep only the newest frame so the controller never sees a stale buffer
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self.lock:
                self.frame = frame
                self.frame_time = time.time()
                self.frame_id += 1

    def read_frame(self):
        frame, _, _ = self.read_frame_info()
        return frame

    def read_frame_info(self):
        # newest frame, its arrival time and a counter
        with self.lock:
            frame = None if self.frame is None else self.frame.copy()
            return frame, self.frame_time, self.frame_id

    def close(self):
        if self.ptz is not None:
            try:
                self.stop()
            except Exception as ex:
                print("Stop on close failed:", repr(ex))
        if self.running:
            self.running = False
            self.reader.join(timeout=1.0)
        if self.cap is not None:
            self.cap.release()
        if self.onvif is not None:
            try:
                self._run(self.onvif.close())
            except Exception:
                pass
            self.onvif = None
        self.loop.call_soon_threadsafe(self.loop.stop)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

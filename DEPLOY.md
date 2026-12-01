# Deploy detection + tracking + depth on the K1

`k1_track.py` reads the K1 head camera's colour and depth images (ROS 2), runs
YOLO11n-seg → ByteTrack → depth layer, and publishes the objects it finds on `/team8/objects`.
It also streams the annotated video to your browser. It never commands the robot.

Each message is a `std_msgs/msg/String` holding a JSON list:
`[{"id": 3, "class": "person", "conf": 0.91, "theta": -112.0, "proximity": 1840.0}, ...]`

- `theta`: the box centre's offset from the image centreline in camera pixels, times `THETA_PER_PIXEL`. Positive means right of centre.
- `proximity`: the median depth over the object's segmentation mask, with its edges trimmed, times `PROXIMITY_SCALE`. If the mask has too little valid depth, it falls back to the box's central patch. It is `null` when neither has valid depth.

Files: `k1_track.py` (ROS I/O, stream), `depth.py` (depth layer), `requirements.txt`, `yolo11n-seg.pt` (default model), plus from `../cv`: `object_detect.py`, `bytetrack.py`, `yolo11n.pt`.

## 1. Test on your laptop first

```bash
cd Booster_8
../cv/.venv/bin/python k1_track.py --source ../cv/data/indoor_mall.mp4
```

Open http://localhost:8080. You should see tinted masks and boxes labelled `#id class th=… d=-`. There is no depth from a video file, so `d=-` is expected.

## 2. Copy to the robot and log in

```bash
scp -r ../Booster_8 <user>@<robot-ip>:~/          # from inside Booster_8
ssh -L 8080:localhost:8080 <user>@<robot-ip>     # -L lets you view the stream at localhost:8080
```

Get the user, IP and password from the TA.

## 3. Camera only (on the robot)

```bash
source /opt/ros/humble/setup.bash
cd ~/Booster_8
python3 -c "import cv2, numpy, rclpy"            # if this fails: pip3 install --user "numpy<2" "opencv-python<4.12"
ros2 topic list -t | grep -i -e image -e depth   # find the colour and depth topics and their types
ros2 topic hz <topic>                            # confirm each one publishes
ros2 topic echo --once <depth topic> --field encoding   # 16UC1 = millimetres, 32FC1 = metres
```

Set `CAMERA_TOPIC`, `CAMERA_TYPE` and `DEPTH_TOPIC` at the top of `k1_track.py` to match. The depth image must be aligned to the colour image (same viewpoint), though its size may differ. Ask the TA if unsure. Then run:

```bash
python3 k1_track.py --no-detect
```

Open http://localhost:8080 on your laptop. You should see the live camera, and the terminal should say `depth WxH`, not `no depth`.

## 4. Detection + tracking + depth (on the robot)

```bash
pip3 install --user -r requirements.txt          # once, needs internet
python3 k1_track.py --imgsz 320
ros2 topic echo /team8/objects                   # in a second ssh terminal: the published objects
```

Same URL. The pip version of torch runs on the CPU only, which is slow but enough to test the pipeline.

## Calibrate

Set these at the top of `depth.py`:

- `PROXIMITY_SCALE`: `0.001` turns 16UC1 millimetres into metres. Check by standing at a tape-measured distance.
- `THETA_PER_PIXEL`: stand at a known angle, read `theta`, and divide. Make it negative if you want left to be positive, as in ROS.

## Fallback: run detection on the laptop

If step 4 won't install or runs too slowly, leave step 3 running and run this on the laptop. This path has no depth and publishes nothing.

```bash
../cv/.venv/bin/python k1_track.py --source http://localhost:8080/stream.mjpg --port 8081
```

Open http://localhost:8081.

## Record what you see (laptop)

```bash
ffmpeg -f mpjpeg -i http://localhost:8080/stream.mjpg -t 30 run.mp4
```

## Options

`--source` file, webcam index or URL · `--no-detect` · `--model yolo11n.pt` (no masks, ~1/3 faster, box patch only) · `--imgsz` (320 is faster) ·
`--classes person` · `--device cpu|cuda:0|mps` · `--width` (default 640) · `--port` (default 8080)

## If something fails

- `no camera frames for 5 s`: `CAMERA_TOPIC` or `CAMERA_TYPE` doesn't match `ros2 topic list -t`, or the camera service isn't running.
- `no depth` in the terminal: `DEPTH_TOPIC` is wrong or not publishing.
- `proximity` is always `null` or clearly wrong: the depth has holes (0 or NaN) where people stand, or isn't aligned to the colour image.
- `unsupported encoding` / `unsupported depth encoding`: add it to `ros_to_bgr` or `ros_depth` in `k1_track.py`.
- The page won't load: check the `ssh -L` tunnel, or try `--port 8090` if 8080 is taken.

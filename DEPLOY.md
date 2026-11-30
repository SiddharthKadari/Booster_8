# Deploy detection + tracking on the K1

`k1_track.py` reads the K1 head camera (ROS 2), runs YOLO11n + ByteTrack, and streams the
annotated video to your browser. It only reads: it never commands the robot.

Files: `k1_track.py` (the pipeline), `requirements.txt`, plus copies from `../cv`: `object_detect.py`, `bytetrack.py`, `yolo11n.pt`.

## 1. Test on your laptop first

```bash
cd Booster_8
../cv/.venv/bin/python k1_track.py --source ../cv/data/indoor_mall.mp4
```

Open http://localhost:8080. You should see boxes labelled `#id class conf`, and the terminal prints fps and tracks once a second.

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
ros2 topic list -t | grep -i image               # find the head camera topic and its type
ros2 topic hz <topic>                            # confirm it publishes
```

Set `CAMERA_TOPIC` and `CAMERA_TYPE` at the top of `k1_track.py` to match, then:

```bash
python3 k1_track.py --no-detect
```

Open http://localhost:8080 on your laptop. You should see the live camera.

## 4. Detection + tracking (on the robot)

```bash
pip3 install --user -r requirements.txt          # once, needs internet
python3 k1_track.py --imgsz 320
```

Same URL. The pip version of torch runs on the CPU only, which is slow but enough to test the pipeline.

## Fallback: run detection on the laptop

If step 4 won't install or runs too slowly, leave step 3 running and run this on the laptop:

```bash
../cv/.venv/bin/python k1_track.py --source http://localhost:8080/stream.mjpg --port 8081
```

Open http://localhost:8081.

## Record what you see (laptop)

```bash
ffmpeg -f mpjpeg -i http://localhost:8080/stream.mjpg -t 30 run.mp4
```

## Options

`--source` file, webcam index or URL · `--no-detect` · `--imgsz` (320 is faster) ·
`--classes person` · `--device cpu|cuda:0|mps` · `--width` (default 640) · `--port` (default 8080)

## If something fails

- `no camera frames for 5 s`: `CAMERA_TOPIC` or `CAMERA_TYPE` doesn't match `ros2 topic list -t`, or the camera service isn't running.
- `unsupported encoding`: add that encoding to `ros_to_bgr` in `k1_track.py`.
- The page won't load: check the `ssh -L` tunnel, or try `--port 8090` if 8080 is taken.

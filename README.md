# TrafficVision

TrafficVision counts cars, motorcycles, buses, and trucks crossing a configurable line in a fixed-camera video. It uses pretrained YOLO11n for detection and ByteTrack for vehicle identities, then exports directional crossing events, occupancy, and annotated footage.

![TrafficVision dashboard showing six crossings and flow from a sample traffic run](docs/dashboard.png)

## Installation

Tested with Python 3.12, PyTorch 2.8.0, and torchvision 0.23.0 on Ubuntu using CPU inference. Run these commands from this repository.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install torch==2.8.0 torchvision==0.23.0 --index https://download.pytorch.org/whl/cpu
uv pip install -r requirements.txt
```

If OpenCV reports a missing `libGL.so.1`, install Ubuntu's `libgl1` package. To use CUDA, install the PyTorch build for your GPU instead of the CPU wheel and pass `--device 0`. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

The CLI looks for weights at `models/yolo11n.pt` and downloads the official YOLO11n weights on first use if that file is absent. Use `--weights /path/to/yolo11n.pt` to supply a different path.

## Analyze a video

Put a constant-frame-rate recording from a fixed camera at `input/traffic.mp4`. The example uses a horizontal line at 60% of frame height. Preview the line on the first frame before processing.

```bash
python main.py --video input/traffic.mp4 --line '0.10,0.60:0.90,0.60' \
  --preview output/counting-line.png

python main.py --video input/traffic.mp4 --line '0.10,0.60:0.90,0.60' \
  --output output/road-demo
```

The origin is the top-left of the frame. Line coordinates use `x1,y1:x2,y2` with values from 0 to 1. For a left-to-right horizontal line, **negative to positive** means moving down the image and **positive to negative** means moving up. Reversing the endpoint order reverses those direction labels.

Use `--roi '0.10,0.30:0.90,0.30:0.95,0.85:0.05,0.85'` to restrict analytics to an optional road polygon. Include the counting line and the vehicle approaches on both sides inside this area. Use `--no-video` for report-only runs or `--imgsz 320` to try smaller inference inputs on CPU. See `python main.py --help` for all options.

## Reports and dashboard

Each run creates a new directory. With no explicit `--output`, it uses a timestamped directory under `output/`.

| File | Contents |
| --- | --- |
| `vehicle_events.csv` | Estimated source time, track ID, vehicle class, and direction for each crossing |
| `occupancy.csv` | Observed vehicle count, mean image-plane motion, and congestion indicator sampled about once per source second |
| `summary.json` | Input duration, frame count, processing FPS, geometry, and model settings |
| `annotated_video.mp4` | Bounding boxes, IDs, trajectories, line, ROI, and running totals |

```bash
python -m streamlit run dashboard.py --server.address 127.0.0.1
```

The dashboard shows flow, occupancy, and crossing events for completed runs under `output/`. Set `TRAFFICVISION_OUTPUT_ROOT` before running the CLI and dashboard to use a different report root.

## How it works

1. `vision.py` runs YOLO11n on each frame and keeps ByteTrack alive within the same video. Each observed vehicle is represented by the bottom center of its bounding box.
2. `traffic_analytics.py` tracks the most recent stable side of the line for each ID. It counts a crossing only when the movement crosses the finite line segment and reaches a stable position beyond the dead band on the opposite side. A track can count once per run, and stale track history expires.
3. `main.py` writes crossing events and occupancy samples separately. `dashboard.py` computes per-minute flow, including empty bins and a duration-adjusted final bin.

## Verification and limitations

```bash
python -m unittest discover -s tests -v
```

The tests cover oblique and finite lines, direction, duplicate IDs, dead-band jitter, missing tracks, ROI exits, occupancy, and flow calculation.

A CPU smoke test used the first ten seconds of the Roboflow Supervision example video, resized to 960×540 at 25 source FPS. With a horizontal line at 60% frame height, 640-pixel model input, and MP4 export enabled, TrafficVision produced **6 crossing events** over **250 frames** at about **14.6 processing FPS** on the test machine. These counts are application output from one run and have no manual ground-truth comparison. [Roboflow sample video](https://media.roboflow.com/supervision/video-examples/vehicles.mp4)

Vehicle IDs can switch under occlusion, and small or distant vehicles can be missed. Motion is in pixels per second. The congestion indicator uses illustrative occupancy and motion thresholds that depend on camera position and scale.

## Publish on GitHub

Create an empty public GitHub repository named `TrafficVision`. Run these commands from this folder after replacing `YOUR_USERNAME`.

```bash
git add .
git commit -m "Build TrafficVision vehicle analytics"
git remote add origin https://github.com/YOUR_USERNAME/TrafficVision.git
git push -u origin main
```

Model weights, source videos, and generated reports are covered by `.gitignore`.

## License and references

TrafficVision is distributed under [GNU AGPL-3.0](LICENSE). It uses Ultralytics YOLO11 and ByteTrack. [Ultralytics license information](https://www.ultralytics.com/license)

- [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/)
- [Ultralytics tracking API](https://docs.ultralytics.com/modes/track/)
- [ByteTrack paper](https://arxiv.org/abs/2110.06864)

"""Track vehicles and export traffic analytics from a fixed-camera video."""

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import json
from math import isfinite
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

from traffic_analytics import TrafficAnalytics

ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = Path(os.environ.get("TRAFFICVISION_OUTPUT_ROOT", ROOT / "output"))
LOCAL_WEIGHTS = ROOT / "models/yolo11n.pt"


def coordinates(raw):
    try:
        points = [tuple(float(value) for value in pair.split(",")) for pair in raw.split(":")]
    except ValueError as error:
        raise argparse.ArgumentTypeError("use normalized x,y pairs separated by colons") from error
    if any(len(point) != 2 or any(not 0 <= value <= 1 for value in point) for point in points):
        raise argparse.ArgumentTypeError("every point must contain x,y values in [0, 1]")
    return points


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--weights", default=str(LOCAL_WEIGHTS) if LOCAL_WEIGHTS.is_file() else "yolo11n.pt")
    parser.add_argument("--device", default="cpu", help="PyTorch device, e.g. cpu or 0 for CUDA")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.1, help="Detection confidence threshold")
    parser.add_argument("--line", type=coordinates, default="0.05,0.60:0.95,0.60", help="Two endpoints x1,y1:x2,y2 in [0, 1]")
    parser.add_argument("--roi", type=coordinates, help="Optional polygon x1,y1:x2,y2:x3,y3:...")
    parser.add_argument("--band", type=float, default=5.0, help="Counting dead band in pixels")
    parser.add_argument("--max-gap", type=float, default=0.75, help="Expire track history after this many seconds")
    parser.add_argument("--output", type=Path, help="New directory for the reports and video")
    parser.add_argument("--preview", type=Path, help="Write configured line and ROI on the first frame and exit")
    parser.add_argument("--no-video", action="store_true", help="Export reports only")
    args = parser.parse_args()
    if len(args.line) != 2 or args.line[0] == args.line[1]:
        parser.error("line requires two distinct endpoints")
    if args.roi and (len(args.roi) < 3 or len(set(args.roi)) != len(args.roi)):
        parser.error("ROI requires at least three distinct vertices")
    if not 0 < args.conf <= 1 or args.imgsz < 32:
        parser.error("conf must be in (0, 1] and imgsz must be at least 32")
    if not isfinite(args.band) or args.band < 0 or not isfinite(args.max_gap) or args.max_gap <= 0:
        parser.error("band must be nonnegative and max-gap must be positive and finite")
    if not args.video.is_file():
        parser.error(f"video does not exist: {args.video}")
    if args.preview and (args.preview.suffix.lower() not in {".jpg", ".jpeg", ".png"} or args.preview.exists()):
        parser.error("preview must be a new .jpg or .png file")
    if args.output and args.output.exists() and not args.preview:
        parser.error("output must be a new directory")
    return args


def analyze(capture, frame, source_fps, line, polygon, output, args):
    import cv2
    from vision import VehicleTracker, draw_geometry, draw_tracks

    analytics = TrafficAnalytics(tuple(line), args.band, args.max_gap)
    tracker = VehicleTracker(args.weights, args.device, args.imgsz, args.conf)
    height, width = frame.shape[:2]
    frames = 0
    next_sample = 0
    video = None
    start = time.monotonic()
    with (
        (output / "vehicle_events.csv").open("w", newline="", encoding="utf-8") as event_file,
        (output / "occupancy.csv").open("w", newline="", encoding="utf-8") as sample_file,
    ):
        events = csv.DictWriter(event_file, fieldnames=["timestamp_s", "track_id", "vehicle", "direction"])
        samples = csv.writer(sample_file)
        events.writeheader()
        samples.writerow(["timestamp_s", "occupancy", "mean_motion_px_s", "congestion"])
        try:
            if not args.no_video:
                video = cv2.VideoWriter(
                    str(output / "annotated_video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                    source_fps, (width, height),
                )
                if not video.isOpened():
                    raise RuntimeError("Could not initialize MP4 video writer. Try --no-video.")

            while True:
                time_s = frames / source_fps
                tracked_points = [
                    (track, polygon is None or cv2.pointPolygonTest(polygon, track.point, False) >= 0)
                    for track in tracker.update(frame)
                ]
                stats = analytics.update(tracked_points, time_s)
                events.writerows(asdict(event) for event in stats.events)
                if time_s >= next_sample:
                    motion = "" if stats.mean_motion is None else round(stats.mean_motion, 2)
                    samples.writerow([round(time_s, 6), stats.occupancy, motion, stats.congestion])
                    next_sample = int(time_s) + 1
                if video is not None:
                    draw_geometry(frame, line, polygon)
                    draw_tracks(frame, tracked_points, analytics, stats, time_s)
                    video.write(frame)
                frames += 1
                ok, frame = capture.read()
                if not ok:
                    break
        finally:
            if video is not None:
                video.release()

    elapsed = max(time.monotonic() - start, 1e-6)
    summary = {
        "source": args.video.name,
        "source_fps": source_fps,
        "duration_s": frames / source_fps,
        "frames": frames,
        "processing_fps": frames / elapsed,
        "weights": Path(args.weights).name,
        "device": args.device,
        "imgsz": args.imgsz,
        "confidence": args.conf,
        "resolution": [width, height],
        "line": args.line,
        "roi": args.roi,
        "band_px": args.band,
        "max_gap_s": args.max_gap,
        "crossings": sum(analytics.totals.values()),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def run(args):
    import cv2
    import numpy as np
    from vision import draw_geometry, pixel_points

    capture = cv2.VideoCapture(str(args.video))
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Could not open video: {args.video}")
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f"No readable frames: {args.video}")
        height, width = frame.shape[:2]
        line = pixel_points(args.line, width, height)
        polygon = np.array(pixel_points(args.roi, width, height), dtype=np.float32) if args.roi else None
        if polygon is not None and cv2.contourArea(polygon) <= 0:
            raise ValueError("ROI must enclose an area")
        if args.preview:
            args.preview.parent.mkdir(parents=True, exist_ok=True)
            draw_geometry(frame, line, polygon)
            if not cv2.imwrite(str(args.preview), frame):
                raise RuntimeError(f"Could not write preview: {args.preview}")
            print(f"Preview saved to {args.preview}")
            return

        source_fps = capture.get(cv2.CAP_PROP_FPS)
        if not isfinite(source_fps) or source_fps <= 0:
            raise RuntimeError("Source video FPS is unavailable. Try a constant-frame-rate MP4.")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output = args.output or OUTPUT_ROOT / stamp
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".processing-", dir=output.parent) as staging:
            reports = Path(staging) / "reports"
            reports.mkdir()
            summary = analyze(capture, frame, source_fps, line, polygon, reports, args)
            if output.exists():
                raise FileExistsError(f"Output already exists: {output}")
            reports.rename(output)
    finally:
        capture.release()

    print(f"{summary['crossings']} crossings | {summary['frames']} frames | {summary['processing_fps']:.1f} processing FPS")
    print(f"Reports saved to {output}")


def main():
    try:
        run(parse_args())
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        print(f"TrafficVision: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

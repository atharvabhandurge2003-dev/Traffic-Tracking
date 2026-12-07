"""YOLO11 and ByteTrack integration plus traffic overlays."""

import cv2
import numpy as np

from traffic_analytics import Track

VEHICLE_CLASSES = [2, 3, 5, 7]  # COCO car, motorcycle, bus and truck.


class VehicleTracker:
    def __init__(self, weights, device, imgsz, confidence):
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.device = device
        self.imgsz = imgsz
        self.confidence = confidence

    def update(self, frame):
        result = self.model.track(
            frame, tracker="bytetrack.yaml", persist=True, classes=VEHICLE_CLASSES,
            conf=self.confidence, imgsz=self.imgsz, device=self.device, verbose=False,
        )[0]
        boxes = result.boxes
        if boxes is None or boxes.id is None:
            return []
        return [
            Track(int(track_id), result.names[int(class_id)], score, tuple(box))
            for track_id, class_id, score, box in zip(
                boxes.id.cpu().tolist(), boxes.cls.cpu().tolist(),
                boxes.conf.cpu().tolist(), boxes.xyxy.cpu().tolist(), strict=True,
            )
        ]


def pixel_points(points, width, height):
    return [(x * (width - 1), y * (height - 1)) for x, y in points]


def draw_geometry(frame, line, polygon):
    if polygon is not None:
        cv2.polylines(frame, [polygon.astype(np.int32)], True, (81, 206, 233), 2, cv2.LINE_AA)
    a, b = [tuple(map(round, point)) for point in line]
    cv2.line(frame, a, b, (237, 141, 45), 3, cv2.LINE_AA)
    cv2.circle(frame, a, 5, (240, 240, 255), -1, cv2.LINE_AA)
    cv2.circle(frame, b, 5, (240, 240, 255), -1, cv2.LINE_AA)


def draw_tracks(frame, tracked_points, analytics, stats, time_s):
    for track, inside in tracked_points:
        color = (113, 234, 151) if inside else (190, 190, 190)
        x1, y1, x2, y2 = map(round, track.box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        trail = analytics.histories[track.track_id].trail
        if len(trail) > 1:
            cv2.polylines(frame, [np.rint(trail).astype(np.int32)], False, color, 2, cv2.LINE_AA)
        cv2.putText(
            frame, f"{track.vehicle} #{track.track_id} {track.confidence:.2f}",
            (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.47, color, 1, cv2.LINE_AA,
        )
    totals = analytics.totals
    lines = [
        f"Crossings {sum(totals.values())}   - to + {totals['negative to positive']}   + to - {totals['positive to negative']}",
        f"Occupancy {stats.occupancy}   {stats.congestion}   {time_s:.1f}s",
    ]
    for row, line in enumerate(lines):
        position = (10, 24 + row * 24)
        cv2.putText(frame, line, position, cv2.FONT_HERSHEY_SIMPLEX, 0.58, (16, 21, 25), 4, cv2.LINE_AA)
        cv2.putText(frame, line, position, cv2.FONT_HERSHEY_SIMPLEX, 0.58, (248, 250, 250), 1, cv2.LINE_AA)

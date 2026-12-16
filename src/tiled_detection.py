
import cv2
import numpy as np
import time
from ultralytics import YOLO

INPUT = "videos/traffic_10fps.mp4"
OUTPUT = "outputs/tiled_sample.mp4"

MODEL = "yolo11n.pt"
CONFIDENCE = 0.15
IOU_THRESHOLD = 0.3

# Six overlapping tiles
TILE_WIDTH = 512
TILE_HEIGHT = 432

X_STARTS = [0, 384, 768]
Y_STARTS = [0, 288]

CLASSES = [1, 3]  # Bicycle, motorcycle


def calculate_iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2-x1) * max(0, y2-y1)

    area1 = max(0, box1[2]-box1[0]) * max(
        0, box1[3]-box1[1]
    )

    area2 = max(0, box2[2]-box2[0]) * max(
        0, box2[3]-box2[1]
    )

    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0


def apply_nms(detections):

    final_detections = []

    for class_id in CLASSES:

        class_dets = [
            d for d in detections if d[5] == class_id
        ]

        class_dets.sort(
            key=lambda d: d[4],
            reverse=True
        )

        while class_dets:

            best = class_dets.pop(0)
            final_detections.append(best)

            class_dets = [
                d for d in class_dets
                if calculate_iou(best, d) < IOU_THRESHOLD
            ]

    return final_detections


print("Loading YOLO11...")
model = YOLO(MODEL)

cap = cv2.VideoCapture(INPUT)

if not cap.isOpened():
    raise RuntimeError("Could not open input video")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

out = cv2.VideoWriter(
    OUTPUT, fourcc, fps, (width, height)
)

if not out.isOpened():
    raise RuntimeError("Could not create output video")

MAX_FRAMES = 30

frame_count = 0
total_detections = 0

start_time = time.time()

print("Starting tiled detection...")

while frame_count < MAX_FRAMES:

    success, frame = cap.read()

    if not success:
        break

    detections = []

    for y in Y_STARTS:
        for x in X_STARTS:

            tile = frame[
                y:y+TILE_HEIGHT,
                x:x+TILE_WIDTH
            ]

            results = model.predict(
                tile,
                imgsz=640,
                conf=CONFIDENCE,
                classes=CLASSES,
                device="cpu",
                verbose=False
            )

            for box in results[0].boxes:

                x1, y1, x2, y2 = (
                    box.xyxy[0].cpu().numpy()
                )

                # Convert tile coordinates
                # into original frame coordinates
                x1 += x
                x2 += x
                y1 += y
                y2 += y

                confidence = float(box.conf[0])
                class_id = int(box.cls[0])

                detections.append([
                    float(x1),
                    float(y1),
                    float(x2),
                    float(y2),
                    confidence,
                    class_id
                ])

    # Remove duplicate detections
    detections = apply_nms(detections)

    total_detections += len(detections)

    # Draw final boxes
    annotated = frame.copy()

    for x1, y1, x2, y2, conf, class_id in detections:

        x1, y1, x2, y2 = map(
            int, [x1, y1, x2, y2]
        )

        label = (
            f"{model.names[class_id]} {conf:.2f}"
        )

        cv2.rectangle(
            annotated,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            annotated,
            label,
            (x1, max(20, y1-8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2
        )

    out.write(annotated)

    frame_count += 1

    print(
        f"Processed {frame_count}/{MAX_FRAMES} "
        f"| Detections: {len(detections)}"
    )

cap.release()
out.release()

elapsed = time.time() - start_time

print("\nTiled detection completed!")
print("Frames:", frame_count)
print("Total detections:", total_detections)
print("Average detections/frame:",
      round(total_detections / max(frame_count, 1), 2))
print("Processing time:", round(elapsed, 2), "seconds")
print("Processing FPS:", round(frame_count / elapsed, 2))
print("Output:", OUTPUT)

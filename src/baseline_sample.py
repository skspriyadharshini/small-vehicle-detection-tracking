
import cv2
import time
import os
from ultralytics import YOLO

INPUT = "videos/traffic_10fps.mp4"
OUTPUT = "outputs/baseline_sample.mp4"

os.makedirs("outputs", exist_ok=True)

print("Loading YOLO11...")
model = YOLO("yolo11n.pt")

cap = cv2.VideoCapture(INPUT)

if not cap.isOpened():
    raise RuntimeError("Cannot open input video")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

out = cv2.VideoWriter(
    OUTPUT,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

if not out.isOpened():
    raise RuntimeError("Cannot create output video")

frame_count = 0
total_detections = 0

start = time.time()

print("Starting normal YOLO detection...")

while frame_count < 30:

    success, frame = cap.read()

    if not success:
        break

    results = model.predict(
        frame,
        imgsz=1280,
        conf=0.15,
        classes=[1, 3],
        device="cpu",
        verbose=False
    )

    result = results[0]

    detections = len(result.boxes)
    total_detections += detections

    annotated = result.plot()

    out.write(annotated)

    frame_count += 1

    print(
        f"Processed {frame_count}/30 "
        f"| Detections: {detections}"
    )

cap.release()
out.release()

elapsed = time.time() - start

print("\nNormal YOLO completed!")
print("Frames:", frame_count)
print("Total detections:", total_detections)
print(
    "Average detections/frame:",
    round(total_detections / max(frame_count, 1), 2)
)
print("Processing time:", round(elapsed, 2))
print("Processing FPS:", round(frame_count / elapsed, 2))
print("Output:", OUTPUT)


import cv2
from ultralytics import YOLO
import time

# Input video
VIDEO_PATH = "videos/traffic_10fps.mp4"

# YOLO model
MODEL_PATH = "yolo11n.pt"

CONFIDENCE = 0.15
IMAGE_SIZE = 1280

# COCO classes: bicycle = 1, motorcycle = 3
CLASSES = [1, 3]

# Small vehicle threshold
SMALL_SIZE = 40

print("Loading YOLO11 Nano...")
model = YOLO(MODEL_PATH)

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError("Could not open input video.")

total_frames = 0
total_detections = 0
small_detections = 0
large_detections = 0

small_bicycles = 0
small_motorcycles = 0

start_time = time.time()

print("\nAnalyzing vehicle sizes...\n")

while True:
    success, frame = cap.read()

    if not success:
        break

    results = model.predict(
        frame,
        conf=CONFIDENCE,
        imgsz=IMAGE_SIZE,
        classes=CLASSES,
        device="cpu",
        verbose=False
    )

    total_frames += 1

    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            width = x2 - x1
            height = y2 - y1

            class_id = int(box.cls[0])

            total_detections += 1

            if width < SMALL_SIZE and height < SMALL_SIZE:
                small_detections += 1

                if class_id == 1:
                    small_bicycles += 1
                elif class_id == 3:
                    small_motorcycles += 1
            else:
                large_detections += 1

    if total_frames % 50 == 0:
        print(f"Processed {total_frames} frames...")

cap.release()

elapsed_time = time.time() - start_time

small_percentage = (
    small_detections / total_detections * 100
    if total_detections else 0
)

print("\n SMALL VEHICLE ANALYSIS ")
print(f"Frames analyzed: {total_frames}")
print(f"Total detections: {total_detections}")
print(f"Small detections (<40 x 40 px): {small_detections}")
print(f"Larger detections: {large_detections}")
print(f"Small bicycles: {small_bicycles}")
print(f"Small motorcycles: {small_motorcycles}")
print(f"Small detection percentage: {small_percentage:.2f}%")
print(f"Processing time: {elapsed_time:.2f} seconds")


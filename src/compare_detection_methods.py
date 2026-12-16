
import cv2
import numpy as np
from ultralytics import YOLO
import os
import time

# Settings
VIDEO_PATH = "videos/traffic_10fps.mp4"
MODEL_PATH = "yolo11n.pt"

FRAME_NUMBER = 150

CONFIDENCE = 0.15
SMALL_SIZE = 40
CLASSES = [1, 3]

TILE_WIDTH = 512
TILE_HEIGHT = 432
X_STARTS = [0, 384, 768]
Y_STARTS = [0, 288]

IOU_THRESHOLD = 0.3

os.makedirs("outputs", exist_ok=True)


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

        class_dets.sort(key=lambda d: d[4], reverse=True)

        while class_dets:
            best = class_dets.pop(0)
            final_detections.append(best)

            class_dets = [
                d for d in class_dets
                if calculate_iou(best, d) < IOU_THRESHOLD
            ]

    return final_detections


def draw_detections(frame, detections, title):
    annotated = frame.copy()
    small_count = 0

    for x1, y1, x2, y2, confidence, class_id in detections:
        x1, y1, x2, y2 = map(
            int, [x1, y1, x2, y2]
        )

        box_width = x2 - x1
        box_height = y2 - y1

        is_small = box_width < SMALL_SIZE and box_height < SMALL_SIZE

        if is_small:
            small_count += 1
            color = (0, 0, 255)
            label = "SMALL"
        else:
            color = (0, 255, 0)
            label = "LARGE"

        label += f" {confidence:.2f}"

        cv2.rectangle(
            annotated, (x1, y1), (x2, y2), color, 2
        )

        cv2.putText(
            annotated,
            label,
            (x1, max(18, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1
        )

    cv2.putText(
        annotated,
        title,
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 0),
        2
    )

    return annotated, small_count


print("Loading YOLO11 Nano...")
model = YOLO(MODEL_PATH)

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError("Could not open input video.")

FRAME_NUMBERS = [50, 100, 150, 250, 350]

frames = []

for frame_number in FRAME_NUMBERS:
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    success, frame = cap.read()

    if success:
        frames.append((frame_number, frame))
    else:
        print(f"Could not read frame {frame_number}")

cap.release()

if not frames:
    raise RuntimeError("Could not read any selected frames.")

print(f"\nFrames selected: {FRAME_NUMBERS}")


comparison_images = []

for frame_number, frame in frames:

    print(f"\nComparing frame {frame_number}...")

    # Method 1: Normal YOLO
    start = time.time()

    normal_results = model.predict(
        frame,
        imgsz=1280,
        conf=CONFIDENCE,
        classes=CLASSES,
        device="cpu",
        verbose=False
    )

    normal_detections = []

    for box in normal_results[0].boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()

        normal_detections.append([
            x1, y1, x2, y2,
            float(box.conf[0]),
            int(box.cls[0])
        ])

    normal_time = time.time() - start

    # Method 2: Tiled YOLO
    start = time.time()
    tiled_detections = []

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
                x1, y1, x2, y2 = box.xyxy[0].tolist()

                tiled_detections.append([
                    x1+x, y1+y, x2+x, y2+y,
                    float(box.conf[0]),
                    int(box.cls[0])
                ])

    tiled_detections = apply_nms(tiled_detections)
    tiled_time = time.time() - start

    # Draw both results
    normal_image, normal_small = draw_detections(
        frame, normal_detections, "NORMAL YOLO"
    )

    tiled_image, tiled_small = draw_detections(
        frame, tiled_detections, "TILED YOLO"
    )

    comparison = np.hstack((normal_image, tiled_image))

    comparison_images.append(comparison)

    print("Normal detections:", len(normal_detections))
    print("Normal small detections:", normal_small)
    print("Normal time:", round(normal_time, 2), "seconds")

    print("Tiled detections:", len(tiled_detections))
    print("Tiled small detections:", tiled_small)
    print("Tiled time:", round(tiled_time, 2), "seconds")

# Save all five comparisons in one image
final_comparison = np.vstack(comparison_images)

output_path = "outputs/multiple_frame_comparison.jpg"

cv2.imwrite(output_path, final_comparison)

print("\n FINAL COMPARISON ")
print("Frames compared:", len(frames))
print("Saved image:", output_path)


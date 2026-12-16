
import cv2
from ultralytics import YOLO
import os

VIDEO_PATH = "videos/traffic_10fps.mp4"
MODEL_PATH = "yolo11n.pt"
OUTPUT_PATH = "outputs/small_detections_preview.mp4"

CONFIDENCE = 0.15
IMAGE_SIZE = 1280
CLASSES = [1, 3]
SMALL_SIZE = 40

os.makedirs("outputs", exist_ok=True)

print("Loading YOLO11 Nano...")
model = YOLO(MODEL_PATH)

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError("Could not open input video.")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(
    OUTPUT_PATH, fourcc, fps, (width, height)
)

frame_count = 0
small_count = 0

print("\nHighlighting small vehicle detections...")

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

    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

            box_width = x2 - x1
            box_height = y2 - y1

            if box_width < SMALL_SIZE and box_height < SMALL_SIZE:
                small_count += 1

                class_id = int(box.cls[0])
                label = "Motorcycle" if class_id == 3 else "Bicycle"

                cv2.rectangle(
                    frame, (x1, y1), (x2, y2),
                    (0, 0, 255), 2
                )

                cv2.putText(
                    frame,
                    f"SMALL {label}",
                    (x1, max(y1 - 7, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 0, 255),
                    1
                )

    writer.write(frame)
    frame_count += 1

    if frame_count % 50 == 0:
        print(f"Processed {frame_count} frames...")

cap.release()
writer.release()

print("\nVisualization completed!")
print(f"Frames processed: {frame_count}")
print(f"Small detection instances: {small_count}")
print(f"Output video: {OUTPUT_PATH}")

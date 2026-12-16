
import cv2
from ultralytics import YOLO
import os
import time

# Input and output paths
input_video = "videos/traffic_10fps.mp4"
output_video = "outputs/detection_output.mp4"

os.makedirs("outputs", exist_ok=True)

# Load YOLO11 Nano
print("Loading YOLO11 model...")
model = YOLO("yolo11n.pt")

# Vehicle classes:
# 1 = Bicycle
# 3 = Motorcycle
vehicle_classes = [1, 3]

# Open input video
cap = cv2.VideoCapture(input_video)

if not cap.isOpened():
    print("Error: Cannot open video.")
    exit()

# Read video properties
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

# Create output writer
fourcc = cv2.VideoWriter_fourcc(*"mp4v")

out = cv2.VideoWriter(
    output_video,
    fourcc,
    fps,
    (width, height)
)

if not out.isOpened():
    print("Error: Cannot create output video.")
    cap.release()
    exit()

print("\nStarting vehicle detection...")
print("Total frames:", total_frames)

frame_count = 0
total_detections = 0

start_time = time.time()

while True:

    success, frame = cap.read()

    if not success:
        break

    # Run YOLO detection
    results = model.predict(
        frame,
        imgsz=1280,
        conf=0.15,
        classes=vehicle_classes,
        verbose=False
    )

    result = results[0]

    # Count detected vehicles
    detections = len(result.boxes)
    total_detections += detections

    # Draw bounding boxes and labels
    annotated_frame = result.plot()

    # Save annotated frame
    out.write(annotated_frame)

    frame_count += 1

    if frame_count % 50 == 0:
        print(
            f"Processed {frame_count}/{total_frames} frames"
        )

# Release resources
cap.release()
out.release()

end_time = time.time()

elapsed_time = end_time - start_time

print("\nDetection completed!")
print("Output video:", output_video)
print("Frames processed:", frame_count)
print("Total detections across frames:", total_detections)
print("Processing time:", round(elapsed_time, 2), "seconds")
print("Processing FPS:", round(frame_count / elapsed_time, 2))

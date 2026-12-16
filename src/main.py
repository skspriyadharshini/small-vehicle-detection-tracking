
import cv2
import time
import os
from ultralytics import YOLO

from track_manager import TrackManager


# --------------------------------------------
# CONFIGURATION
# --------------------------------------------

INPUT_VIDEO = "videos/traffic_10fps.mp4"
OUTPUT_VIDEO = "outputs/tracked_output_v2.mp4"

MODEL_PATH = "yolo11n.pt"

CONFIDENCE = 0.15
IMAGE_SIZE = 1280

# Bicycle = 1, Motorcycle = 3
VEHICLE_CLASSES = [1, 3]

DT = 0.1
MAX_AGE = 5
MIN_HITS = 3


# --------------------------------------------
# INITIALIZATION
# --------------------------------------------

os.makedirs("outputs", exist_ok=True)

print("Loading YOLO11 Nano...")
model = YOLO(MODEL_PATH)

manager = TrackManager(
    dt=DT,
    max_age=MAX_AGE,
    min_hits=MIN_HITS
)

cap = cv2.VideoCapture(INPUT_VIDEO)

if not cap.isOpened():
    raise RuntimeError("Could not open input video")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

out = cv2.VideoWriter(
    OUTPUT_VIDEO,
    fourcc,
    fps,
    (width, height)
)

if not out.isOpened():
    cap.release()
    raise RuntimeError("Could not create output video")


# --------------------------------------------
# PROCESS VIDEO
# --------------------------------------------

frame_count = 0
total_detections = 0
total_tracks_displayed = 0

start_time = time.time()

print("\nStarting detection and tracking...")

while True:

    success, frame = cap.read()

    # Stop safely if no frame is available
    if not success or frame is None:
        print("Video reading completed.")
        break

    # ----------------------------------------
    # STEP 1: YOLO DETECTION
    # ----------------------------------------

    results = model.predict(
        frame,
        imgsz=IMAGE_SIZE,
        conf=CONFIDENCE,
        classes=VEHICLE_CLASSES,
        device="cpu",
        verbose=False
    )

    detections = []

    for box in results[0].boxes:

        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()

        detections.append([
            float(x1),
            float(y1),
            float(x2),
            float(y2)
        ])

    total_detections += len(detections)

    # ----------------------------------------
    # STEP 2: CUSTOM TRACKING
    # ----------------------------------------

    active_tracks = manager.update(detections)

    # ----------------------------------------
    # STEP 3: DRAW TRACKS
    # ----------------------------------------

    annotated_frame = frame.copy()

    # Remember label positions within this frame
    occupied_labels = []

    for track in active_tracks:

        x1, y1, x2, y2 = track.get_bbox()

        x1, y1, x2, y2 = map(
            int, [x1, y1, x2, y2]
        )

        track_id = track.track_id

        total_tracks_displayed += 1

        # Draw bounding box
        cv2.rectangle(
            annotated_frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        label = f"Vehicle ID: {track_id}"

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 2

        (text_width, text_height), baseline = cv2.getTextSize(
            label, font, font_scale, thickness
        )

        label_x = max(
            0,
            min(x1, width - text_width - 8)
        )

        label_height = text_height + baseline + 8

        candidate_positions = []

        # Try positions above and below the bounding box
        for offset in range(0, height, label_height + 5):

            candidate_positions.append(
                y1 - label_height - offset
            )

            candidate_positions.append(
                y1 + 5 + offset
            )

        label_y = None

        for candidate_y in candidate_positions:

            candidate_y = max(
                0,
                min(candidate_y, height - label_height)
            )

            new_rect = (
                label_x,
                candidate_y,
                label_x + text_width + 8,
                candidate_y + label_height
            )

            overlap = False

            for old_rect in occupied_labels:

                if (
                    new_rect[0] < old_rect[2]
                    and new_rect[2] > old_rect[0]
                    and new_rect[1] < old_rect[3]
                    and new_rect[3] > old_rect[1]
                ):
                    overlap = True
                    break

            if not overlap:

                label_y = candidate_y
                occupied_labels.append(new_rect)
                break

        # Draw label if a free position is available
        if label_y is not None:

            cv2.rectangle(
                annotated_frame,
                (label_x, label_y),
                (label_x + text_width + 8,
                 label_y + label_height),
                (0, 140, 0),
                -1
            )

            cv2.putText(
                annotated_frame,
                label,
                (label_x + 4, label_y + text_height + 2),
                font,
                font_scale,
                (255, 255, 255),
                thickness
            )

    # ----------------------------------------
    # STEP 4: SAVE FRAME
    # ----------------------------------------

    out.write(annotated_frame)

    frame_count += 1

    if frame_count % 50 == 0:

        print(
            f"Processed {frame_count}/{total_frames} "
            f"| Detections: {total_detections} "
            f"| Displayed tracks: {total_tracks_displayed}"
        )


# --------------------------------------------
# RELEASE RESOURCES
# --------------------------------------------

cap.release()
out.release()

elapsed_time = time.time() - start_time

processing_fps = (
    frame_count / elapsed_time
    if elapsed_time > 0 else 0
)

print("\nTracking completed!")
print("------------------------------")
print("Output video:", OUTPUT_VIDEO)
print("Frames processed:", frame_count)
print("Total detections:", total_detections)
print("Total displayed track observations:", total_tracks_displayed)
print("Processing time:", round(elapsed_time, 2), "seconds")
print("Processing FPS:", round(processing_fps, 2))
print("------------------------------")

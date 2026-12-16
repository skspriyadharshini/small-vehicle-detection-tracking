
import cv2
import os

video_path = "videos/traffic_original.mp4"

output_folder = "results/sample_frames"
os.makedirs(output_folder, exist_ok=True)

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)

duration = total_frames / fps

timestamps = [2, 10, 18, 26, 34, 42]

print("Extracting sample frames...")

for timestamp in timestamps:

    frame_number = int(timestamp * fps)

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

    success, frame = cap.read()

    if success:
        filename = f"frame_{timestamp}s.jpg"

        output_path = os.path.join(
            output_folder, filename
        )

        cv2.imwrite(output_path, frame)

        print("Saved:", output_path)

    else:
        print("Could not extract frame at", timestamp)

cap.release()

print("Frame extraction completed!")

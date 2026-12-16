
import cv2
import os

# Input and output video paths
input_path = "videos/traffic_original.mp4"
output_path = "videos/traffic_10fps.mp4"

# Target video properties
target_width = 1280
target_height = 720
target_fps = 10

# Open original video
cap = cv2.VideoCapture(input_path)

if not cap.isOpened():
    print("Error: Cannot open input video.")
    exit()

# Read original video properties
original_fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

duration = total_frames / original_fps

print("Original FPS:", original_fps)
print("Original frames:", total_frames)
print("Original duration:", round(duration, 2))

# Create output video writer
fourcc = cv2.VideoWriter_fourcc(*"mp4v")

out = cv2.VideoWriter(
    output_path,
    fourcc,
    target_fps,
    (target_width, target_height)
)

if not out.isOpened():
    print("Error: Cannot create output video.")
    cap.release()
    exit()

frame_index = 0
output_count = 0
next_output_time = 0.0

print("\nProcessing video...")

while True:

    success, frame = cap.read()

    if not success:
        break

    current_time = frame_index / original_fps

    if current_time + 1e-9 >= next_output_time:

        resized_frame = cv2.resize(
            frame,
            (target_width, target_height)
        )

        out.write(resized_frame)

        output_count += 1
        next_output_time += 1.0 / target_fps

    frame_index += 1

# Release resources
cap.release()
out.release()

# Display results
print("\nPreprocessing completed!")

print("Output video:", output_path)
print("Output resolution:", target_width, "x", target_height)
print("Output FPS:", target_fps)
print("Output frames:", output_count)
print("Expected duration:", round(output_count / target_fps, 2), "seconds")

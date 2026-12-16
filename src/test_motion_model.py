

from motion_model import KalmanFilter

# First motorcycle detection
initial_box = [100, 200, 140, 240]

tracker = KalmanFilter(initial_box, dt=0.1)

print("Initial detection:")
print(tracker.get_bbox())

# Simulate motorcycle moving right
detections = [
    [110, 200, 150, 240],
    [120, 200, 160, 240],
    [130, 200, 170, 240],
    [140, 200, 180, 240],
]

print("\nUpdating with moving vehicle detections:")

for i, detection in enumerate(detections):

    tracker.predict()

    updated = tracker.update(detection)

    print(f"Frame {i + 2}:")
    print("Detection:", detection)
    print("Estimated:", updated)
    print("Estimated velocity:", tracker.state[4:6])

# Predict without another detection
print("\nPredicting next position without detection:")

predicted = tracker.predict()

print("Predicted bounding box:", predicted)
print("Predicted velocity:", tracker.state[4:6])

print("\nMoving vehicle test completed!")

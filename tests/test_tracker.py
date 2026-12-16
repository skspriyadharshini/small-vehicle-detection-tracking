
from tracker import (
    calculate_iou,
    calculate_center_distance,
    match_detections
)

# Previous predicted vehicle positions
predicted_boxes = [
    [100, 100, 150, 150],
    [300, 100, 350, 150],
    [500, 100, 550, 150]
]

# New YOLO detections
detections = [
    [305, 102, 355, 152],
    [105, 100, 155, 150],
    [700, 100, 750, 150]
]

print("IoU:", calculate_iou(
    predicted_boxes[0], detections[1]
))

print("Center distance:", calculate_center_distance(
    predicted_boxes[0], detections[1]
))

matches, unmatched_tracks, unmatched_detections = (
    match_detections(predicted_boxes, detections)
)

print("\nMatching results:")
print("Matches:", matches)
print("Unmatched tracks:", unmatched_tracks)
print("Unmatched detections:", unmatched_detections)

print("\nHungarian matching test completed!")

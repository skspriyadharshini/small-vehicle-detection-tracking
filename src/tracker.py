
import numpy as np
from scipy.optimize import linear_sum_assignment


def calculate_iou(box1, box2):

    # Find intersection coordinates
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])

    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    # Calculate intersection area
    width = max(0, x2 - x1)
    height = max(0, y2 - y1)

    intersection = width * height

    # Calculate individual areas
    area1 = max(0, box1[2] - box1[0]) * max(
        0, box1[3] - box1[1]
    )

    area2 = max(0, box2[2] - box2[0]) * max(
        0, box2[3] - box2[1]
    )

    union = area1 + area2 - intersection

    if union == 0:
        return 0.0

    return intersection / union


def calculate_center_distance(box1, box2):

    center1 = np.array([
        (box1[0] + box1[2]) / 2,
        (box1[1] + box1[3]) / 2
    ])

    center2 = np.array([
        (box2[0] + box2[2]) / 2,
        (box2[1] + box2[3]) / 2
    ])

    return np.linalg.norm(center1 - center2)



def calculate_association_cost(predicted_box, detection_box):

    iou = calculate_iou(predicted_box, detection_box)

    distance = calculate_center_distance(
        predicted_box, detection_box
    )

    # Reject detections that are too far from the predicted position.
    MAX_CENTER_DISTANCE = 120

    if distance > MAX_CENTER_DISTANCE:
        return 1000000.0

    # Lower cost means a better match.
    cost = (
        0.6 * (1 - iou)
        + 0.4 * min(distance / 100, 1.0)
    )

    return cost




def match_detections(predicted_boxes, detections):

    if len(predicted_boxes) == 0 or len(detections) == 0:
        return (
            [],
            list(range(len(predicted_boxes))),
            list(range(len(detections)))
        )

    cost_matrix = np.zeros(
        (len(predicted_boxes), len(detections))
    )

    for i, predicted_box in enumerate(predicted_boxes):

        for j, detection_box in enumerate(detections):

            cost_matrix[i, j] = calculate_association_cost(
                predicted_box, detection_box
            )

    # Hungarian algorithm finds the lowest-cost assignments.
    rows, cols = linear_sum_assignment(cost_matrix)

    matches = []

    unmatched_tracks = set(range(len(predicted_boxes)))
    unmatched_detections = set(range(len(detections)))

    MAX_COST = 0.7

    for row, col in zip(rows, cols):

        if cost_matrix[row, col] <= MAX_COST:

            matches.append((row, col))

            unmatched_tracks.discard(row)
            unmatched_detections.discard(col)

    return (
        matches,
        list(unmatched_tracks),
        list(unmatched_detections)
    )


class Track:

    def __init__(self, track_id, bbox, dt=0.1, min_hits=3):

        from motion_model import KalmanFilter

        self.track_id = track_id
        self.kalman = KalmanFilter(bbox, dt)

        self.hits = 1
        self.age = 1
        self.time_since_update = 0

        self.confirmed = False
        self.min_hits = min_hits

        # Store observed vehicle center positions
        self.position_history = []

        self.motion_confirmed = False

        self.add_position(bbox)

    def add_position(self, bbox):

        center_x = (bbox[0] + bbox[2]) / 2
        center_y = (bbox[1] + bbox[3]) / 2

        self.position_history.append(
            np.array([center_x, center_y])
        )

        # Keep only the latest 10 observations
        if len(self.position_history) > 10:
            self.position_history.pop(0)

    def predict(self):

        self.age += 1
        self.time_since_update += 1

        return self.kalman.predict()

    def update(self, bbox):

        self.kalman.update(bbox)

        self.hits += 1
        self.time_since_update = 0

        self.add_position(bbox)

        if self.hits >= self.min_hits:
            self.confirmed = True

        # Check actual displacement over observed positions
        if len(self.position_history) >= 5:

            first_position = self.position_history[0]
            last_position = self.position_history[-1]

            displacement = np.linalg.norm(
                last_position - first_position
            )

            # Initial experimental threshold: 8 pixels
            if displacement >= 8:
                self.motion_confirmed = True

    def get_bbox(self):

        return self.kalman.get_bbox()

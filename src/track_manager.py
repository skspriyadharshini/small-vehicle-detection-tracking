
from tracker import Track, match_detections


class TrackManager:

    def __init__(self, dt=0.1, max_age=5, min_hits=3):

        self.dt = dt
        self.max_age = max_age
        self.min_hits = min_hits

        self.tracks = []
        self.next_id = 1

    def update(self, detections):

        # Step 1: Predict existing tracks
        predicted_boxes = []

        for track in self.tracks:
            predicted_box = track.predict()
            predicted_boxes.append(predicted_box)

        # Step 2: Associate detections with tracks
        matches, unmatched_tracks, unmatched_detections = (
            match_detections(predicted_boxes, detections)
        )

        # Step 3: Update matched tracks
        for track_index, detection_index in matches:

            self.tracks[track_index].update(
                detections[detection_index]
            )

        # Step 4: Handle unmatched tracks
        for track_index in unmatched_tracks:

            track = self.tracks[track_index]

            if track.time_since_update > self.max_age:
                track.confirmed = False
                track.motion_confirmed = False

        # Step 5: Remove expired tracks
        self.tracks = [
            track for track in self.tracks
            if track.time_since_update <= self.max_age
        ]

        # Step 6: Create new tracks
        for detection_index in unmatched_detections:

            new_track = Track(
                self.next_id,
                detections[detection_index],
                self.dt,
                self.min_hits
            )

            self.tracks.append(new_track)
            self.next_id += 1

        # Step 7: Return confirmed moving tracks only
        active_tracks = [
            track for track in self.tracks
            if track.confirmed
            and track.motion_confirmed
            and track.time_since_update == 0
        ]

        return active_tracks

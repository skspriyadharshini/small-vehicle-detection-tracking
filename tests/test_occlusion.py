
from track_manager import TrackManager

manager = TrackManager(
    dt=0.1,
    max_age=5,
    min_hits=3
)

frames = [
    [[100, 100, 140, 140]],
    [[110, 100, 150, 140]],
    [[120, 100, 160, 140]],
    [],
    [],
    [[150, 100, 190, 140]],
    [[160, 100, 200, 140]],
]
original_id = None


for frame_number, detections in enumerate(frames, start=1):

    active_tracks = manager.update(detections)

    print(f"\nFrame {frame_number}")

    for track in manager.tracks:
        print(
            f"Track ID: {track.track_id}, "
            f"Hits: {track.hits}, "
            f"Missing frames: {track.time_since_update}, "
            f"Confirmed: {track.confirmed}"
        )

    if not active_tracks:
        print("No active moving tracks displayed.")

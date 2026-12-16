
from track_manager import TrackManager

manager = TrackManager(
    dt=0.1,
    max_age=5,
    min_hits=3
)

frames = [
    [
        [100, 100, 140, 140],
        [300, 100, 340, 140]
    ],
    [
        [100, 100, 140, 140],
        [310, 100, 350, 140]
    ],
    [
        [100, 100, 140, 140],
        [320, 100, 360, 140]
    ],
    [
        [100, 100, 140, 140],
        [330, 100, 370, 140]
    ],
    [
        [100, 100, 140, 140],
        [340, 100, 380, 140]
    ],
    [
        [100, 100, 140, 140],
        [350, 100, 390, 140]
    ]
]

for frame_number, detections in enumerate(frames, start=1):

    active_tracks = manager.update(detections)

    print(f"\nFrame {frame_number}")

    for track in active_tracks:
        print(
            f"Vehicle ID: {track.track_id}, "
            f"Bounding box: {track.get_bbox()}"
        )

print("\nStationary vs moving test completed!")

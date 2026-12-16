
# Small Vehicle Detection and Tracking

## Project Overview

This project focuses on detecting and tracking small vehicles, particularly two-wheelers such as motorcycles and bicycles, in traffic video footage.

The system uses YOLO11 Nano for vehicle detection and a custom multi-object tracking algorithm to assign and maintain vehicle IDs across video frames.

The tracker is developed using a Kalman Filter for motion prediction and the Hungarian Algorithm for associating detected vehicles with existing tracks.

The system also includes a basic motion-based filtering mechanism to prevent stationary or parked vehicles from being displayed as active tracks.

## Project Objectives

- Detect motorcycles and bicycles in traffic videos.
- Identify and track moving two-wheelers across consecutive frames.
- Assign consistent IDs to detected vehicles.
- Filter out stationary vehicles.
- Handle short periods of temporary detection loss.
- Evaluate detection and tracking performance on CPU hardware.

## Detection Methodology

### YOLO11 Nano

The project uses YOLO11 Nano (`yolo11n.pt`) from the Ultralytics framework for vehicle detection.

The model was selected because it is lightweight and suitable for CPU-based inference.

### Detection Configuration

- Model: YOLO11 Nano
- Input resolution: 1280 × 720 video frames
- Inference image size: 1280
- Confidence threshold: 0.15
- Target classes:
  - Bicycle (COCO class 1)
  - Motorcycle (COCO class 3)
- Processing device: CPU

### Small Vehicle Detection Strategy

The project uses full-frame YOLO detection on resized 1280 × 720 video frames.

Detections with both bounding-box width and height below 40 pixels are considered small detections for analysis.

A separate tiled-inference experiment was conducted using six overlapping image tiles.

The comparison across five sample frames produced:

| Metric | Normal YOLO | Tiled YOLO |
|---|---:|---:|
| Total detections | 53 | 64 |
| Small detections | 2 | 2 |
| Total processing time | 1.76 sec | 3.24 sec |

Although tiled inference produced more detections, visual inspection showed some overlapping bounding boxes that could represent duplicate detections.

Since both methods detected the same number of small vehicles in the five sample frames, normal full-frame YOLO was selected for the current tracking pipeline because it was faster and simpler.

## Tracking Methodology

The project implements a custom multi-object tracking system without using pre-built tracking algorithms such as SORT, DeepSORT, or ByteTrack.

### 1. Kalman Filter

A custom Kalman Filter is used to predict vehicle positions between consecutive frames.

The state vector contains:

- Center X position
- Center Y position
- Bounding-box width
- Bounding-box height
- Horizontal velocity
- Vertical velocity
- Width velocity
- Height velocity

The Kalman Filter predicts the next vehicle position and updates its state when a new detection is associated with the track.

### 2. Data Association

The Hungarian Algorithm, implemented using SciPy's `linear_sum_assignment`, is used to associate new detections with existing tracks.

The association cost combines:

- Bounding-box Intersection over Union (IoU).
- Euclidean distance between bounding-box centers.

The cost function is:

Cost = 0.6 × (1 - IoU) + 0.4 × Normalized Distance

A distance gate of 120 pixels rejects detections that are too far from predicted track positions.

### 3. Track Management

Each track maintains:

- Unique vehicle ID
- Kalman Filter state
- Number of successful detections
- Track age
- Number of consecutive missing frames
- Vehicle position history

### 4. Track Confirmation and Removal

A track is confirmed after at least three successful detections.

Tracks are retained for up to five missing frames before being removed.

New detections that cannot be associated with existing tracks are used to create new tracks.

### 5. Stationary Vehicle Filtering

The tracker stores recent vehicle center positions and calculates displacement over the observation history.

A track is marked as moving when its observed displacement reaches at least 8 pixels after five or more observations.

Only confirmed moving tracks are displayed in the output video.

## Hardware Specifications

The project was executed on a CPU-only system.

| Component | Specification |
|---|---|
| Processor | AMD Ryzen 5 5600H with Radeon Graphics |
| RAM | 7.4 GB reported by Windows |
| Operating System | Windows 64-bit |
| Processing Device | CPU |
| GPU Acceleration | Not used |

## Performance Evaluation

The complete tracking pipeline was tested on a traffic video with the following properties:

| Parameter | Value |
|---|---|
| Original video resolution | 1920 × 1080 |
| Processed video resolution | 1280 × 720 |
| Video frame rate | 10 FPS |
| Total video frames | 444 |
| Video duration | Approximately 44.4 seconds |

### Detection and Tracking Results

| Metric | Result |
|---|---:|
| Total detections | 4,528 |
| Displayed track observations | 2,611 |
| Processing time | 119.32 seconds |
| Processing speed | 3.72 FPS |

The processing speed is lower than the input video frame rate because inference and tracking were performed using CPU processing.

The system currently supports offline video processing rather than real-time tracking.

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/skspriyadharshini/small-vehicle-detection-tracking.git
cd small-vehicle-tracking
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

### 3. Activate the Environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Download the YOLO Model

The Ultralytics framework downloads `yolo11n.pt` automatically when the model is first loaded, if it is not already available.

## Running the Project

Place the input traffic video inside the `videos` directory.

Run the complete detection and tracking pipeline:

```bash
python src/main.py
```

The annotated tracking video will be generated inside the `outputs` directory.

## Project Structure

```text
small-vehicle-tracking/
│
├── src/
│   ├── main.py
│   ├── detect_vehicles.py
│   ├── tiled_detection.py
│   ├── analyze_small_detections.py
│   ├── visualize_small_detections.py
│   ├── compare_detection_methods.py
│   ├── motion_model.py
│   ├── tracker.py
│   ├── track_manager.py
│   ├── test_tracker.py
│   ├── test_track_manager.py
│   └── test_occlusion.py
│
├── videos/
│   └── traffic_10fps.mp4
│
├── outputs/
│   └── tracked_output_v2.mp4
│
├── requirements.txt
└── README.md
```
## Assumptions

- The input video contains traffic scenes with visible two-wheelers.
- The target vehicle classes are bicycles and motorcycles.
- A detection with both bounding-box dimensions below 40 pixels is treated as a small detection for analysis.
- Vehicle movement is estimated using changes in observed bounding-box center positions.
- The current tracking configuration uses a fixed distance threshold and track lifecycle parameters.

## Input Video and Attribution

The traffic video used for this project was downloaded from Pexels.

- **Video:** [Vehicles Travelling And Flow Of Traffic On The Road](https://www.pexels.com/video/vehicles-travelling-and-flow-of-traffic-on-the-road-3691658/)
- **Creator:** Ha Dong Nguyen
- **Source:** Pexels
- **Original resolution:** 1920 × 1080
- **Original frame rate:** 59.94 FPS
- **Duration:** Approximately 44 seconds

The original video was resized to 1280 × 720 and converted to 10 FPS for this project.

The video is used for educational and vehicle detection and tracking purposes.
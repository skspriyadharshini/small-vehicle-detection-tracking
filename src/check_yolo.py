
import torch
from ultralytics import YOLO

print("PyTorch version:", torch.__version__)

print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("Running on CPU")

print("\nLoading YOLO11 Nano model...")

model = YOLO("yolo11n.pt")

print("YOLO11 model loaded successfully!")

print("\nAvailable vehicle classes:")

for class_id, class_name in model.names.items():
    if class_name in ["bicycle", "motorcycle", "car", "bus", "truck"]:
        print(class_id, ":", class_name)

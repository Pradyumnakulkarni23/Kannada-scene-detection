from ultralytics import YOLO
import cv2
from collections import Counter

# =========================================================
# YOLO VIDEO ANALYSIS
# =========================================================

print("=" * 70)
print("MODALITY 1: VIDEO ANALYSIS")
print("=" * 70)

print("\n[Step 1: Video Loading]")
print(" -> Task      : Load input surveillance video.")
print(" -> Algorithm : OpenCV VideoCapture")

print("\n[Step 2: Frame Extraction]")
print(" -> Task      : Extract video frames at intervals.")
print(" -> Algorithm : Frame Sampling")

print("\n[Step 3: Object Detection]")
print(" -> Task      : Detect objects from video frames.")
print(" -> Algorithm : YOLOv8 Object Detection")

print("\n[Step 4: Object Classification]")
print(" -> Task      : Identify vehicles and people.")
print(" -> Classes   : Person, Car, Truck, Bus, Motorcycle")

print("\n[Step 5: Video Analysis]")
print(" -> Task      : Generate scene-level object summary.")
print(" -> Method    : Object Frequency Counting")

# =========================================================
# LOAD YOLO MODEL
# =========================================================

model = YOLO("yolov8s.pt")

# =========================================================
# INPUT VIDEO
# =========================================================

video_path = "test.mp4"

# =========================================================
# OPEN VIDEO
# =========================================================

cap = cv2.VideoCapture(video_path)

frame_count = 0

detected_objects = []

# =========================================================
# FRAME PROCESSING
# =========================================================

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_count += 1

    # PROCESS EVERY 20TH FRAME
    if frame_count % 20 != 0:
        continue

    results = model(
        frame,
        conf=0.45,
        verbose=False
    )

    for r in results:

        for box in r.boxes:

            cls = int(box.cls[0])

            name = model.names[cls]

            detected_objects.append(name)

    # LIMIT TOTAL FRAMES
    if frame_count >= 120:
        break

cap.release()

# =========================================================
# OBJECT COUNTING
# =========================================================

counter = Counter(detected_objects)

# =========================================================
# OUTPUT
# =========================================================

print("\n" + "=" * 70)
print("VIDEO ANALYSIS RESULTS")
print("=" * 70)

for obj, count in counter.items():

    if count >= 2:

        print("-", obj)

print("\n[OK] YOLO VIDEO ANALYSIS COMPLETED.")
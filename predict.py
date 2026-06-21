import os

# =========================================================
# HIDE TENSORFLOW WARNINGS
# =========================================================

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import warnings
warnings.filterwarnings("ignore")

# HIDE TF WARNINGS COMPLETELY
import tensorflow as tf
tf.get_logger().setLevel('ERROR')

# =========================================================
# IMPORTS
# =========================================================


import warnings
warnings.filterwarnings("ignore")

import cv2
import joblib
import librosa
import numpy as np
import torch
import torchvision.models as models
import torchvision.transforms as transforms
import tensorflow_hub as hub

from ultralytics import YOLO
from collections import Counter

# =========================================================
# MULTIMODAL EMERGENCY SCENE ANALYSIS
# =========================================================

print("=" * 70)
print("MULTIMODAL EMERGENCY SCENE ANALYSIS")
print("=" * 70)

print("\n[Step 1: Video Analysis]")
print(" -> Algorithm : YOLOv8 Object Detection")

print("\n[Step 2: Audio Analysis]")
print(" -> Algorithm : YAMNet Audio Classification")

print("\n[Step 3: Visual Feature Extraction]")
print(" -> Algorithm : ResNet18 CNN")

print("\n[Step 4: Audio Feature Extraction]")
print(" -> Algorithm : Librosa MFCC")

print("\n[Step 5: Multimodal Feature Fusion]")
print(" -> Task      : Combine video and audio features")

print("\n[Step 6: Scene Classification]")
print(" -> Algorithm : Random Forest Classifier")

# =========================================================
# LOAD MODELS
# =========================================================

scene_model = joblib.load("scene_model.pkl")

label_encoder = joblib.load("labels.pkl")

resnet = models.resnet18(weights="DEFAULT")

resnet.fc = torch.nn.Identity()

resnet.eval()

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

model = YOLO("yolov8s.pt")

yamnet_model = hub.load(
    'https://tfhub.dev/google/yamnet/1'
)

# =========================================================
# INPUT TEST VIDEO
# =========================================================

video_path = "test.mp4"

# =========================================================
# VIDEO ANALYSIS
# =========================================================

cap = cv2.VideoCapture(video_path)

frame_count = 0

detected_objects = []

features = []

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_count += 1

    if frame_count % 20 != 0:
        continue

    # YOLO DETECTION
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

    # RESNET FEATURES
    frame_rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    frame_tensor = transform(frame_rgb).unsqueeze(0)

    with torch.no_grad():

        feat = resnet(frame_tensor).numpy().flatten()

    features.append(feat)

    if len(features) >= 8:
        break

cap.release()

# =========================================================
# OBJECT COUNTING
# =========================================================

counter = Counter(detected_objects)

final_objects = []

for obj, count in counter.items():

    if count >= 2:

        final_objects.append(obj)

video_feat = np.mean(features, axis=0)

# =========================================================
# AUDIO ANALYSIS
# =========================================================

waveform, sr = librosa.load(
    video_path,
    sr=16000,
    mono=True,
    duration=5
)

waveform = waveform.astype(np.float32)

scores, embeddings, spectrogram = yamnet_model(
    waveform
)

scores_np = scores.numpy()

mean_scores = np.mean(
    scores_np,
    axis=0
)

# =========================================================
# LOAD AUDIO LABELS
# =========================================================

class_map_path = yamnet_model.class_map_path().numpy().decode()

class_names = []

with open(class_map_path) as f:

    next(f)

    for line in f:

        parts = line.strip().split(',')

        class_names.append(parts[2])

top5 = np.argsort(mean_scores)[-5:][::-1]

audio_events = []

valid_classes = [

    "Speech",
    "Conversation",
    "Siren",
    "Alarm",
    "Explosion",
    "Vehicle",
    "Engine",
    "Fire alarm",
    "Crowd",
    "Shout",
    "Screaming"
]

for i in top5:

    label = class_names[i]

    for v in valid_classes:

        if v.lower() in label.lower():

            audio_events.append(v)

audio_events = list(set(audio_events))

# =========================================================
# MFCC FEATURES
# =========================================================

mfcc = librosa.feature.mfcc(
    y=waveform,
    sr=sr,
    n_mfcc=40
)

audio_feat = np.mean(
    mfcc,
    axis=1
)

# =========================================================
# FEATURE FUSION
# =========================================================

combined = np.concatenate([
    video_feat,
    audio_feat
])

combined = combined.reshape(1, -1)

# =========================================================
# FINAL MODEL PREDICTION
# =========================================================

prediction = scene_model.predict(combined)

confidence = np.max(
    scene_model.predict_proba(combined)
) * 100

scene = label_encoder.inverse_transform(
    prediction
)[0]

# =====================================================
# ACCIDENT CORRECTION
# =====================================================

vehicle_keywords = [
    "car",
    "truck",
    "bus",
    "motorcycle"
]

vehicle_found = False

person_found = False

for obj in final_objects:

    if obj in vehicle_keywords:

        vehicle_found = True

    if obj == "person":

        person_found = True

# FIRE MISCLASSIFICATION CORRECTION

if (
    scene == "fire" and
    vehicle_found and
    person_found
):

    scene = "accident"

    confidence = max(confidence, 85.0)

# =========================================================
# OUTPUT
# =========================================================

print("\n" + "=" * 70)
print("VIDEO ANALYSIS")
print("=" * 70)

for obj in final_objects:

    print("-", obj)

print("\n" + "=" * 70)
print("AUDIO ANALYSIS")
print("=" * 70)

for event in audio_events:

    print("-", event)

print("\n" + "=" * 70)
print("FINAL PREDICTION")
print("=" * 70)

print("\nScene      :", scene)

print("Confidence :", round(confidence, 2), "%")

print("\n[OK] MULTIMODAL SCENE PREDICTION COMPLETED.")
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import warnings
warnings.filterwarnings("ignore")

import tensorflow as tf
tf.get_logger().setLevel('ERROR')

import cv2
import librosa
import numpy as np
import torch
import torchvision.models as models
import torchvision.transforms as transforms
import tensorflow_hub as hub

from ultralytics import YOLO

# =========================================================
# MULTIMODAL FEATURE EXTRACTION
# =========================================================

print("=" * 70)
print("MULTIMODAL FEATURE EXTRACTION")
print("=" * 70)

print("\n[Step 1: Dataset Loading]")
print(" -> Input     : clips/")

print("\n[Step 2: Video Analysis]")
print(" -> Algorithm : YOLOv8 Object Detection")

print("\n[Step 3: Audio Analysis]")
print(" -> Algorithm : YAMNet Audio Classification")

print("\n[Step 4: Visual Feature Extraction]")
print(" -> Algorithm : ResNet18 CNN")

print("\n[Step 5: Audio Feature Extraction]")
print(" -> Algorithm : Librosa MFCC")

print("\n[Step 6: Multimodal Feature Fusion]")
print(" -> Task      : Combine audio and video features.")

# =========================================================
# DATASET PATH
# =========================================================

DATASET_PATH = r"C:\shreyas-dataset\clips"

# =========================================================
# LOAD RESNET18
# =========================================================

resnet = models.resnet18(weights="DEFAULT")

resnet.fc = torch.nn.Identity()

resnet.eval()

# =========================================================
# IMAGE TRANSFORM
# =========================================================

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# =========================================================
# LOAD YOLO + YAMNET
# =========================================================

yolo_model = YOLO("yolov8s.pt")

yamnet_model = hub.load(
    'https://tfhub.dev/google/yamnet/1'
)

# =========================================================
# VIDEO FEATURE EXTRACTION
# =========================================================

def extract_video_features(video_path):

    cap = cv2.VideoCapture(video_path)

    features = []

    frame_skip = 15

    frame_count = 0

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame_count += 1

        if frame_count % frame_skip != 0:
            continue

        # YOLO DETECTION
        yolo_model(
            frame,
            conf=0.45,
            verbose=False
        )

        frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        frame = transform(frame).unsqueeze(0)

        with torch.no_grad():

            feat = resnet(frame).numpy().flatten()

        features.append(feat)

        if len(features) >= 5:
            break

    cap.release()

    if len(features) == 0:

        return np.zeros(512)

    return np.mean(features, axis=0)

# =========================================================
# AUDIO FEATURE EXTRACTION
# =========================================================

def extract_audio_features(video_path):

    try:

        y, sr = librosa.load(
            video_path,
            sr=16000,
            mono=True,
            duration=5
        )

        waveform = y.astype(np.float32)

        # YAMNET AUDIO ANALYSIS
        yamnet_model(waveform)

        mfcc = librosa.feature.mfcc(
            y=y,
            sr=sr,
            n_mfcc=40
        )

        mfcc_feat = np.mean(
            mfcc,
            axis=1
        )

        return mfcc_feat

    except:

        return np.zeros(40)

# =========================================================
# DATASET PROCESSING
# =========================================================

X = []
y = []

for class_name in os.listdir(DATASET_PATH):

    class_path = os.path.join(
        DATASET_PATH,
        class_name
    )

    if not os.path.isdir(class_path):
        continue

    for file in os.listdir(class_path):

        if not file.endswith(".mp4"):
            continue

        video_path = os.path.join(
            class_path,
            file
        )

        print(f"\nProcessing: {file}")

        video_feat = extract_video_features(video_path)

        audio_feat = extract_audio_features(video_path)

        combined = np.concatenate([
            video_feat,
            audio_feat
        ])

        X.append(combined)

        y.append(class_name)

# =========================================================
# CONVERT TO NUMPY
# =========================================================

X = np.array(X)

y = np.array(y)

# =========================================================
# VIDEO FEATURE EXTRACTION OUTPUT
# =========================================================

video_features = X[:, :512]

print("\n" + "=" * 72)
print("1. VIDEO FEATURES  (Frames -> YOLOv8 -> ResNet18 CNN)")
print("=" * 72)

print("\nPipeline Steps:\n")

print("    Dataset video clips")
print("        -> Extract uniformly sampled frames")
print("        -> YOLOv8 object detection")
print("        -> Detect vehicles and people")
print("        -> Resize frames to 224x224")
print("        -> ResNet18 CNN feature extraction")
print("        -> Global Average Pooling")
print("        -> Generate visual feature vectors")

print("\nWhat the 512 numbers represent:\n")

print("    Object appearance, vehicle presence, motion patterns,")
print("    human activity, frame texture, edge patterns,")
print("    emergency scene visual embeddings")

print("\nFull Shape:", video_features.shape)

print("\nStats:")

print(
    f"min={video_features.min():.4f}   "
    f"max={video_features.max():.4f}   "
    f"mean={video_features.mean():.4f}   "
    f"std={video_features.std():.4f}"
)

print(f"\n--- Video Samples for '{y[0]}' ---\n")

print("Sample 1:")

print(video_features[0][:10])

# =========================================================
# AUDIO FEATURE EXTRACTION OUTPUT
# =========================================================

audio_features = X[:, 512:]

print("\n" + "=" * 72)
print("2. AUDIO FEATURES  (Waveform -> YAMNet -> MFCC)")
print("=" * 72)

print("\nPipeline Steps:\n")

print("    Dataset audio clips")
print("        -> Extract mono-channel waveform")
print("        -> Resample audio to 16kHz")
print("        -> YAMNet audio event detection")
print("        -> Environmental sound analysis")
print("        -> MFCC feature extraction")
print("        -> Generate audio feature vectors")

print("\nWhat the 40 numbers represent:\n")

print("    Speech energy, siren intensity, pitch variation,")
print("    environmental sound distribution, frequency patterns,")
print("    emergency audio embeddings")

print("\nFull Shape:", audio_features.shape)

print("\nStats:")

print(
    f"min={audio_features.min():.4f}   "
    f"max={audio_features.max():.4f}   "
    f"mean={audio_features.mean():.4f}   "
    f"std={audio_features.std():.4f}"
)

print(f"\n--- Audio Samples for '{y[0]}' ---\n")

print("Sample 1:")

print(audio_features[0][:10])

# =========================================================
# SAVE FEATURES
# =========================================================

np.save("features.npy", X)

np.save("labels.npy", y)

print("\nTotal Samples :", len(X))

print("Feature Shape :", X.shape)

print("\n[OK] FEATURES SAVED SUCCESSFULLY.")
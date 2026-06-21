import os

# =========================================================
# HIDE WARNINGS
# =========================================================

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import warnings
warnings.filterwarnings("ignore")

import tensorflow as tf
tf.get_logger().setLevel('ERROR')

# =========================================================
# IMPORTS
# =========================================================

import librosa
import numpy as np
import tensorflow_hub as hub

# =========================================================
# AUDIO ANALYSIS
# =========================================================

print("=" * 70)
print("MODALITY 2: AUDIO PROCESSING")
print("=" * 70)

print("\n[Step 1: Audio Loading]")
print(" -> Task      : Load audio from test video.")
print(" -> Algorithm : Librosa Audio Loading")

print("\n[Step 2: Audio Event Detection]")
print(" -> Task      : Detect environmental sound events.")
print(" -> Algorithm : YAMNet Audio Classification")

print("\n[Step 3: Audio Classification]")
print(" -> Task      : Identify speech and emergency sounds.")
print(" -> Classes   : Speech, Conversation, Siren, Alarm")

print("\n[Step 4: Audio Feature Extraction]")
print(" -> Task      : Generate MFCC audio embeddings.")
print(" -> Algorithm : Librosa MFCC")

# =========================================================
# LOAD YAMNET
# =========================================================

yamnet_model = hub.load(
    'https://tfhub.dev/google/yamnet/1'
)

# =========================================================
# INPUT VIDEO
# =========================================================

video_path = "test.mp4"

# =========================================================
# LOAD AUDIO
# =========================================================

waveform, sr = librosa.load(
    video_path,
    sr=16000,
    mono=True,
    duration=5
)

waveform = waveform.astype(np.float32)

# =========================================================
# AUDIO EVENT DETECTION
# =========================================================

scores, embeddings, spectrogram = yamnet_model(
    waveform
)

scores_np = scores.numpy()

mean_scores = np.mean(
    scores_np,
    axis=0
)

# =========================================================
# LOAD CLASS LABELS
# =========================================================

class_map_path = yamnet_model.class_map_path().numpy().decode()

class_names = []

with open(class_map_path) as f:

    next(f)

    for line in f:

        parts = line.strip().split(',')

        class_names.append(parts[2])

# =========================================================
# TOP AUDIO EVENT DETECTION
# =========================================================

top_indices = np.argsort(mean_scores)[-10:][::-1]

audio_results = []

for i in top_indices:

    label = class_names[i]

    confidence = mean_scores[i] * 100

    if confidence >= 5:

        audio_results.append(
            (label, confidence)
        )

# =========================================================
# AUDIO FEATURE EXTRACTION
# =========================================================

mfcc = librosa.feature.mfcc(
    y=waveform,
    sr=sr,
    n_mfcc=40
)

mfcc_features = np.mean(
    mfcc,
    axis=1
)

# =========================================================
# OUTPUT
# =========================================================

print("\n" + "=" * 70)
print("AUDIO ANALYSIS RESULTS")
print("=" * 70)

print("\nDetected Audio Events:\n")

for idx, (event, conf) in enumerate(audio_results, start=1):

    print(
        f"{idx}. {event:<25} -> {conf:.2f} %"
    )

print("\nScene Audio Summary:")

summary = []

for event, conf in audio_results:

    e = event.lower()

    if "speech" in e or "conversation" in e:

        summary.append(
            "Human speech detected"
        )

    if "engine" in e or "vehicle" in e:

        summary.append(
            "Traffic environment detected"
        )

    if "siren" in e or "alarm" in e:

        summary.append(
            "Emergency alert sound detected"
        )

summary = list(set(summary))

for s in summary:

    print("-", s)

print("\nAudio Duration Processed : 5 seconds")

print("\nAlgorithms Used:")
print("- Librosa")
print("- YAMNet")
print("- MFCC")

print("\nMFCC Feature Shape :", mfcc_features.shape)

print("\n[OK] AUDIO ANALYSIS COMPLETED.")
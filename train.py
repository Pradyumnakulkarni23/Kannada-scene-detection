import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.preprocessing import LabelEncoder

print("=" * 70)
print("MULTIMODAL MODEL TRAINING")
print("=" * 70)

print("\n[Step 1: Feature Loading]")
print(" -> Input     : features.npy + labels.npy")

print("\n[Step 2: Label Encoding]")
print(" -> Algorithm : LabelEncoder")

print("\n[Step 3: Dataset Splitting]")
print(" -> Train/Test Split : 80/20")

print("\n[Step 4: Scene Classification]")
print(" -> Algorithm : Random Forest Classifier")

print("\n[Step 5: Model Saving]")
print(" -> Output    : scene_model.pkl")

X = np.load("features.npy")
y = np.load("labels.npy")

print("\nTotal Samples :", len(X))
print("Feature Shape :", X.shape)

encoder = LabelEncoder()

y_encoded = encoder.fit_transform(y)

joblib.dump(
    encoder,
    "labels.pkl"
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

print("\nTraining Random Forest model...\n")

model = RandomForestClassifier(
    n_estimators=500,
    random_state=42,
    n_jobs=-1
)

model.fit(
    X_train,
    y_train
)

print("\nEvaluating model...\n")

y_pred = model.predict(X_test)

print(
    classification_report(
        y_test,
        y_pred,
        target_names=encoder.classes_
    )
)

joblib.dump(
    model,
    "scene_model.pkl"
)

print("\n[OK] MODEL TRAINED SUCCESSFULLY.")
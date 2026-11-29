from pathlib import Path
import joblib
import numpy as np

from app.modules.voice_detection.feature_extraction import (
    extract_audio_features
)

# Project root
PROJECT_ROOT = Path(__file__).resolve().parents[4]

# Model location
MODEL_PATH = (
    PROJECT_ROOT
    / "backend"
    / "models"
    / "voice_detection"
    / "checkpoints"
    / "voice_detection_model.joblib"
)

# Audio location
AUDIO_PATH = PROJECT_ROOT / "backend" / "real1.wav"

# Exact feature order
FEATURE_NAMES = [
    "rms",
    "zero_crossing_rate",
    "spectral_centroid",
    "spectral_bandwidth",
] + [f"mfcc_{i}" for i in range(1, 14)]


print("Loading trained model...")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

model = joblib.load(MODEL_PATH)

print("Model loaded:", type(model).__name__)

if not AUDIO_PATH.exists():
    raise FileNotFoundError(f"Audio file not found: {AUDIO_PATH}")


print("\nExtracting audio features...")

with open(AUDIO_PATH, "rb") as audio_file:
    audio_bytes = audio_file.read()

features = extract_audio_features(audio_bytes)

# Arrange features in the required order
feature_values = [
    features[name] for name in FEATURE_NAMES
]

X = np.asarray(feature_values, dtype=float).reshape(1, -1)

print("Extracted features:", X.shape[1])

if X.shape[1] != 17:
    raise ValueError("Expected exactly 17 features.")

if not np.isfinite(X).all():
    raise ValueError("Extracted features contain invalid values.")

print("\nMaking prediction...")

prediction = model.predict(X)[0]
probabilities = model.predict_proba(X)[0]

labels = {
    0: "Genuine Human Speech",
    1: "AI-Generated Speech"
}

print("\n========== AUDIO PREDICTION ==========")
print("Prediction:", labels[int(prediction)])
print(
    "Confidence:",
    round(float(np.max(probabilities)) * 100, 2),
    "%"
)
print("======================================")
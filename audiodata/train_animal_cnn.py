import os
import numpy as np
import librosa
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split

# ===============================
# Config
# ===============================
DATASET_PATH = "dataset"
SAMPLE_RATE = 16000
DURATION = 4
N_MELS = 64
OUTPUT_MODEL = "animal_cnn.tflite"

# ===============================
# Preprocessing
# ===============================
def preprocess_audio(file_path, sr=SAMPLE_RATE, n_mels=N_MELS, duration=DURATION):
    samples = sr * duration
    audio, _ = librosa.load(file_path, sr=sr, duration=duration)
    if len(audio) < samples:
        audio = np.pad(audio, (0, samples - len(audio)))
    else:
        audio = audio[:samples]
    mel_spec = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=n_mels)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    return mel_spec_db

# ===============================
# Load dataset
# ===============================
def load_dataset(base_path):
    X, y, labels = [], [], []
    for i, label in enumerate(sorted(os.listdir(base_path))):
        label_path = os.path.join(base_path, label)
        if not os.path.isdir(label_path):
            continue
        print(f"Loading {label}...")
        for file in os.listdir(label_path):
            if file.endswith(".wav"):
                path = os.path.join(label_path, file)
                features = preprocess_audio(path)
                X.append(features)
                y.append(i)
        labels.append(label)
    X = np.array(X)[..., np.newaxis]
    y = np.array(y)
    return X, y, labels

# ===============================
# Build CNN model
# ===============================
def build_model(input_shape, num_classes):
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

# ===============================
# Main training
# ===============================
print("Loading dataset...")
X, y, LABELS = load_dataset(DATASET_PATH)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Building model...")
model = build_model(X_train.shape[1:], len(LABELS))

print("Training model...")
model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=20, batch_size=8)

# Evaluate
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"✅ Test Accuracy: {test_acc * 100:.2f}%")

# Save as TFLite
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()
with open(OUTPUT_MODEL, "wb") as f:
    f.write(tflite_model)

print(f"✅ Model saved as {OUTPUT_MODEL}")
print(f"✅ Labels: {LABELS}")

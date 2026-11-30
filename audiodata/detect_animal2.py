import os
import time
import glob
import csv
import numpy as np
import librosa
import tensorflow as tf
import subprocess
import requests
from datetime import datetime

# -------------------------------------------------
# TELEGRAM ALERT SETUP
# -------------------------------------------------
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
last_alert_time = 0
ALERT_COOLDOWN = 30  # seconds

def send_telegram_alert(message):
    """Send a Telegram alert with a cooldown."""
    global last_alert_time

    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("Telegram credentials are not configured.")
        return

    current_time = time.time()

    if current_time - last_alert_time < ALERT_COOLDOWN:
        return

    try:
        url = (
            f"https://api.telegram.org/"
            f"bot{TELEGRAM_BOT_TOKEN}/sendMessage"
        )

        data = {
            "chat_id": TELEGRAM_CHAT_ID,
            "text": message
        }

        response = requests.post(
            url,
            data=data,
            timeout=10
        )

        if response.status_code == 200:
            print("Telegram alert sent successfully.")
            last_alert_time = current_time
        else:
            print(
                f"Telegram request failed: "
                f"HTTP {response.status_code}"
            )

    except requests.exceptions.RequestException:
        print("Failed to send Telegram alert.")
# -------------------------------------------------
# CONFIG
# -------------------------------------------------
DRIVE_FOLDER_ID = os.getenv("DRIVE_FOLDER_ID", "")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CNN_MODEL_PATH = os.path.join(BASE_DIR, "animal_cnn.tflite")
YAMNET_MODEL_PATH = os.path.join(BASE_DIR, "yamnet.tflite")
YAMNET_CLASS_MAP = os.path.join(BASE_DIR, "yamnet_class_map.csv")

AUDIO_FOLDER = BASE_DIR
AUDIO_PROCESSED = os.path.join(BASE_DIR, "audio_processed")
LOG_FILE = os.path.join(BASE_DIR, "logs", "detect_log.txt")
PROCESSED_HISTORY = os.path.join(BASE_DIR, "processed_files.txt")

ANIMAL_CLASSES = ["Cat", "Dog", "Elephant", "Lion", "Tiger"]
SAMPLE_RATE = 16000
N_MELS = 64
TARGET_FRAMES = 126

# -------------------------------------------------
# SETUP
# -------------------------------------------------
os.makedirs(AUDIO_PROCESSED, exist_ok=True)
os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
if not os.path.exists(PROCESSED_HISTORY):
    open(PROCESSED_HISTORY, "w").close()

# -------------------------------------------------
# LOGGING
# -------------------------------------------------
def log(msg):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    entry = f"{ts} - {msg}"
    print(entry)
    with open(LOG_FILE, "a") as f:
        f.write(entry + "\n")

# -------------------------------------------------
# DRIVE DOWNLOAD FUNCTION
# -------------------------------------------------
def download_latest_from_drive():

    if not DRIVE_FOLDER_ID:
        log("Google Drive folder ID is not configured.")
        return None

    log("📥 Checking Google Drive folder...")

    result = subprocess.run(
        [
            "gdown",
            "--folder",
            f"https://drive.google.com/drive/folders/{DRIVE_FOLDER_ID}",
            "-O",
            AUDIO_FOLDER,
            "--quiet"
        ],
        capture_output=True,
        text=True
    )

    if result.returncode != 0:
        log("Google Drive download failed.")
        return None

    all_wavs = [
        f for f in glob.glob(
            os.path.join(AUDIO_FOLDER, "*.wav")
        )
        if os.path.isfile(f)
    ]

    if not all_wavs:
        log("❌ No .wav files found in Drive folder.")
        return None

    # Load processed file history
    with open(PROCESSED_HISTORY, "r") as f:
        processed_files = {
            line.strip() for line in f if line.strip()
        }

    # Filter already processed files
    new_files = [
        f for f in all_wavs
        if os.path.basename(f) not in processed_files
    ]

    if not new_files:
        log("⏳ No new files to process.")
        return None

    latest = max(new_files, key=os.path.getctime)

    log(f"🆕 New audio file found: {os.path.basename(latest)}")

    return latest
# -------------------------------------------------
# MODEL LOADING
# -------------------------------------------------
cnn_interpreter = tf.lite.Interpreter(model_path=CNN_MODEL_PATH)
cnn_interpreter.allocate_tensors()
cnn_input_details = cnn_interpreter.get_input_details()
cnn_output_details = cnn_interpreter.get_output_details()

yamnet_interpreter = tf.lite.Interpreter(model_path=YAMNET_MODEL_PATH)
yamnet_interpreter.allocate_tensors()
yamnet_input_details = yamnet_interpreter.get_input_details()
yamnet_output_details = yamnet_interpreter.get_output_details()

yamnet_class_map = []
with open(YAMNET_CLASS_MAP, newline='') as csvfile:
    reader = csv.reader(csvfile)
    next(reader)
    for row in reader:
        name = row[2].strip()
        if name in ANIMAL_CLASSES:
            yamnet_class_map.append((int(row[0]), name))

# -------------------------------------------------
# CNN PROCESSING
# -------------------------------------------------
def preprocess_cnn(file_path):
    audio, _ = librosa.load(file_path, sr=SAMPLE_RATE, duration=3, mono=True)
    expected_len = SAMPLE_RATE * 3
    if len(audio) < expected_len:
        audio = np.pad(audio, (0, expected_len - len(audio)))
    else:
        audio = audio[:expected_len]

    hop_length = int(len(audio) / TARGET_FRAMES)
    mel = librosa.feature.melspectrogram(
        y=audio, sr=SAMPLE_RATE, n_mels=N_MELS, n_fft=1024, hop_length=hop_length
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)

    if mel_db.shape[1] < TARGET_FRAMES:
        mel_db = np.pad(mel_db, ((0, 0), (0, TARGET_FRAMES - mel_db.shape[1])), mode='constant')
    else:
        mel_db = mel_db[:, :TARGET_FRAMES]

    mel_db = np.expand_dims(mel_db, axis=(0, -1))
    return mel_db.astype(np.float32)

def predict_cnn(file_path):
    input_data = preprocess_cnn(file_path)
    cnn_interpreter.set_tensor(cnn_input_details[0]['index'], input_data)
    cnn_interpreter.invoke()
    output_data = cnn_interpreter.get_tensor(cnn_output_details[0]['index'])
    idx = np.argmax(output_data)
    return ANIMAL_CLASSES[idx], float(np.max(output_data))

# -------------------------------------------------
# YAMNET PROCESSING
# -------------------------------------------------
def predict_yamnet(file_path):
    try:
        waveform, _ = librosa.load(file_path, sr=SAMPLE_RATE, mono=True)
        waveform = np.asarray(waveform, dtype=np.float32)
        input_len = yamnet_input_details[0]['shape'][0]
        if len(waveform) < input_len:
            waveform = np.pad(waveform, (0, input_len - len(waveform)))
        else:
            waveform = waveform[:input_len]

        yamnet_interpreter.set_tensor(yamnet_input_details[0]['index'], waveform)
        yamnet_interpreter.invoke()
        scores = yamnet_interpreter.get_tensor(yamnet_output_details[0]['index'])[0]

        animal_scores = {name: scores[idx] for idx, name in yamnet_class_map}
        top_animal = max(animal_scores, key=animal_scores.get)
        return top_animal, float(animal_scores[top_animal])
    except Exception as e:
        log(f"⚠️ Error in YAMNet inference: {e}")
        return "Unknown", 0.0

# -------------------------------------------------
# HYBRID DECISION
# -------------------------------------------------
def hybrid_predict(file_path):
    cnn_label, cnn_conf = predict_cnn(file_path)
    yam_label, yam_conf = predict_yamnet(file_path)

    if cnn_conf >= yam_conf:
        final_label, final_conf = cnn_label, cnn_conf
    else:
        final_label, final_conf = yam_label, yam_conf

    if np.isnan(final_conf) or final_conf <= 0:
        final_label, final_conf = "Unknown", 0.0

    return final_label, final_conf, cnn_label, cnn_conf, yam_label, yam_conf

# -------------------------------------------------
# MAIN LOOP (AUTO CHECK EVERY 10 SEC)
# -------------------------------------------------
if __name__ == "__main__":
    log("🐾 Animal Sound Detection Started (auto-check every 10s)")

    while True:
        latest_file = download_latest_from_drive()
        if latest_file:
            log(f"🎧 Running prediction for: {os.path.basename(latest_file)}")
            hybrid_label, hybrid_conf, cnn_label, cnn_conf, yam_label, yam_conf = hybrid_predict(latest_file)
            log(f"✅ Hybrid: {hybrid_label} ({hybrid_conf:.2f}) | "
                f"CNN={cnn_label}({cnn_conf:.2f}) | YAMNet={yam_label}({yam_conf:.2f})")

            # -------------------------------
            # Telegram alert for dangerous animals
            # -------------------------------
            if hybrid_label in ["Elephant", "Tiger", "Lion"]:
                alert_msg = f"🚨 {hybrid_label} sound detected with confidence {hybrid_conf:.2f}!"
                send_telegram_alert(alert_msg)
                log(f"📩 Telegram alert sent: {alert_msg}")

            # Move processed file and record
            dest = os.path.join(AUDIO_PROCESSED, os.path.basename(latest_file))
            os.rename(latest_file, dest)
            with open(PROCESSED_HISTORY, "a") as f:
                f.write(os.path.basename(latest_file) + "\n")

            log(f"📦 Moved to {AUDIO_PROCESSED} and marked as processed.")
        else:
            log("⏳ No new file found, waiting...")

        time.sleep(10)

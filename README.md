---
title: Sign Language Translator
emoji: 🤟
colorFrom: blue
colorTo: green
sdk: gradio
app_file: app.py
pinned: false
---

# Sign Language Translator (ASL to English & Hindi)

A real-time web application that recognizes American Sign Language (ASL) hand gestures from a webcam feed, reconstructs English text, translates it into Hindi, and speaks the Hindi translation aloud.

## How It Works

1. **Hand Landmark Extraction (Browser):** `@mediapipe/hands` detects 21 3D hand landmarks from the live webcam stream (`static/js/app.js`).
2. **Normalization:** Coordinates are translated relative to the wrist (landmark `0`) and scaled by the hand's bounding-box span into a 63-feature vector (`21 × 3`).
3. **Gesture Classification (Backend):** The `/predict` endpoint (`app.py`) runs inference using the TensorFlow/Keras MLP model (`model.keras`) across 29 classes (`classes.json`).
4. **Sentence Construction:** Predictions are throttled (~10 FPS), filtered by the UI confidence slider, and smoothed with a 10-frame majority buffer before appending letters or handling `space` / `del`.
5. **Hindi Translation & Speech:** `/translate` converts the English text to Hindi using Argos Translate (`en` → `hi`), and **Play Audio** speaks it via the browser's Web Speech API (`speechSynthesis`) or falls back to `gTTS` (`/speak`).

## Features

- **Real-Time ASL Recognition:** Recognizes `A`–`Z`, `space`, `del`, and `nothing` (29 classes in `classes.json`), with an automatic dummy-mode fallback if `model.keras` is absent.
- **Adjustable Confidence & Smoothing:** Live confidence bar, threshold slider (`0.1`–`1.0`, default `0.8`), and stability buffer to prevent flickering.
- **English-to-Hindi Translation:** Local neural machine translation powered by Argos Translate (`en` → `hi`).
- **Hindi Audio Playback:** Browser-native Hindi speech synthesis with a backend `gTTS` MP3 fallback.
- **In-Browser Custom Sign Recording:** Record 30-frame landmark sequences for custom labels directly in the UI (`/save_training_data` → `training_data.json`) and retrain `model.keras` with `train.py`.

## Tech Stack

- **Backend:** Python 3.11, Flask 3.0, TensorFlow/Keras 2.15, NumPy, Argos Translate 1.9, gTTS
- **Frontend:** HTML5, CSS3, Vanilla JavaScript, MediaPipe Hands (`@mediapipe/hands`), Web Speech API
- **Data & Training:** MediaPipe (Python), OpenCV, scikit-learn, KaggleHub (`grassknoted/asl-alphabet`)

## Project Structure

```text
.
├── app.py                     # Flask server and /predict, /translate, /speak, /save_training_data routes
├── train.py                   # Keras MLP training script (63 -> 256 -> 128 -> 64 -> N classes)
├── extract_landmarks.py       # Downloads Kaggle ASL Alphabet dataset & extracts normalized landmarks
├── model.keras                # Pre-trained TensorFlow/Keras gesture classification model
├── classes.json               # Ordered class labels matching model output indices
├── dataset_landmarks.json     # Extracted normalized landmarks from Kaggle ASL Alphabet dataset
├── training_data.json         # Recorded custom sign landmark samples from the UI
├── A.png                      # Visual reference chart for ASL alphabet (A–Z) and SPACE
├── requirements.txt           # Python dependencies
├── templates/
│   └── index.html             # Frontend web UI
└── static/
    ├── css/style.css          # Application styles
    └── js/app.js              # Webcam capture, MediaPipe Hands, normalization, recording, and API calls
```

## Prerequisites

- **Python 3.11** (recommended for `tensorflow==2.15.0` and `mediapipe==0.10.9`)
- A browser with **webcam access**
- **Internet access** on first run (to download the Argos Translate `en` → `hi` model, MediaPipe CDN scripts, and `gTTS` audio if used)

## Quick Start

1. **Create and activate a virtual environment:**

   ```bash
   python3.11 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Flask server:**

   ```bash
   python app.py
   ```

   By default `app.py` listens on `0.0.0.0:5000`. On macOS, if port `5000` is occupied by Control Center (AirPlay Receiver), run on another port such as `5001`:

   ```bash
   flask --app app run --host 127.0.0.1 --port 5001
   ```

4. **Open in your browser:**

   Visit `http://127.0.0.1:5000` (or `http://127.0.0.1:5001`) and allow camera access when prompted.

   > **Note:** On the very first request, the server initializes Argos Translate and downloads/installs the English-to-Hindi package while loading `model.keras`, so the initial page load may take 30–60 seconds.

## Usage Tips

- **ASL Reference:** See [A.png](A.png) for hand shapes covering `A`–`Z` and `SPACE`.
- **Repeated Letters:** To sign consecutive identical letters (such as `L` twice in `HELLO`), briefly sign `nothing` (or relax/change hand pose) between them so the stability buffer registers the second letter.
- **Translation Note:** `app.py` normalizes casing (`capitalize()`) before calling Argos Translate because all-uppercase words (e.g., `APPLE`) can otherwise be mistranslated.

## Training Your Own Model

### 1. Extract landmarks from the Kaggle ASL Alphabet dataset (optional)

`dataset_landmarks.json` and `model.keras` are already included. To re-extract landmarks using `kagglehub` (`grassknoted/asl-alphabet`):

```bash
python extract_landmarks.py --limit 100
```

### 2. Train the classifier

Train on `dataset_landmarks.json` (default) or on custom samples recorded via the UI (`training_data.json`):

```bash
python train.py --data dataset_landmarks.json
# or
python train.py --data training_data.json
```

This trains the network for 60 epochs (80/20 train/validation split) and outputs an updated `model.keras` and `classes.json`. Restart the Flask server to load the new model.

## API Endpoints

| Endpoint | Method | Description |
| --- | --- | --- |
| `/` | `GET` | Serves the web interface (`templates/index.html`) |
| `/predict` | `POST` | Accepts `{"landmarks": [63 floats]}` and returns predicted sign & confidence |
| `/translate` | `POST` | Accepts `{"text": "..."}` and returns Hindi translation via Argos Translate |
| `/speak` | `POST` | Accepts `{"text": "..."}` and generates `/static/output.mp3` via `gTTS` |
| `/save_training_data` | `POST` | Appends recorded landmark frames to `training_data.json` and updates `classes.json` |

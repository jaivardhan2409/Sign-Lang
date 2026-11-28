import os
import time
from flask import Flask, render_template, request, jsonify, send_file
import numpy as np

# Try importing tensorflow, but fail gracefully if not installed yet during dev
try:
    import tensorflow as tf
except ImportError:
    tf = None

try:
    import spaces
    @spaces.GPU
    def gpu_predict(input_data):
        return gesture_model.predict(input_data)
except Exception:
    def gpu_predict(input_data):
        return gesture_model.predict(input_data)

import argostranslate.package
import argostranslate.translate

# Import gTTS for primary TTS fallback
try:
    from gtts import gTTS
except ImportError:
    gTTS = None

app = Flask(__name__)

# --- Configuration & State ---
MODEL_PATH = "model.keras" # or model.h5
translation_model_installed = False
gesture_model = None
dummy_mode = True
labels = ["Hello", "Thank you", "I love you", "Yes", "No", "Please", "Sorry", "A", "B", "C"] # Dummy labels for now

def initialize_translation():
    global translation_model_installed
    if translation_model_installed:
        return
    
    print("Initializing Argos Translate...")
    try:
        installed_languages = argostranslate.translate.get_installed_languages()
        en_lang = next(filter(lambda x: x.code == 'en', installed_languages), None)
        hi_lang = next(filter(lambda x: x.code == 'hi', installed_languages), None)
        if en_lang and hi_lang and en_lang.get_translation(hi_lang):
            print("Translation model (EN->HI) is already installed.")
            translation_model_installed = True
            return
    except Exception as e:
        print(f"Check for installed languages failed: {e}")

    try:
        argostranslate.package.update_package_index()
        available_packages = argostranslate.package.get_available_packages()
        # Find EN -> HI
        package_to_install = next(
            filter(
                lambda x: x.from_code == 'en' and x.to_code == 'hi', available_packages
            ), None
        )
        if package_to_install:
            print(f"Downloading and installing translation model: {package_to_install}...")
            argostranslate.package.install_from_path(package_to_install.download())
            translation_model_installed = True
            print("Translation model installed.")
        else:
            print("Could not find EN->HI translation package.")
    except Exception as e:
        print(f"Failed to install translation package: {e}")

def load_gesture_model():
    global gesture_model, dummy_mode, labels
    if tf and os.path.exists(MODEL_PATH):
        try:
            gesture_model = tf.keras.models.load_model(MODEL_PATH)
            dummy_mode = False
            print(f"Loaded ML model from {MODEL_PATH}")
            if os.path.exists('classes.json'):
                import json
                with open('classes.json', 'r') as f:
                    labels = json.load(f)
                print(f"Loaded labels from classes.json: {labels}")
        except Exception as e:
            print(f"Error loading model: {e}")
            dummy_mode = True
    else:
        print("No trained model found. Running in dummy mode.")
        dummy_mode = True

# Call initializations before first request
@app.before_request
def setup():
    if not hasattr(app, 'initialized'):
        initialize_translation()
        load_gesture_model()
        app.initialized = True

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    landmarks = data.get('landmarks', [])
    
    if not landmarks or len(landmarks) != 63:
        return jsonify({"error": "Invalid landmarks shape"}), 400

    if dummy_mode:
        # In dummy mode, we just return a random label or a stable one based on a simple heuristic
        # Let's just return a random sign for demonstration if no model is trained
        predicted_idx = int(time.time()) % len(labels)
        confidence = 0.8
        return jsonify({
            "prediction": labels[predicted_idx],
            "confidence": confidence,
            "dummy": True
        })
    else:
        # We have a trained model
        input_data = np.array(landmarks).reshape(1, -1)
        predictions = gpu_predict(input_data)
        predicted_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_idx])
        
        # NOTE: Ideally labels should be saved and loaded alongside the model
        if predicted_idx < len(labels):
            return jsonify({
                "prediction": labels[predicted_idx],
                "confidence": confidence,
                "dummy": False
            })
        else:
            return jsonify({"prediction": "Unknown", "confidence": confidence, "dummy": False})

@app.route('/translate', methods=['POST'])
def translate():
    data = request.json
    english_text = data.get('text', '')
    
    if not english_text:
        return jsonify({"hindi": ""})
        
    # Argos translate struggles with ALL CAPS (e.g. APPLE -> Aavedan). 
    # Capitalizing properly fixes this (e.g. APPLE -> Apple -> सेब).
    english_text = english_text.capitalize()
        
    try:
        hindi_translation = argostranslate.translate.translate(english_text, 'en', 'hi')
        return jsonify({"hindi": hindi_translation})
    except Exception as e:
        print(f"Translation error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/speak', methods=['POST'])
def speak():
    data = request.json
    hindi_text = data.get('text', '')
    
    if not hindi_text:
        return jsonify({"error": "No text provided"}), 400
        
    try:
        # Generate audio file using gTTS (Requires internet)
        # For a truly offline setup, pyttsx3 could be used but requires specific OS voice packs
        if gTTS:
            tts = gTTS(text=hindi_text, lang='hi', slow=False)
            output_file = os.path.join("static", "output.mp3")
            
            # Ensure static dir exists
            if not os.path.exists("static"):
                os.makedirs("static")
                
            tts.save(output_file)
            return jsonify({"audio_url": f"/static/output.mp3?t={time.time()}"})
        else:
            return jsonify({"error": "gTTS not installed"}), 500
    except Exception as e:
        print(f"TTS error: {e}")
        return jsonify({"error": str(e)}), 500

# API endpoint for saving recorded training data
@app.route('/save_training_data', methods=['POST'])
def save_training_data():
    data = request.json
    label = data.get('label')
    landmarks_sequence = data.get('data', [])
    
    if not label or not landmarks_sequence:
        return jsonify({"error": "Invalid data"}), 400
        
    import json
    data_file = 'training_data.json'
    
    existing_data = []
    if os.path.exists(data_file):
        with open(data_file, 'r') as f:
            try:
                existing_data = json.load(f)
            except:
                existing_data = []
                
    for frame in landmarks_sequence:
        existing_data.append({
            "label": label,
            "landmarks": frame
        })
        
    with open(data_file, 'w') as f:
        json.dump(existing_data, f)

    classes_file = 'classes.json'
    existing_labels = []
    if os.path.exists(classes_file):
        with open(classes_file, 'r') as f:
            try:
                existing_labels = json.load(f)
            except:
                existing_labels = []

    if label not in existing_labels:
        existing_labels.append(label)
        with open(classes_file, 'w') as f:
            json.dump(existing_labels, f)
        print(f"Added new label to classes.json: {label}")

    return jsonify({"success": True, "message": f"Saved {len(landmarks_sequence)} frames for '{label}'"})

# --- Hugging Face ZeroGPU / Gradio Integration ---
try:
    import gradio as gr
    from a2wsgi import WSGIMiddleware

    with gr.Blocks() as demo:
        gr.HTML('<iframe src="/app" style="width:100%; height:94vh; border:none; border-radius:12px;" allow="camera; microphone"></iframe>')

    # Mount Flask app and routes onto Gradio's internal FastAPI app
    demo.app.mount("/app", WSGIMiddleware(app))
    demo.app.mount("/static", WSGIMiddleware(app))
    demo.app.mount("/predict", WSGIMiddleware(app))
    demo.app.mount("/translate", WSGIMiddleware(app))
    demo.app.mount("/speak", WSGIMiddleware(app))
    demo.app.mount("/save_training_data", WSGIMiddleware(app))
except Exception as e:
    print(f"Gradio initialization note: {e}")
    demo = None

if __name__ == '__main__':
    if demo is not None and os.environ.get("USE_FLASK_DIRECT") != "1":
        demo.launch()
    else:
        port = int(os.environ.get("PORT", 5000))
        debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
        app.run(debug=debug, host='0.0.0.0', port=port)

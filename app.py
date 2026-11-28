import os
import time
import json
import numpy as np
import cv2
import mediapipe as mp
import tensorflow as tf
import argostranslate.package
import argostranslate.translate
from gtts import gTTS
import gradio as gr

# Try importing spaces for Hugging Face ZeroGPU
try:
    import spaces
    has_spaces = True
except ImportError:
    has_spaces = False

# --- Model & Labels Loading ---
MODEL_PATH = "model.keras"
gesture_model = None
labels = ["Hello", "Thank you", "I love you", "Yes", "No", "Please", "Sorry", "A", "B", "C"]

if os.path.exists('classes.json'):
    try:
        with open('classes.json', 'r') as f:
            labels = json.load(f)
        print(f"Loaded {len(labels)} classes from classes.json")
    except Exception as e:
        print(f"Error loading classes.json: {e}")

if os.path.exists(MODEL_PATH):
    try:
        gesture_model = tf.keras.models.load_model(MODEL_PATH)
        print(f"Loaded ML model from {MODEL_PATH}")
    except Exception as e:
        print(f"Error loading ML model: {e}")

# --- Translation Model Initialization ---
translation_installed = False

def initialize_translation():
    global translation_installed
    if translation_installed:
        return
    print("Checking Argos Translate packages...")
    try:
        installed_languages = argostranslate.translate.get_installed_languages()
        en_lang = next(filter(lambda x: x.code == 'en', installed_languages), None)
        hi_lang = next(filter(lambda x: x.code == 'hi', installed_languages), None)
        if en_lang and hi_lang and en_lang.get_translation(hi_lang):
            print("Translation model (EN->HI) is ready.")
            translation_installed = True
            return
    except Exception as e:
        print(f"Language check note: {e}")

    try:
        argostranslate.package.update_package_index()
        available_packages = argostranslate.package.get_available_packages()
        package_to_install = next(
            filter(lambda x: x.from_code == 'en' and x.to_code == 'hi', available_packages), None
        )
        if package_to_install:
            print(f"Installing {package_to_install}...")
            argostranslate.package.install_from_path(package_to_install.download())
            translation_installed = True
            print("Translation model installed successfully.")
    except Exception as e:
        print(f"Failed to install translation package: {e}")

initialize_translation()

# --- Prediction Function (Fast CPU Inference + ZeroGPU Registration) ---
if has_spaces:
    @spaces.GPU
    def zero_gpu_keepalive():
        return True

def run_inference(input_data):
    return gesture_model(input_data, training=False).numpy()

# --- MediaPipe Hands Setup ---
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=True,
    model_complexity=1,
    max_num_hands=1,
    min_detection_confidence=0.3
)
static_hands = hands

def normalize_landmarks(landmarks):
    if not landmarks:
        return None
    base_x = landmarks[0].x
    base_y = landmarks[0].y
    base_z = landmarks[0].z

    min_x = min(lm.x for lm in landmarks)
    max_x = max(lm.x for lm in landmarks)
    min_y = min(lm.y for lm in landmarks)
    max_y = max(lm.y for lm in landmarks)
    scale = max(max_x - min_x, max_y - min_y, 0.001)

    normalized = []
    for lm in landmarks:
        normalized.extend([
            (lm.x - base_x) / scale,
            (lm.y - base_y) / scale,
            (lm.z - base_z) / scale
        ])
    return normalized

# Global state for sentence buffer
current_sentence_str = ""
last_added_sign = None
stream_frame_count = 0

def _prepare_rgb_frame(frame, max_width=480):
    if frame.ndim == 3 and frame.shape[2] == 4:
        frame = frame[:, :, :3]
    h, w = frame.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        frame = cv2.resize(frame, (max_width, int(h * scale)), interpolation=cv2.INTER_AREA)
    return frame

def process_stream(frame, confidence_thresh=0.60):
    global current_sentence_str, last_added_sign, stream_frame_count
    if frame is None:
        return "--", 0.0, current_sentence_str, "Waiting for webcam stream..."

    stream_frame_count += 1
    small_rgb = _prepare_rgb_frame(frame, max_width=480)

    # Try un-mirrored first (Gradio webcam is mirrored by default), then original
    flipped_rgb = cv2.flip(small_rgb, 1)
    results = hands.process(flipped_rgb)
    if not results.multi_hand_landmarks:
        results = hands.process(small_rgb)

    detected_sign = "--"
    confidence = 0.0
    hand_found = False

    if results.multi_hand_landmarks:
        hand_found = True
        hand_landmarks = results.multi_hand_landmarks[0]
        norm = normalize_landmarks(hand_landmarks.landmark)
        if norm and len(norm) == 63 and gesture_model is not None:
            input_data = np.array(norm, dtype=np.float32).reshape(1, -1)
            preds = run_inference(input_data)
            idx = int(np.argmax(preds[0]))
            confidence = float(preds[0][idx])
            if idx < len(labels):
                detected_sign = labels[idx]

                if confidence >= confidence_thresh:
                    if detected_sign != last_added_sign and detected_sign not in ["nothing", "Unknown"]:
                        last_added_sign = detected_sign
                        if detected_sign == "space":
                            current_sentence_str += " "
                        elif detected_sign == "del":
                            current_sentence_str = current_sentence_str[:-1]
                        else:
                            current_sentence_str += detected_sign
                    elif detected_sign == "nothing":
                        last_added_sign = None

    status_msg = f"Live · Frame #{stream_frame_count} · {'Hand detected' if hand_found else 'No hand in frame'}"
    return detected_sign, round(confidence, 2), current_sentence_str, status_msg

def sync_sentence(text):
    global current_sentence_str
    current_sentence_str = text or ""

def process_single_image(frame):
    if frame is None:
        return None, "--", 0.0

    annotated = frame.copy()
    results = static_hands.process(frame)

    detected_sign = "--"
    confidence = 0.0

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                annotated,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(59, 130, 246), thickness=2, circle_radius=3),
                mp_drawing.DrawingSpec(color=(16, 185, 129), thickness=2)
            )
            norm = normalize_landmarks(hand_landmarks.landmark)
            if norm and len(norm) == 63 and gesture_model is not None:
                input_data = np.array(norm, dtype=np.float32).reshape(1, -1)
                preds = run_inference(input_data)
                idx = int(np.argmax(preds[0]))
                confidence = float(preds[0][idx])
                if idx < len(labels):
                    detected_sign = labels[idx]

    return annotated, detected_sign, round(confidence, 2)

def translate_to_hindi(text):
    if not text or not text.strip():
        return ""
    clean_text = text.strip().capitalize()
    try:
        return argostranslate.translate.translate(clean_text, 'en', 'hi')
    except Exception as e:
        return f"Translation error: {e}"

def generate_speech(hindi_text):
    if not hindi_text or not hindi_text.strip():
        return None
    try:
        os.makedirs("static", exist_ok=True)
        out_path = os.path.join("static", "output.mp3")
        tts = gTTS(text=hindi_text.strip(), lang='hi', slow=False)
        tts.save(out_path)
        return out_path
    except Exception as e:
        print(f"TTS error: {e}")
        return None

def clear_sentence():
    global current_sentence_str, last_added_sign
    current_sentence_str = ""
    last_added_sign = None
    return "", "--", 0.0, "", None, "Cleared"

# --- Custom Gradio UI ---
custom_css = """
.main-title { text-align: center; font-weight: 800; font-size: 2.2rem; background: linear-gradient(90deg, #3b82f6, #10b981); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin-bottom: 0.5rem; }
.sub-title { text-align: center; color: #94a3b8; font-size: 1rem; margin-bottom: 1.5rem; }
.sign-display { font-size: 2.8rem !important; font-weight: 900 !important; color: #3b82f6 !important; text-align: center; }
"""

with gr.Blocks(title="Sign Language Translator") as demo:
    gr.HTML("<h1 class='main-title'>🤟 Sign Language Translator</h1><p class='sub-title'>Real-time American Sign Language (ASL) recognition with English reconstruction, Hindi translation, and audio playback.</p>")

    with gr.Tabs():
        with gr.TabItem("📹 Live Camera Recognition"):
            with gr.Row():
                with gr.Column(scale=1):
                    cam_input = gr.Image(sources=["webcam"], streaming=True, label="Live Webcam Feed", type="numpy")
                    conf_slider = gr.Slider(minimum=0.3, maximum=1.0, value=0.60, step=0.05, label="Detection Confidence Threshold")

                with gr.Column(scale=1):
                    with gr.Group():
                        gr.Markdown("### 🔍 Live Detection")
                        stream_status = gr.Textbox(label="Stream Status", value="Click the camera icon, then press Record", interactive=False)
                        with gr.Row():
                            sign_output = gr.Textbox(label="Detected Sign", value="--", elem_classes=["sign-display"], interactive=False)
                            conf_output = gr.Number(label="Confidence", value=0.0, interactive=False)

                    with gr.Group():
                        gr.Markdown("### ✍️ Reconstructed English Sentence")
                        sentence_box = gr.Textbox(label="English Sentence", placeholder="Sign letters to form words...", lines=2)
                        with gr.Row():
                            btn_clear = gr.Button("🗑️ Clear", variant="secondary")
                            btn_translate = gr.Button("🌐 Translate to Hindi", variant="primary")

                    with gr.Group():
                        gr.Markdown("### 🇮🇳 Hindi Translation")
                        hindi_box = gr.Textbox(label="Hindi Translation (हिंदी अनुवाद)", placeholder="हिंदी अनुवाद यहाँ दिखेगा...", lines=2)
                        btn_speak = gr.Button("🔊 Play Hindi Speech", variant="secondary")
                        audio_player = gr.Audio(label="Audio Output", autoplay=True)

            # Event wiring
            cam_input.stream(
                process_stream,
                inputs=[cam_input, conf_slider],
                outputs=[sign_output, conf_output, sentence_box, stream_status],
                stream_every=0.25,
                show_progress="hidden"
            )
            sentence_box.change(sync_sentence, inputs=[sentence_box], outputs=[])
            btn_translate.click(translate_to_hindi, inputs=[sentence_box], outputs=[hindi_box])
            btn_speak.click(generate_speech, inputs=[hindi_box], outputs=[audio_player])
            btn_clear.click(clear_sentence, outputs=[sentence_box, sign_output, conf_output, hindi_box, audio_player, stream_status])

        with gr.TabItem("🖼️ Single Photo Recognition"):
            with gr.Row():
                with gr.Column():
                    img_input = gr.Image(sources=["upload", "webcam"], type="numpy", label="Upload or Snap Hand Image")
                    btn_predict_img = gr.Button("Detect Sign", variant="primary")
                with gr.Column():
                    img_output = gr.Image(label="Annotated Hand Landmarks")
                    img_sign = gr.Textbox(label="Detected Sign", elem_classes=["sign-display"])
                    img_conf = gr.Number(label="Confidence")

            btn_predict_img.click(
                process_single_image,
                inputs=[img_input],
                outputs=[img_output, img_sign, img_conf]
            )

        with gr.TabItem("📖 ASL Alphabet Reference (A–Z)"):
            gr.Markdown("Use this reference chart to learn the 29 ASL hand poses recognized by the model:")
            if os.path.exists("A.png"):
                gr.Image("A.png", label="ASL Hand Sign Guide (A–Z & SPACE)", interactive=False)

if __name__ == '__main__':
    demo.launch(theme=gr.themes.Soft(primary_hue="blue", neutral_hue="slate"), css=custom_css)

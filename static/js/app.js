const videoElement = document.getElementById('inputVideo');
const canvasElement = document.getElementById('outputCanvas');
const canvasCtx = canvasElement.getContext('2d');
const toggleCameraBtn = document.getElementById('toggleCameraBtn');
const statusText = document.getElementById('statusText');
const systemStatus = document.getElementById('systemStatus');
const confidenceThresholdInput = document.getElementById('confidenceThreshold');
const confValueText = document.getElementById('confValue');
const currentSignEl = document.getElementById('currentSign');
const confidenceFillEl = document.getElementById('confidenceFill');
const englishSentenceEl = document.getElementById('englishSentence');
const hindiTranslationEl = document.getElementById('hindiTranslation');
const clearBtn = document.getElementById('clearBtn');
const translateBtn = document.getElementById('translateBtn');
const speakBtn = document.getElementById('speakBtn');
const recordBtn = document.getElementById('recordBtn');
const signLabelInput = document.getElementById('signLabel');
const recordStatusEl = document.getElementById('recordStatus');
const audioPlayer = document.getElementById('audioPlayer');

const RECORD_BTN_DEFAULT_TEXT = recordBtn.textContent;

let cameraActive = false;
let camera = null;
let predictionBuffer = [];
const BUFFER_SIZE = 10;
let sentence = [];
let lastPredictionTime = 0;
let lastAddedSign = null;
let isRecording = false;
let recordingFrames = [];
let pendingRecordedFrames = null;
const RECORD_FRAMES_LIMIT = 30;

// Setup MediaPipe Hands
const hands = new Hands({
    locateFile: (file) => {
        return `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`;
    }
});

hands.setOptions({
    maxNumHands: 2,
    modelComplexity: 1,
    minDetectionConfidence: 0.5,
    minTrackingConfidence: 0.5
});

hands.onResults(onResults);

function normalizeLandmarks(landmarks) {
    if (!landmarks || landmarks.length === 0) return null;
    
    // Base is wrist (0)
    const baseX = landmarks[0].x;
    const baseY = landmarks[0].y;
    const baseZ = landmarks[0].z;

    // Calculate bounding box or hand span to normalize scale
    let minX = 1, maxX = 0, minY = 1, maxY = 0;
    for (let lm of landmarks) {
        if (lm.x < minX) minX = lm.x;
        if (lm.x > maxX) maxX = lm.x;
        if (lm.y < minY) minY = lm.y;
        if (lm.y > maxY) maxY = lm.y;
    }
    
    const scale = Math.max(maxX - minX, maxY - minY, 0.001);
    
    let normalized = [];
    for (let lm of landmarks) {
        normalized.push((lm.x - baseX) / scale);
        normalized.push((lm.y - baseY) / scale);
        normalized.push((lm.z - baseZ) / scale);
    }
    
    return normalized;
}

async function sendPrediction(normalizedLandmarks) {
    const now = Date.now();
    // Throttle prediction to ~10 fps
    if (now - lastPredictionTime < 100) return;
    lastPredictionTime = now;

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ landmarks: normalizedLandmarks })
        });
        
        if (response.ok) {
            const result = await response.json();
            handlePredictionResult(result);
        }
    } catch (e) {
        console.error("Prediction error:", e);
    }
}

function handlePredictionResult(result) {
    const threshold = parseFloat(confidenceThresholdInput.value);
    
    // Update confidence bar
    confidenceFillEl.style.width = `${result.confidence * 100}%`;
    
    if (result.confidence >= threshold) {
        currentSignEl.textContent = result.prediction;
        currentSignEl.style.color = 'var(--primary)';
        
        predictionBuffer.push(result.prediction);
        if (predictionBuffer.length > BUFFER_SIZE) {
            predictionBuffer.shift();
        }
        
        // If majority of buffer is same sign, add to sentence
        const counts = {};
        let maxCount = 0;
        let maxSign = null;
        for (let sign of predictionBuffer) {
            counts[sign] = (counts[sign] || 0) + 1;
            if (counts[sign] > maxCount) {
                maxCount = counts[sign];
                maxSign = sign;
            }
        }
        
        // If we have a stable prediction and it's not the same as the last stable prediction
        if (maxCount >= BUFFER_SIZE * 0.7 && lastAddedSign !== maxSign) {
            // Update lastAddedSign to allow repeating letters if user signs "nothing" in between
            lastAddedSign = maxSign;
            
            // Avoid adding "Unknown" and "nothing" to the visible text
            if (maxSign !== "Unknown" && maxSign !== "nothing") {
                if (maxSign === "space") {
                    sentence.push(" ");
                } else if (maxSign === "del") {
                    sentence.pop();
                } else {
                    sentence.push(maxSign);
                }
                updateSentenceDisplay();
            }
            // Clear buffer after a stable decision
            predictionBuffer = [];
        }
        
    } else {
        currentSignEl.textContent = '--';
        currentSignEl.style.color = 'var(--text-muted)';
    }
}

function updateSentenceDisplay() {
    englishSentenceEl.textContent = sentence.join('');
}

function onResults(results) {
    // Draw landmarks
    canvasCtx.save();
    canvasCtx.clearRect(0, 0, canvasElement.width, canvasElement.height);
    
    if (results.multiHandLandmarks && results.multiHandLandmarks.length > 0) {
        for (const landmarks of results.multiHandLandmarks) {
            drawConnectors(canvasCtx, landmarks, HAND_CONNECTIONS, {color: '#10b981', lineWidth: 3});
            drawLandmarks(canvasCtx, landmarks, {color: '#3b82f6', lineWidth: 2, radius: 4});
            
            const normalized = normalizeLandmarks(landmarks);
            
            if (isRecording) {
                recordingFrames.push(normalized);
                recordStatusEl.textContent = `Recording: ${recordingFrames.length}/${RECORD_FRAMES_LIMIT}`;
                if (recordingFrames.length >= RECORD_FRAMES_LIMIT) {
                    finishRecording();
                }
            } else {
                sendPrediction(normalized);
            }
        }
    } else {
        currentSignEl.textContent = '--';
        confidenceFillEl.style.width = '0%';
    }
    canvasCtx.restore();
}

async function startCamera() {
    if (!camera) {
        camera = new Camera(videoElement, {
            onFrame: async () => {
                await hands.send({image: videoElement});
            },
            width: 640,
            height: 480
        });
    }
    
    await camera.start();
    cameraActive = true;
    toggleCameraBtn.textContent = 'Stop Camera';
    toggleCameraBtn.classList.replace('primary', 'danger');
    toggleCameraBtn.style.background = 'var(--danger)';
    
    canvasElement.width = videoElement.videoWidth || 640;
    canvasElement.height = videoElement.videoHeight || 480;
}

function stopCamera() {
    if (camera) {
        camera.stop();
    }
    cameraActive = false;
    toggleCameraBtn.textContent = 'Start Camera';
    toggleCameraBtn.classList.replace('danger', 'primary');
    toggleCameraBtn.style.background = 'var(--primary)';
    
    canvasCtx.clearRect(0, 0, canvasElement.width, canvasElement.height);
}

// Event Listeners
toggleCameraBtn.addEventListener('click', () => {
    if (cameraActive) {
        stopCamera();
    } else {
        startCamera();
    }
});

confidenceThresholdInput.addEventListener('input', (e) => {
    confValueText.textContent = e.target.value;
});

clearBtn.addEventListener('click', () => {
    sentence = [];
    predictionBuffer = [];
    lastAddedSign = null;
    updateSentenceDisplay();
    hindiTranslationEl.textContent = '';
});

translateBtn.addEventListener('click', async () => {
    const text = sentence.join('');
    if (!text) return;
    
    hindiTranslationEl.textContent = 'Translating...';
    
    try {
        const response = await fetch('/translate', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text })
        });
        
        if (response.ok) {
            const result = await response.json();
            hindiTranslationEl.textContent = result.hindi;
        } else {
            hindiTranslationEl.textContent = 'Translation failed.';
        }
    } catch (e) {
        console.error("Translate error:", e);
        hindiTranslationEl.textContent = 'Error';
    }
});

speakBtn.addEventListener('click', async () => {
    const text = hindiTranslationEl.textContent;
    if (!text || text === 'Translating...' || text === 'Error') return;
    
    // Try Web Speech API first
    if ('speechSynthesis' in window) {
        // Try to find a Hindi voice
        const voices = window.speechSynthesis.getVoices();
        const hindiVoice = voices.find(v => v.lang.includes('hi') || v.lang.includes('HI'));
        
        if (hindiVoice) {
            const utterance = new SpeechSynthesisUtterance(text);
            utterance.voice = hindiVoice;
            utterance.lang = hindiVoice.lang;
            window.speechSynthesis.speak(utterance);
            return; // Success with native API
        }
    }
    
    // Fallback to backend TTS
    speakBtn.disabled = true;
    speakBtn.textContent = 'Loading Audio...';
    
    try {
        const response = await fetch('/speak', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text })
        });
        
        if (response.ok) {
            const result = await response.json();
            if (result.audio_url) {
                audioPlayer.src = result.audio_url;
                audioPlayer.play();
            }
        }
    } catch (e) {
        console.error("TTS error:", e);
    } finally {
        speakBtn.disabled = false;
        speakBtn.innerHTML = `<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"></polygon><path d="M19.07 4.93a10 10 0 0 1 0 14.14M15.54 8.46a5 5 0 0 1 0 7.07"></path></svg> Play Audio`;
    }
});

recordBtn.addEventListener('click', async () => {
    if (pendingRecordedFrames) {
        const label = signLabelInput.value.trim();
        if (!label) {
            alert("Please enter a sign label before saving the recorded sign!");
            return;
        }
        await saveRecordedData(label, pendingRecordedFrames);
        return;
    }

    if (!cameraActive) {
        alert("Please start the camera first!");
        return;
    }

    isRecording = true;
    recordingFrames = [];
    pendingRecordedFrames = null;
    recordStatusEl.textContent = 'Recording... Keep signing.';
    recordBtn.disabled = true;
    recordBtn.textContent = 'Recording...';
});

async function saveRecordedData(label, frames) {
    recordStatusEl.textContent = 'Saving...';
    try {
        const response = await fetch('/save_training_data', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                label: label,
                data: frames
            })
        });

        if (response.ok) {
            const result = await response.json();
            recordStatusEl.textContent = result.message;
            signLabelInput.value = '';
            pendingRecordedFrames = null;
        } else {
            const result = await response.json();
            recordStatusEl.textContent = result.error || 'Failed to save.';
        }
    } catch (e) {
        console.error("Save error:", e);
        recordStatusEl.textContent = 'Error saving data.';
    } finally {
        recordBtn.disabled = false;
        recordBtn.textContent = RECORD_BTN_DEFAULT_TEXT;
        setTimeout(() => {
            if (recordStatusEl.textContent.includes('Saved')) {
                recordStatusEl.textContent = '';
            }
        }, 3000);
    }
}

async function finishRecording() {
    isRecording = false;
    const label = signLabelInput.value.trim();

    if (!label) {
        pendingRecordedFrames = recordingFrames.slice();
        recordStatusEl.textContent = 'Recording complete. Enter a sign label and click Save.';
        recordBtn.disabled = false;
        recordBtn.textContent = 'Save Recorded Sign';
        return;
    }

    await saveRecordedData(label, recordingFrames);
}

// Ensure voices are loaded (sometimes takes a moment)
if ('speechSynthesis' in window) {
    window.speechSynthesis.onvoiceschanged = () => {
        console.log("Voices loaded");
    };
}

// Initial status
setTimeout(() => {
    systemStatus.classList.add('active');
    statusText.textContent = 'System Ready';
}, 1000);

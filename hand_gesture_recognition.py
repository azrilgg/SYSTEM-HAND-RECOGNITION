"""
=============================================================================
HAND GESTURE RECOGNITION SYSTEM WITH VOICE OUTPUT
=============================================================================
SUPER GOD VERSION - SUPER COMPLETE ALL FEATURES MASTERED

Supported Gestures:
- Open Palm     -> "Hello, NAMA SAYA AHMAD AZRIEL."
- Fist          -> "SAYA ADALAH MURID JURUSAN REKAYASA PERANGKAT LUNAK, SMK WIRA BUANA 2."
- One Finger    -> "Senang bertemu dengan anda."
- Two Fingers   -> "Terima kasih banyak."
- Three Fingers -> "Terima kasih Guru, engkau adalah inspirasi kami, pahlawan tanpa tanda jasa."
- Rock/ILY Sign -> "Untuk sahabatku tercinta, kalian adalah harta yang tak ternilai harganya."
- OK Sign       -> "Teman-teman semuanya luar biasa, semangat terus dalam menggapai impian!"

Face Features:
- Eye Detection   -> Alert when eyes are closed
- Age Detection   -> Shows estimated age range on screen

Controls:
- Press 'Q' or 'ESC' to quit
- Close window to quit
=============================================================================
"""

import cv2
import mediapipe as mp
import subprocess
import threading
import time
import sys
import numpy as np
import urllib.request
import os

# =============================================================================
# MODEL PATHS FOR AGE DETECTION
# =============================================================================

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
AGE_PROTO = os.path.join(MODEL_DIR, "age_deploy.prototxt")
AGE_MODEL = os.path.join(MODEL_DIR, "age_net.caffemodel")
FACE_PROTO = os.path.join(MODEL_DIR, "opencv_face_detector.pbtxt")
FACE_MODEL = os.path.join(MODEL_DIR, "opencv_face_detector_uint8.pb")

# Age groups
AGE_LIST = ['(0-2)', '(4-6)', '(8-12)', '(15-20)', '(25-32)', '(38-43)', '(48-53)', '(60-100)']

# Model URLs
MODEL_URLS = {
    "age_deploy.prototxt": "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt",
    "age_net.caffemodel": "https://github.com/GilLevi/AgeGenderDeepLearning/raw/master/models/age_net.caffemodel",
    "opencv_face_detector.pbtxt": "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/opencv_face_detector.pbtxt",
    "opencv_face_detector_uint8.pb": "https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/opencv_face_detector_uint8.pb"
}

def download_model(filename, url):
    """Download model file if not exists"""
    filepath = os.path.join(MODEL_DIR, filename)
    if not os.path.exists(filepath):
        print(f"[MODEL] Downloading {filename}...")
        try:
            urllib.request.urlretrieve(url, filepath)
            print(f"[MODEL] [OK] Downloaded {filename}")
            return True
        except Exception as e:
            print(f"[MODEL] [X] Failed to download {filename}: {e}")
            return False
    return True

def ensure_models():
    """Ensure all models are downloaded"""
    # Create age prototxt manually since the URL points to wrong file
    age_prototxt_content = """name: "AgeNet"
input: "data"
input_dim: 1
input_dim: 3
input_dim: 227
input_dim: 227

layer {
  name: "conv1"
  type: "Convolution"
  bottom: "data"
  top: "conv1"
  convolution_param {
    num_output: 96
    kernel_size: 7
    stride: 4
  }
}
layer {
  name: "relu1"
  type: "ReLU"
  bottom: "conv1"
  top: "conv1"
}
layer {
  name: "pool1"
  type: "Pooling"
  bottom: "conv1"
  top: "pool1"
  pooling_param {
    pool: MAX
    kernel_size: 3
    stride: 2
  }
}
layer {
  name: "norm1"
  type: "LRN"
  bottom: "pool1"
  top: "norm1"
  lrn_param {
    local_size: 5
    alpha: 0.0001
    beta: 0.75
  }
}
layer {
  name: "conv2"
  type: "Convolution"
  bottom: "norm1"
  top: "conv2"
  convolution_param {
    num_output: 256
    kernel_size: 5
    pad: 2
    group: 2
  }
}
layer {
  name: "relu2"
  type: "ReLU"
  bottom: "conv2"
  top: "conv2"
}
layer {
  name: "pool2"
  type: "Pooling"
  bottom: "conv2"
  top: "pool2"
  pooling_param {
    pool: MAX
    kernel_size: 3
    stride: 2
  }
}
layer {
  name: "norm2"
  type: "LRN"
  bottom: "pool2"
  top: "norm2"
  lrn_param {
    local_size: 5
    alpha: 0.0001
    beta: 0.75
  }
}
layer {
  name: "conv3"
  type: "Convolution"
  bottom: "norm2"
  top: "conv3"
  convolution_param {
    num_output: 384
    kernel_size: 3
    pad: 1
  }
}
layer {
  name: "relu3"
  type: "ReLU"
  bottom: "conv3"
  top: "conv3"
}
layer {
  name: "pool5"
  type: "Pooling"
  bottom: "conv3"
  top: "pool5"
  pooling_param {
    pool: MAX
    kernel_size: 3
    stride: 2
  }
}
layer {
  name: "fc6"
  type: "InnerProduct"
  bottom: "pool5"
  top: "fc6"
  inner_product_param {
    num_output: 512
  }
}
layer {
  name: "relu6"
  type: "ReLU"
  bottom: "fc6"
  top: "fc6"
}
layer {
  name: "drop6"
  type: "Dropout"
  bottom: "fc6"
  top: "fc6"
  dropout_param {
    dropout_ratio: 0.5
  }
}
layer {
  name: "fc7"
  type: "InnerProduct"
  bottom: "fc6"
  top: "fc7"
  inner_product_param {
    num_output: 512
  }
}
layer {
  name: "relu7"
  type: "ReLU"
  bottom: "fc7"
  top: "fc7"
}
layer {
  name: "drop7"
  type: "Dropout"
  bottom: "fc7"
  top: "fc7"
  dropout_param {
    dropout_ratio: 0.5
  }
}
layer {
  name: "fc8"
  type: "InnerProduct"
  bottom: "fc7"
  top: "fc8"
  inner_product_param {
    num_output: 8
  }
}
layer {
  name: "prob"
  type: "Softmax"
  bottom: "fc8"
  top: "prob"
}
"""
    
    # Write age prototxt
    if not os.path.exists(AGE_PROTO):
        with open(AGE_PROTO, 'w') as f:
            f.write(age_prototxt_content)
        print("[MODEL] [OK] Created age_deploy.prototxt")
    
    # Download age model
    if not os.path.exists(AGE_MODEL):
        print("[MODEL] Downloading age_net.caffemodel (this may take a moment)...")
        try:
            urllib.request.urlretrieve(
                "https://github.com/GilLevi/AgeGenderDeepLearning/raw/master/models/age_net.caffemodel",
                AGE_MODEL
            )
            print("[MODEL] [OK] Downloaded age_net.caffemodel")
        except Exception as e:
            print(f"[MODEL] [X] Failed to download age model: {e}")
            return False
    
    return True


# =============================================================================
# SUPER DEWA INDONESIAN AUDIO SYSTEM - USING EDGE TTS (AUTHENTIC INDONESIAN)
# =============================================================================

class SuperAudioEngine:
    """Super Dewa Audio Engine using Edge TTS - Authentic Indonesian Voice (Ardi)"""
    
    def __init__(self):
        self.is_speaking = False
        self.last_speak_time = 0
        self.cooldown = 3.0  # 3 seconds between speeches
        self.lock = threading.Lock()
        self.temp_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "temp_audio")
        
        # Create temp directory if not exists
        if not os.path.exists(self.temp_dir):
            os.makedirs(self.temp_dir)
        
        # Check if edge-tts is available
        self.edge_tts_available = self._check_edge_tts()
        
        if self.edge_tts_available:
            print("[AUDIO] SuperAudioEngine initialized - Using Edge TTS (Indonesian Ardi Voice)")
        else:
            print("[AUDIO] SuperAudioEngine initialized - Using PowerShell TTS (Fallback)")
    
    def _check_edge_tts(self):
        """Check if edge-tts is installed"""
        try:
            result = subprocess.run(
                ['edge-tts', '--version'],
                capture_output=True,
                timeout=5,
                creationflags=subprocess.CREATE_NO_WINDOW if hasattr(subprocess, 'CREATE_NO_WINDOW') else 0
            )
            return True
        except:
            # Try to install edge-tts
            try:
                print("[AUDIO] Installing edge-tts for authentic Indonesian voice...")
                subprocess.run(
                    [sys.executable, '-m', 'pip', 'install', 'edge-tts', '-q'],
                    capture_output=True,
                    timeout=60,
                    creationflags=subprocess.CREATE_NO_WINDOW if hasattr(subprocess, 'CREATE_NO_WINDOW') else 0
                )
                return True
            except:
                return False
    
    def speak_async(self, text, priority=False):
        """Speak text in background thread"""
        current_time = time.time()
        
        # Check cooldown (skip for priority messages like eye alert)
        if not priority and current_time - self.last_speak_time < self.cooldown:
            return
        
        # Check if already speaking (skip for priority)
        if not priority and self.is_speaking:
            return
        
        # Start speech in new thread
        thread = threading.Thread(target=self._do_speak, args=(text,), daemon=True)
        thread.start()
    
    def _do_speak(self, text):
        """Actually speak the text using Edge TTS with Indonesian voice"""
        with self.lock:
            if self.is_speaking:
                return
            self.is_speaking = True
            self.last_speak_time = time.time()
        
        try:
            if self.edge_tts_available:
                self._speak_edge_tts(text)
            else:
                self._speak_powershell(text)
        finally:
            with self.lock:
                self.is_speaking = False
    
    def _speak_edge_tts(self, text):
        """Speak using Edge TTS with authentic Indonesian voice"""
        try:
            # Generate unique temp filename
            temp_file = os.path.join(self.temp_dir, f"speech_{int(time.time() * 1000)}.mp3")
            
            # Use edge-tts with Indonesian voice (id-ID-ArdiNeural - Male, handsome voice)
            result = subprocess.run(
                [
                    'edge-tts',
                    '--voice', 'id-ID-ArdiNeural',  # Indonesian Male Voice (Ardi)
                    '--rate', '-5%',  # Slightly slower for clarity
                    '--pitch', '+0Hz',  # Natural pitch
                    '--text', text,
                    '--write-media', temp_file
                ],
                capture_output=True,
                timeout=30,
                creationflags=subprocess.CREATE_NO_WINDOW if hasattr(subprocess, 'CREATE_NO_WINDOW') else 0
            )
            
            if result.returncode == 0 and os.path.exists(temp_file):
                # Play the audio file using PowerShell
                play_script = f'''
                Add-Type -AssemblyName PresentationCore
                $player = New-Object System.Windows.Media.MediaPlayer
                $player.Open([Uri]"{temp_file}")
                $player.Volume = 1.0
                Start-Sleep -Milliseconds 500
                $player.Play()
                while ($player.Position -lt $player.NaturalDuration.TimeSpan) {{
                    Start-Sleep -Milliseconds 100
                }}
                $player.Close()
                '''
                
                subprocess.run(
                    ['powershell', '-ExecutionPolicy', 'Bypass', '-Command', play_script],
                    capture_output=True,
                    timeout=30,
                    creationflags=subprocess.CREATE_NO_WINDOW if hasattr(subprocess, 'CREATE_NO_WINDOW') else 0
                )
                
                print(f"[AUDIO] [OK] Spoke (Indonesian Ardi): {text[:40]}...")
                
                # Clean up temp file
                try:
                    os.remove(temp_file)
                except:
                    pass
            else:
                # Fallback to PowerShell
                self._speak_powershell(text)
                
        except Exception as e:
            print(f"[AUDIO] Edge TTS error: {e}, using fallback")
            self._speak_powershell(text)
    
    def _speak_powershell(self, text):
        """Fallback: Speak using PowerShell with System.Speech"""
        try:
            safe_text = text.replace("'", "''").replace('"', '`"')
            
            # PowerShell command with best available voice
            ps_script = f'''
            Add-Type -AssemblyName System.Speech
            $synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
            
            # Try Indonesian voice first
            $voices = $synth.GetInstalledVoices()
            $bestVoice = $null
            
            foreach ($voice in $voices) {{
                $name = $voice.VoiceInfo.Name
                if ($name -match "Indonesia" -or $name -match "Andika" -or $name -match "ID-ID") {{
                    $bestVoice = $name
                    break
                }}
            }}
            
            if ($bestVoice) {{
                $synth.SelectVoice($bestVoice)
            }}
            
            $synth.Rate = -2
            $synth.Volume = 100
            $synth.Speak('{safe_text}')
            '''
            
            result = subprocess.run(
                ['powershell', '-ExecutionPolicy', 'Bypass', '-Command', ps_script],
                capture_output=True,
                timeout=25,
                creationflags=subprocess.CREATE_NO_WINDOW if hasattr(subprocess, 'CREATE_NO_WINDOW') else 0
            )
            
            if result.returncode == 0:
                print(f"[AUDIO] [OK] Spoke (Fallback): {text[:40]}...")
                
        except Exception as e:
            print(f"[AUDIO] Error: {e}")


# Global audio engine
audio_engine = SuperAudioEngine()

def speak(text, priority=False):
    """Simple function to speak text"""
    audio_engine.speak_async(text, priority)


# =============================================================================
# MEDIAPIPE HAND AND FACE DETECTION
# =============================================================================

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)

mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles


# =============================================================================
# GESTURE MESSAGES - ALL IN INDONESIAN
# =============================================================================

GESTURES = {
    "open_palm": "Halo semuanya, perkenalkan nama saya Ahmad Azriel.",
    "fist": "Saya adalah murid jurusan Rekayasa Perangkat Lunak di SMK Wira Buana 2.",
    "one_finger": "Senang sekali bisa bertemu dengan kalian semua.",
    "two_fingers": "Terima kasih banyak atas perhatiannya.",
    "three_fingers": "Terima kasih banyak kepada Bapak dan Ibu Guru yang telah membimbing kami dengan penuh kesabaran dan kasih sayang.",
    "four_fingers": "Untuk teman teman tercinta, kalian adalah sahabat terbaik yang pernah aku miliki, terima kasih atas kebersamaannya.",
    "rock_sign": "Kepada seluruh sahabatku, kalian adalah harta yang paling berharga dalam hidupku.",
    "ok_sign": "Semangat terus teman teman, kita pasti bisa meraih kesuksesan bersama!"
}


# =============================================================================
# FINGER DETECTION
# =============================================================================

def count_fingers(hand_landmarks):
    """Count which fingers are up"""
    lm = hand_landmarks.landmark
    fingers = []
    
    # Thumb - check horizontal distance
    thumb_tip = lm[4]
    thumb_ip = lm[3]
    thumb_mcp = lm[2]
    
    # Check if thumb is extended (tip is far from palm)
    if abs(thumb_tip.x - thumb_mcp.x) > abs(thumb_ip.x - thumb_mcp.x):
        fingers.append(True)
    else:
        fingers.append(False)
    
    # Index, Middle, Ring, Pinky
    # Check if fingertip is above the PIP joint (lower y = higher on screen)
    tip_pip_pairs = [(8, 6), (12, 10), (16, 14), (20, 18)]
    for tip_id, pip_id in tip_pip_pairs:
        if lm[tip_id].y < lm[pip_id].y:
            fingers.append(True)
        else:
            fingers.append(False)
    
    return fingers


def detect_gesture(hand_landmarks):
    """Detect gesture from hand landmarks - SUPER DEWA VERSION"""
    fingers = count_fingers(hand_landmarks)
    thumb, index, middle, ring, pinky = fingers
    total = sum(fingers)
    lm = hand_landmarks.landmark
    
    # OK Sign - thumb and index tips touching, forming a circle
    thumb_tip = lm[4]
    index_tip = lm[8]
    distance = ((thumb_tip.x - index_tip.x)**2 + (thumb_tip.y - index_tip.y)**2)**0.5
    
    if distance < 0.05 and middle and ring:  # Thumb and index close, other fingers extended
        return "ok_sign"
    
    # Rock/ILY Sign - thumb, index, and pinky extended, middle and ring down
    if thumb and index and not middle and not ring and pinky:
        return "rock_sign"
    
    # Four fingers - index, middle, ring, pinky up, thumb down
    if not thumb and index and middle and ring and pinky:
        return "four_fingers"
    
    # Three fingers - index, middle, ring up, thumb and pinky down
    if not thumb and index and middle and ring and not pinky:
        return "three_fingers"
    
    # All fingers up = Open Palm
    if total >= 4 and index and middle and ring:
        return "open_palm"
    
    # All fingers down (or just thumb) = Fist
    if total == 0 or (total == 1 and thumb and not index):
        return "fist"
    
    # Only index up = One finger
    if index and not middle and not ring and not pinky:
        return "one_finger"
    
    # Index and middle up = Two fingers (peace sign)
    if index and middle and not ring and not pinky:
        return "two_fingers"
    
    return None


# =============================================================================
# EYE DETECTION - Eye Aspect Ratio
# =============================================================================

# Eye landmark indices for MediaPipe Face Mesh
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

def calculate_ear(eye_landmarks, face_landmarks):
    """Calculate Eye Aspect Ratio"""
    def get_landmark(idx):
        lm = face_landmarks.landmark[idx]
        return np.array([lm.x, lm.y])
    
    # Get eye points
    p1 = get_landmark(eye_landmarks[0])
    p2 = get_landmark(eye_landmarks[1])
    p3 = get_landmark(eye_landmarks[2])
    p4 = get_landmark(eye_landmarks[3])
    p5 = get_landmark(eye_landmarks[4])
    p6 = get_landmark(eye_landmarks[5])
    
    # Calculate EAR
    vertical_1 = np.linalg.norm(p2 - p6)
    vertical_2 = np.linalg.norm(p3 - p5)
    horizontal = np.linalg.norm(p1 - p4)
    
    if horizontal == 0:
        return 0.3
    
    ear = (vertical_1 + vertical_2) / (2.0 * horizontal)
    return ear


def detect_eyes_closed(face_landmarks, threshold=0.2):
    """Detect if eyes are closed based on EAR"""
    left_ear = calculate_ear(LEFT_EYE, face_landmarks)
    right_ear = calculate_ear(RIGHT_EYE, face_landmarks)
    
    avg_ear = (left_ear + right_ear) / 2.0
    
    return avg_ear < threshold, avg_ear


# =============================================================================
# AGE DETECTION
# =============================================================================

class AgeDetector:
    """Super accurate age detection using Deep Learning"""
    
    def __init__(self):
        self.age_net = None
        self.loaded = False
        self.MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)
        
    def load_models(self):
        """Load age detection models"""
        try:
            if os.path.exists(AGE_PROTO) and os.path.exists(AGE_MODEL):
                self.age_net = cv2.dnn.readNet(AGE_MODEL, AGE_PROTO)
                self.loaded = True
                print("[AGE] [OK] Age detection model loaded successfully!")
                return True
            else:
                print("[AGE] [X] Age model files not found")
                return False
        except Exception as e:
            print(f"[AGE] [X] Failed to load age model: {e}")
            return False
    
    def predict_age(self, face_img):
        """Predict age from face image"""
        if not self.loaded or self.age_net is None:
            return None
        
        try:
            # Prepare the face blob
            blob = cv2.dnn.blobFromImage(
                face_img, 1.0, (227, 227),
                self.MODEL_MEAN_VALUES, swapRB=False
            )
            
            # Predict age
            self.age_net.setInput(blob)
            age_preds = self.age_net.forward()
            age_idx = age_preds[0].argmax()
            
            return AGE_LIST[age_idx]
        except Exception as e:
            print(f"[AGE] Prediction error: {e}")
            return None


# Global age detector
age_detector = AgeDetector()


# =============================================================================
# MAIN PROGRAM
# =============================================================================

def main():
    print("=" * 70)
    print("    HAND GESTURE RECOGNITION - SUPER GOD VERSION")
    print("    Face Detection | Eye Alert | Age Detection | Indonesian TTS")
    print("=" * 70)
    print()
    print("Controls:")
    print("  - Press 'Q' or 'ESC' to quit")
    print("  - Close the window to quit")
    print()
    print("Gestures (All Indonesian):")
    print("  - Open Palm   -> Hello message")
    print("  - Fist        -> School message")
    print("  - One Finger  -> Nice to meet you")
    print("  - Two Fingers -> Thank you")
    print("  - Three Fingers -> Praise for teachers")
    print("  - Rock/ILY Sign -> Message for friends")
    print("  - OK Sign     -> Encouragement message")
    print()
    print("Face Features:")
    print("  - Eye Detection -> Alert when eyes closed")
    print("  - Age Detection -> Shows estimated age")
    print()
    
    # Download/create models
    print("[SYSTEM] Checking models...")
    ensure_models()
    
    # Load age detector
    age_detector.load_models()
    
    print()
    print("Starting camera...")
    print()
    
    # Open camera
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("ERROR: Cannot open camera!")
        print("Please check if another application is using the camera.")
        input("Press Enter to exit...")
        return
    
    # Set camera resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    print("[CAMERA] Camera opened successfully!")
    print("[SYSTEM] System is ready. Show your hand gestures!")
    print()
    
    # State variables
    display_text = "Show a gesture..."
    last_gesture = None
    last_gesture_time = 0
    gesture_hold_time = 0.5  # Need to hold gesture for 0.5 seconds
    gesture_confirmed = False
    
    # Eye detection state
    eyes_closed_time = 0
    eyes_alert_played = False
    EYE_CLOSE_THRESHOLD = 1.0  # 1 second before alert
    
    # Age detection
    detected_age = None
    last_age_check = 0
    AGE_CHECK_INTERVAL = 2.0  # Check age every 2 seconds
    
    # Window name
    window_name = "Hand Gesture Recognition - SUPER GOD VERSION"
    
    # Create window
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 900, 700)
    
    running = True
    
    while running:
        # Read frame
        ret, frame = cap.read()
        
        if not ret:
            print("[ERROR] Failed to read from camera")
            break
        
        # Flip horizontally (mirror effect)
        frame = cv2.flip(frame, 1)
        height, width = frame.shape[:2]
        
        # Convert to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process hand detection
        hand_results = hands.process(rgb_frame)
        
        # Process face detection
        face_results = face_mesh.process(rgb_frame)
        
        current_gesture = None
        current_time = time.time()
        eyes_status = "Open"
        ear_value = 0.3
        
        # =====================================================================
        # FACE DETECTION & EYE MONITORING
        # =====================================================================
        if face_results.multi_face_landmarks:
            for face_landmarks in face_results.multi_face_landmarks:
                # Draw face mesh (subtle)
                mp_drawing.draw_landmarks(
                    frame,
                    face_landmarks,
                    mp_face_mesh.FACEMESH_CONTOURS,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_drawing.DrawingSpec(
                        color=(0, 255, 200), thickness=1, circle_radius=0
                    )
                )
                
                # Check eyes
                eyes_closed, ear_value = detect_eyes_closed(face_landmarks)
                
                if eyes_closed:
                    eyes_status = "CLOSED!"
                    if eyes_closed_time == 0:
                        eyes_closed_time = current_time
                    elif current_time - eyes_closed_time >= EYE_CLOSE_THRESHOLD:
                        if not eyes_alert_played:
                            speak("Hei, matamu tertutup! Tetap fokus ya!", priority=True)
                            eyes_alert_played = True
                else:
                    eyes_status = "Open"
                    eyes_closed_time = 0
                    eyes_alert_played = False
                
                # Age detection (every few seconds)
                if current_time - last_age_check >= AGE_CHECK_INTERVAL:
                    last_age_check = current_time
                    
                    # Get face bounding box from landmarks
                    h, w = frame.shape[:2]
                    x_coords = [lm.x * w for lm in face_landmarks.landmark]
                    y_coords = [lm.y * h for lm in face_landmarks.landmark]
                    
                    x1 = max(0, int(min(x_coords)) - 20)
                    y1 = max(0, int(min(y_coords)) - 20)
                    x2 = min(w, int(max(x_coords)) + 20)
                    y2 = min(h, int(max(y_coords)) + 20)
                    
                    if x2 > x1 and y2 > y1:
                        face_roi = frame[y1:y2, x1:x2]
                        if face_roi.size > 0:
                            age = age_detector.predict_age(face_roi)
                            if age:
                                detected_age = age
        
        # =====================================================================
        # HAND DETECTION
        # =====================================================================
        if hand_results.multi_hand_landmarks:
            for hand_landmarks in hand_results.multi_hand_landmarks:
                # Draw hand landmarks with cool style
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(255, 0, 255), thickness=2, circle_radius=3),
                    mp_drawing.DrawingSpec(color=(0, 255, 255), thickness=2, circle_radius=2)
                )
                
                # Detect gesture
                current_gesture = detect_gesture(hand_landmarks)
        
        # Handle gesture detection with confirmation
        if current_gesture:
            if current_gesture == last_gesture:
                # Same gesture - check if held long enough
                if current_time - last_gesture_time >= gesture_hold_time:
                    if not gesture_confirmed:
                        # Gesture confirmed! Speak it!
                        message = GESTURES.get(current_gesture, "")
                        if message:
                            display_text = message
                            speak(message)
                            print(f"[GESTURE] {current_gesture.upper()} -> {message}")
                            gesture_confirmed = True
            else:
                # New gesture started
                last_gesture = current_gesture
                last_gesture_time = current_time
                gesture_confirmed = False
        else:
            # No gesture detected
            last_gesture = None
            gesture_confirmed = False
        
        # =====================================================================
        # SUPER COOL UI
        # =====================================================================
        
        # Top bar background with gradient effect
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (width, 100), (20, 20, 40), -1)
        cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)
        
        # Title with glow effect
        cv2.putText(
            frame, "SUPER GOD VISION SYSTEM",
            (17, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4
        )
        cv2.putText(
            frame, "SUPER GOD VISION SYSTEM",
            (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2
        )
        
        # Detected text
        text_color = (0, 255, 100) if current_gesture else (180, 180, 180)
        # Truncate long text for display
        display_text_short = display_text[:60] + "..." if len(display_text) > 60 else display_text
        cv2.putText(
            frame, display_text_short,
            (15, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.55, text_color, 2
        )
        
        # Status indicator
        if current_gesture:
            status = f"Gesture: {current_gesture.replace('_', ' ').title()}"
            cv2.putText(
                frame, status,
                (15, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1
            )
        
        # =====================================================================
        # FACE INFO PANEL (Right side)
        # =====================================================================
        panel_x = width - 220
        panel_y = 10
        
        # Panel background
        overlay2 = frame.copy()
        cv2.rectangle(overlay2, (panel_x - 10, panel_y), (width - 10, panel_y + 120), (40, 20, 60), -1)
        cv2.addWeighted(overlay2, 0.7, frame, 0.3, 0, frame)
        
        # Panel title
        cv2.putText(
            frame, "FACE ANALYSIS",
            (panel_x, panel_y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 100), 2
        )
        
        # Eye status
        eye_color = (0, 0, 255) if eyes_status == "CLOSED!" else (0, 255, 0)
        cv2.putText(
            frame, f"Eyes: {eyes_status}",
            (panel_x, panel_y + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, eye_color, 2
        )
        
        # EAR value
        cv2.putText(
            frame, f"EAR: {ear_value:.2f}",
            (panel_x, panel_y + 75), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1
        )
        
        # Age
        age_text = f"Age: {detected_age}" if detected_age else "Age: Detecting..."
        cv2.putText(
            frame, age_text,
            (panel_x, panel_y + 100), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 255, 255), 2
        )
        
        # =====================================================================
        # BOTTOM STATUS BAR
        # =====================================================================
        overlay3 = frame.copy()
        cv2.rectangle(overlay3, (0, height - 50), (width, height), (20, 20, 40), -1)
        cv2.addWeighted(overlay3, 0.8, frame, 0.2, 0, frame)
        
        cv2.putText(
            frame, "Press 'Q' or 'ESC' to quit | Hand Gestures + Face Detection + Age Estimation",
            (15, height - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 180), 1
        )
        
        # Show frame
        cv2.imshow(window_name, frame)
        
        # Handle key press
        key = cv2.waitKey(1) & 0xFF
        
        # Quit on Q, q, or ESC
        if key == ord('q') or key == ord('Q') or key == 27:
            print()
            print("[SYSTEM] Quit key pressed. Shutting down...")
            running = False
            break
        
        # Also check if window was closed
        try:
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                print()
                print("[SYSTEM] Window closed. Shutting down...")
                running = False
                break
        except:
            pass
    
    # Cleanup
    print("[SYSTEM] Releasing camera...")
    cap.release()
    print("[SYSTEM] Closing windows...")
    cv2.destroyAllWindows()
    cv2.waitKey(1)  # Extra waitKey to ensure windows close
    print("[SYSTEM] Cleanup complete!")
    print()
    print("=" * 70)
    print("    Terima kasih telah menggunakan Super God Vision System!")
    print("    Thank you for using Super God Vision System!")
    print("=" * 70)


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[SYSTEM] Interrupted by user. Goodbye!")
    except Exception as e:
        print(f"\n[ERROR] {e}")
        import traceback
        traceback.print_exc()
    finally:
        cv2.destroyAllWindows()

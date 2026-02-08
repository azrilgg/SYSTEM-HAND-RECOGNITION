# 🤚 Super Dewa Hand Gesture Recognition System

A state-of-the-art Hand Gesture Recognition System powered by **OpenCV**, **MediaPipe**, and **Edge TTS**. This "Super Dewa" version features authentic Indonesian voice output, advanced face analytics, and a comprehensive set of gestures for education and social interaction.

## 🌟 Key Features

### 1. Advanced Hand Gesture Recognition
Recognizes **7 distinct gestures** with real-time accuracy and improved detection logic.

| Gesture | Meaning | Indonesia Voice Message (Authentic Ardi) |
|---------|---------|------------------------------------------|
| **Open Palm** ✋ | Introduction | "Halo semuanya, perkenalkan nama saya Ahmad Azriel." |
| **Fist** ✊ | Identity | "Saya adalah murid jurusan Rekayasa Perangkat Lunak di SMK Wira Buana 2." |
| **One Finger** ☝️ | Greeting | "Senang sekali bisa bertemu dengan kalian semua." |
| **Two Fingers** ✌️ | Gratitude | "Terima kasih banyak atas perhatiannya." |
| **Three Fingers** 🤟 | Teacher Praise | "Terima kasih banyak kepada Bapak dan Ibu Guru yang telah membimbing kami dengan penuh kesabaran dan kasih sayang." |
| **Four Fingers** 🖖 | Friendship | "Untuk teman teman tercinta, kalian adalah sahabat terbaik yang pernah aku miliki, terima kasih atas kebersamaannya." |
| **Rock/ILY Sign** 🤘 | Best Friends | "Kepada seluruh sahabatku, kalian adalah harta yang paling berharga dalam hidupku." |
| **OK Sign** 👌 | Encouragement | "Semangat terus teman teman, kita pasti bisa meraih kesuksesan bersama!" |

### 2. Smart Face Analytics
- **Face Detection**: Tracks face landmarks in real-time using MediaPipe Face Mesh.
- **Eye-Closed Alert**: Detects if your eyes are closed for more than 1 second and plays an alert to keep you focused ("Hei, matamu tertutup! Tetap fokus ya!").
- **Age Estimation**: Uses a Deep Learning (Caffe) model to estimate your age group and displays it on screen.

### 3. Authentic Indonesian Voice (Super Dewa Audio)
- Powered by **Edge TTS** for a high-quality, natural-sounding Indonesian male voice (**Ardi**).
- **Non-blocking logic**: Audio plays in a separate thread, ensuring the video feed never freezes.
- **Smart Caching**: Uses temporary files for smooth playback and responsiveness.
- **Fallback Support**: Automatically switches to Windows PowerShell TTS if Edge TTS is unavailable.

## 📦 Installation

### Prerequisites
- Python 3.7+
- Webcam

### Setup
1. Clone the repository:
   ```bash
   git clone https://github.com/azrilgg/SYSTEM-HAND-RECOGNITION.git
   cd SYSTEM-HAND-RECOGNITION
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   *Dependencies include: `opencv-python`, `mediapipe`, `pyttsx3`, `numpy`, `edge-tts`*

3. Run the application:
   ```bash
   python hand_gesture_recognition.py
   ```
   *Note: On first run, the system will automatically download the required age detection model files (~45MB).*

## 🎮 How to Use
1. **Launch the app** and grant camera permissions.
2. **Show your hand** clearly to the camera.
3. **Perform gestures** listed in the table above.
4. **Listen** to the authentic Indonesian voice responses.
5. **View the panel** on the right for Age and Eye status.
6. Press **Q** or **ESC** to quit.

## 🛠️ Technical Stack
- **OpenCV**: Computer vision and image processing.
- **MediaPipe**: Robust hand and face landmark detection.
- **Edge TTS**: Azure-based text-to-speech for realistic voice synthesis.
- **OpenCV DNN**: Deep neural network module for age estimation.
- **Threading**: Asynchronous processing for smooth UI performance.

## 👨‍💻 Author
**Ahmad Azriel**
*SMK Wira Buana 2 - Rekayasa Perangkat Lunak*

---
**Created with ❤️ and AI for Education**

# real-time-drowsiness-detection
eal-time Driver Monitoring System using OpenCV + Dlib + PyTorch/Caffe DNN for Drowsiness Detection with Age &amp; Gender prediction, alarm alerts, and Raspberry Pi automation.
# 🚗 Smart Driver Monitoring System  
### (Drowsiness Detection + Age & Gender Prediction + Alarm + Raspberry Pi Integration)

A real-time **Driver Monitoring System** that detects **drowsiness** using **Eye Aspect Ratio (EAR)** and also predicts **Age & Gender** using **OpenCV DNN models**.

When the driver is detected as drowsy for continuous frames, the system triggers:  
✅ On-screen alert  
✅ Alarm sound (MP3)  
✅ Optional Raspberry Pi automation via SSH (example: LED alert)

---

## ✨ Key Highlights
- Real-time webcam-based detection  
- EAR-based drowsiness classification using facial landmarks  
- Age & Gender detection using deep learning models  
- Audio alert using `pygame`  
- Optional Raspberry Pi integration for hardware alert system  

---

## 📌 Features

### ✅ 1. Drowsiness Detection (EAR Method)
- Uses **Dlib facial landmarks (68 points)**
- Extracts eye region landmarks
- Calculates **Eye Aspect Ratio (EAR)**
- Detects continuous eye-closure across frames
- Triggers alert when the driver is drowsy

### ✅ 2. Age & Gender Detection
- Uses OpenCV DNN based **face detection + classification**
- Predicts:
  - Gender: `Male / Female`
  - Age groups: `(18-35)`, `(36-50)`, `(50+)`
- Displays age & gender label on detected face in real-time

### ✅ 3. Alarm Trigger (Audio Alert)
- Plays an alarm sound (`alarm.mp3`) when drowsiness is detected
- Uses multi-threading to avoid freezing the camera feed

### ✅ 4. Raspberry Pi Integration (Optional)
- Runs an SSH command when drowsiness is detected
- Example use-case:
  - Turn ON LED / buzzer on Raspberry Pi
  - Hardware-based safety alert system

---

## 🖼️ Demo / Output Screenshots

📌 **Working Output Screenshots:**

### ✅ Output 1
![Output 1](assets/1.png)

### ✅ Output 2
![Output 2](assets/2.png)


🛠️ Tech Stack

Python

OpenCV

Dlib

Imutils

SciPy

Pygame

Threading

OpenCV DNN (Caffe + TensorFlow face models)

📂 Project Structure
.
├── assets/                      # Images / demo screenshots
├── models/
│   └── shape_predictor_68_face_landmarks.dat
├── detect.py                    # Main script
├── alarm.mp3                    # Alarm sound file
├── requirements.txt             # Dependencies
├── age_deploy.prototxt
├── age_net.caffemodel
├── gender_deploy.prototxt
├── gender_net.caffemodel
├── opencv_face_detector.pbtxt
├── opencv_face_detector_uint8.pb
├── MobileNetSSD_deploy.prototxt
├── MobileNetSSD_deploy.caffemodel
└── README.md

⚙️ Installation & Setup
1️⃣ Clone the repository
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>

2️⃣ Create a virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate     # macOS/Linux
# venv\Scripts\activate      # Windows

3️⃣ Install dependencies
pip install -r requirements.txt

▶️ Run the Project

Run the main script:

python detect.py


Press Q to quit the program.

⚠️ Important Notes
✅ Alarm Sound

Make sure alarm.mp3 exists in the same directory as detect.py.

✅ Dlib Landmark Model

Download & place this file inside models/:

shape_predictor_68_face_landmarks.dat

Example path used in code:

predict = dlib.shape_predictor("models/shape_predictor_68_face_landmarks.dat")

🎯 How Drowsiness Detection Works (EAR Method)

The project uses Eye Aspect Ratio (EAR):

If eyes remain closed for many consecutive frames → triggers ALERT

Main parameters:

thresh = 0.25       # EAR threshold
frame_check = 20    # consecutive frames to trigger alert


You can tune these based on your camera and environment.

🍓 Raspberry Pi Automation (Optional)

In the code, this section triggers a script on Raspberry Pi via SSH:

raspberry_pi_user = "soham"
raspberry_pi_ip = "172.20.10.2"
script_path = "/home/soham/Desktop/test_led.py"

os.system(f"ssh {raspberry_pi_user}@{raspberry_pi_ip} 'python3 {script_path}'")


✅ To use this feature:

Ensure Raspberry Pi is connected on the same network

Enable SSH on Raspberry Pi

Ensure you can SSH without password (recommended using SSH keys)

Update Pi username, IP, and script path

✅ Future Improvements (Ideas)

Add head pose + yawning detection

Improve accuracy using CNN-based eye-state classification

Add confidence score for alerts

Export logs/report for driver monitoring

Convert into a GUI application (Tkinter/Streamlit)

👨‍💻 Author

Soham Supekar
📧 sohamsupekar24@gmail.com

🔗 LinkedIn: (add your link here)
🔗 GitHub: (add your link here)

⭐ If you liked this project, consider giving it a star!


---

# ✅ 4) requirements.txt (based on your code)

Create / replace your `requirements.txt` with this:

```txt
opencv-python
dlib
imutils
scipy
pygame
playsound


✅ Optional (if needed):

numpy

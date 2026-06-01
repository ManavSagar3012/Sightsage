import cv2
import torch
import numpy as np
import pyttsx3
from ultralytics import YOLO

# ----------------- CONFIGURATION -----------------
device = "cuda" if torch.cuda.is_available() else "cpu"

# YOLO model
YOLO_MODEL = YOLO("yolov10n.pt")

# pyttsx3 engine for real-time speech
engine = pyttsx3.init()
engine.setProperty('rate', 150)  # Speed of speech
engine.setProperty('volume', 1.0)  # Volume 0.0 to 1.0

# ----------------- FUNCTIONS -----------------
def detect_objects(frame):
    results = YOLO_MODEL(frame)
    objs = [results[0].names[int(cls)] for cls in results[0].boxes.cls]
    return objs

def generate_guidance(objects):
    """
    Generate real-time spoken guidance based on detected objects.
    - objects: list of object names detected in the current frame.
    """
    if not objects:
        return "No obstacles detected. You can move forward."

    # If there are objects, list them dynamically
    unique_objects = list(set(objects))  # Remove duplicates
    obj_list = ", ".join(unique_objects)
    return f"Obstacles detected: {obj_list}. Please move carefully and avoid them."

def speak_guidance(text):
    engine.say(text)
    engine.runAndWait()

# ----------------- REAL-TIME VIDEO LOOP -----------------
cap = cv2.VideoCapture(0)  # Change to video path if needed
if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

guidance_interval = 2  # seconds between audio instructions
import time
last_spoken_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Object detection
    objects = detect_objects(frame_rgb)

    # Generate guidance
    guidance = generate_guidance(objects)

    # Display guidance on video
    cv2.putText(frame, guidance, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    # Speak guidance every few seconds
    current_time = time.time()
    if current_time - last_spoken_time >= guidance_interval:
        speak_guidance(guidance)
        last_spoken_time = current_time

    cv2.imshow("Navigation Assistant", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
engine.stop()

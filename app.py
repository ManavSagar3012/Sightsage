# app.py
import os
import time
import cv2
import torch
import numpy as np
from PIL import Image
import streamlit as st
from gtts import gTTS
import io
import base64
from ultralytics import YOLO

# ------------------ CONFIGURATION ------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

# ------------------ YOLO MODEL ------------------
YOLO_MODEL = YOLO("yolov10n.pt")  # Replace with your YOLO model path if different

# ------------------ STREAMLIT APP ------------------
st.title("🧭 Real-Time Navigation Assistant for Visually Impaired")

st.write(
    "Upload a video or use your webcam to get real-time audio guidance for navigation."
)

video_file = st.file_uploader("Upload a video (mp4, avi) or leave empty to use webcam:", type=["mp4", "avi"])

# ------------------ FUNCTIONS ------------------
def detect_objects(frame):
    results = YOLO_MODEL(frame)
    objects = []
    boxes = []
    for det in results[0].boxes:
        cls = int(det.cls)
        name = results[0].names[cls]
        objects.append(name)
        boxes.append(det.xyxy[0].cpu().numpy())
    return objects, boxes

def navigation_guidance(frame, objects, boxes):
    """
    Simple guidance logic based on object positions:
    - If an object is in the center -> "Obstacle ahead, move left/right"
    - If no objects in path -> "You are clear"
    """
    guidance = "You are clear."
    h, w, _ = frame.shape
    for obj, box in zip(objects, boxes):
        x1, y1, x2, y2 = box
        obj_center_x = (x1 + x2) / 2
        # Check if object is roughly in center of view
        if obj_center_x > w * 0.4 and obj_center_x < w * 0.6:
            guidance = f"Obstacle ({obj}) ahead! Please move left or right."
            break
        elif obj_center_x <= w * 0.4:
            guidance = f"Obstacle ({obj}) on your left, move right."
        elif obj_center_x >= w * 0.6:
            guidance = f"Obstacle ({obj}) on your right, move left."
    return guidance

def speak_guidance(text):
    tts = gTTS(text)
    buf = io.BytesIO()
    tts.write_to_fp(buf)
    buf.seek(0)
    audio_b64 = base64.b64encode(buf.read()).decode()
    st.audio(f"data:audio/mp3;base64,{audio_b64}", format="audio/mp3")

# ------------------ VIDEO SOURCE ------------------
if video_file:
    cap = cv2.VideoCapture(video_file.name)
else:
    cap = cv2.VideoCapture(0)  # Webcam

stframe = st.image([])  # Streamlit placeholder for video frames

# ------------------ REAL-TIME PROCESSING ------------------
guidance_interval = 2  # seconds
last_spoken_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Object detection
    objects, boxes = detect_objects(rgb_frame)

    # Navigation guidance
    guidance = navigation_guidance(frame, objects, boxes)

    # Speak guidance every guidance_interval seconds
    current_time = time.time()
    if current_time - last_spoken_time >= guidance_interval:
        speak_guidance(guidance)
        last_spoken_time = current_time

    # Draw bounding boxes
    for obj, box in zip(objects, boxes):
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, obj, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Update Streamlit frame
    stframe.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB")

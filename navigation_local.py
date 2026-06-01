import cv2
import pyttsx3
import numpy as np
from ultralytics import YOLO
import threading
import time

# Load YOLO pretrained model
YOLO_MODEL = YOLO("yolov8n.pt")

# Setup offline text-to-speech
engine = pyttsx3.init()
engine.setProperty("rate", 170)  # slightly faster speech

# ---------------- ASYNC SPEECH ----------------
def speak_async(text):
    def _speak():
        engine.say(text)
        engine.runAndWait()
    threading.Thread(target=_speak, daemon=True).start()

# ---------------- DETECTION ----------------
def detect_objects(frame):
    results = YOLO_MODEL(frame, verbose=False)
    detections = []
    h, w = frame.shape[:2]

    for r in results:
        for box in r.boxes:
            clsid = int(box.cls[0])
            label = YOLO_MODEL.names[clsid]
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            bbox_h = max(1.0, (y2 - y1))
            rel = bbox_h / h
            dist = round(max(0.3, (1.0 - rel) * 5.0), 2)  # crude distance in meters
            detections.append((label, dist))
    return detections

# ---------------- GUIDANCE ----------------
def generate_guidance(detections):
    if not detections:
        return "Clear. Move forward."

    messages = []
    for label, dist in detections:
        dist = round(dist, 2)  # round distance to 2 decimal places
        if dist < 0.8:
            messages.append(f"{label} {dist} meters. Stop!")
        elif dist < 3.0:
            messages.append(f"{label} {dist} meters. Slow down.")
        else:
            messages.append(f"{label} {dist} meters ahead.")

    return " ".join(messages)

# ---------------- MAIN ----------------
def main():
    cap = cv2.VideoCapture(0)  # webcam
    if not cap.isOpened():
        print("Error: Camera not detected.")
        return

    last_message = ""
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        if frame_count % 10 != 0:  # process every 10th frame
            continue

        detections = detect_objects(frame)
        message = generate_guidance(detections)

        if message != last_message:  # only speak if guidance changes
            print("Guidance:", message)
            speak_async(message)
            last_message = message

        cv2.imshow("Navigation Assistant (Press Q to Quit)", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

import cv2
import numpy as np
from ultralytics import YOLO
import threading
import time
import csv
import pyttsx3
import queue

# ---------------- CONFIGURATION ----------------
CAMERA_FOCAL_LENGTH = 800
HUMAN_HEIGHT = 1.7
FRAME_SKIP = 5  # process every N-th frame
VERBOSITY = "standard"  # options: minimal, standard, detailed
ENABLE_HAPTIC = False  # simulate haptic feedback

# ---------------- LOAD YOLOv8 MODEL ----------------
YOLO_MODEL = YOLO("yolov8n.pt")

# ---------------- OFFLINE TEXT-TO-SPEECH ----------------
engine = pyttsx3.init()
engine.setProperty("rate", 170)

speech_queue = queue.Queue()

def speech_worker():
    while True:
        text = speech_queue.get()
        if text is None:  # shutdown signal
            break
        engine.say(text)
        engine.runAndWait()
        speech_queue.task_done()

threading.Thread(target=speech_worker, daemon=True).start()

def speak_async(text):
    """Queue text for speaking asynchronously."""
    speech_queue.put(text)

# ---------------- OBJECT DETECTION ----------------
def detect_objects(frame):
    results = YOLO_MODEL(frame, verbose=False)
    detections = []
    h, w = frame.shape[:2]

    for r in results:
        for box in r.boxes:
            clsid = int(box.cls[0])
            label = YOLO_MODEL.names[clsid]
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()

            bbox_h = max(1.0, y2 - y1)
            dist = int(max(0.3, (CAMERA_FOCAL_LENGTH * HUMAN_HEIGHT) / bbox_h))  # integer distance

            cx = (x1 + x2) / 2
            if cx < w / 3:
                direction = "left"
            elif cx > 2 * w / 3:
                direction = "right"
            else:
                direction = "center"

            detections.append((label, dist, direction))
    return detections

# ---------------- GUIDANCE GENERATION ----------------
def generate_guidance(detections, verbosity="standard"):
    if not detections:
        return "Clear."

    messages = []
    detections.sort(key=lambda x: x[1])  # closest first

    for label, dist, direction in detections[:2]:  # only 2 closest objects
        if verbosity == "minimal":
            msg = f"{label} {direction}"
        elif verbosity == "detailed":
            msg = f"{label} {dist} meters to your {direction}. Please proceed carefully."
        else:  # standard
            if dist < 1:
                msg = f"{label} {direction}. Stop"
            elif dist < 3:
                msg = f"{label} {direction}. Slow"
            else:
                msg = f"{label} {direction}."
        messages.append(msg)

    return " ".join(messages)

# ---------------- HAPTIC SIMULATION ----------------
def haptic_feedback(detections):
    for label, dist, direction in detections:
        if dist < 1.0:
            print(f"Haptic Alert: {label} {direction}!")  # replace with motor control

# ---------------- MAIN LOOP ----------------
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Camera not detected.")
        return

    last_message = ""
    frame_count = 0

    with open("navigation_log.csv", "w", newline="") as logfile:
        csv_writer = csv.writer(logfile)
        csv_writer.writerow(["Timestamp", "Frame", "Detections", "Message", "Latency_ms"])

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            if frame_count % FRAME_SKIP != 0:
                continue

            start_time = time.time()
            detections = detect_objects(frame)
            message = generate_guidance(detections, verbosity=VERBOSITY)

            if ENABLE_HAPTIC:
                haptic_feedback(detections)

            if message != last_message:
                print("Guidance:", message)
                speak_async(message)
                last_message = message

            latency = round((time.time() - start_time) * 1000, 2)
            csv_writer.writerow([time.time(), frame_count, detections, message, latency])

            # Display frame (optional, may skip if OpenCV GUI not supported)
            try:
                cv2.imshow("Navigation Assistant (Press Q to Quit)", frame)
            except cv2.error:
                pass

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()
    speech_queue.put(None)  # stop speech thread

if __name__ == "__main__":
    main()

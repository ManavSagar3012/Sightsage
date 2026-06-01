import cv2
import pyttsx3
import numpy as np
from ultralytics import YOLO
import threading
import time
import csv
import argparse

# ---------------- CONFIGURATION ----------------
CAMERA_FOCAL_LENGTH = 800  # in pixels
HUMAN_HEIGHT = 1.7          # meters
FRAME_SKIP = 5              # process every N-th frame
VERBOSITY = "standard"      # minimal, standard, detailed
ENABLE_HAPTIC = False       # simulate haptic feedback

# ---------------- LOAD YOLOv11 MODEL ----------------
YOLO_MODEL = YOLO("yolo11n.pt")

# ---------------- OFFLINE TEXT-TO-SPEECH ----------------
engine = pyttsx3.init()
engine.setProperty("rate", 170)  # speech rate

def speak_async(text):
    """Speak text asynchronously."""
    def _speak():
        engine.say(text)
        engine.runAndWait()
    threading.Thread(target=_speak, daemon=True).start()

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
        if dist < 1:
            msg = f"{label} {direction}! Stop"
        elif dist < 3:
            msg = f"{label} {direction}. Slow"
        else:
            msg = f"{label} {direction}."

        if verbosity == "minimal":
            msg = f"{label} {direction}"
        elif verbosity == "detailed":
            msg += " Please proceed carefully."

        messages.append(msg)

    return " ".join(messages[:3])  # max 3 messages

# ---------------- HAPTIC SIMULATION ----------------
def haptic_feedback(detections):
    for label, dist, direction in detections:
        if dist < 1:
            print(f"Haptic Alert: {label} {direction}!")  # replace with motor control

# ---------------- MAIN FUNCTION ----------------
def main(input_source="webcam"):
    if input_source == "webcam":
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Error: Camera not detected.")
            return
    else:
        frame = cv2.imread(input_source)
        if frame is None:
            print("Error: Image not found.")
            return

    last_message = ""
    frame_count = 0
    start_time_total = time.time()
    
    with open("navigation_log.csv", "w", newline="") as logfile:
        csv_writer = csv.writer(logfile)
        csv_writer.writerow(["Timestamp", "Frame", "Detections", "Message", "Latency_ms", "FPS"])

        while True:
            if input_source == "webcam":
                ret, frame = cap.read()
                if not ret:
                    break
            # Single image will loop once
            frame_count += 1
            if frame_count % FRAME_SKIP != 0:
                if input_source != "webcam":
                    break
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
            fps = round(1 / (time.time() - start_time_total + 1e-6), 2)
            csv_writer.writerow([time.time(), frame_count, detections, message, latency, fps])

            if input_source == "webcam":
                cv2.imshow("Navigation Assistant (Press Q to Quit)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            else:
                break

    if input_source == "webcam":
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", help="Path to input image")
    args = parser.parse_args()
    
    if args.image:
        main(input_source=args.image)
    else:
        main()

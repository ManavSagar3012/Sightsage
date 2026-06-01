import cv2
import pyttsx3
import numpy as np
from ultralytics import YOLO
import threading
import time
import csv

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

def speak_async(text):
    """Speak text asynchronously."""
    def _speak():
        engine.say(text)
        engine.runAndWait()
    threading.Thread(target=_speak, daemon=True).start()

# ---------------- OBJECT DETECTION ----------------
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
def generate_guidance(detections):
    if not detections:
        return "Clear."

    messages = []
    detections.sort(key=lambda x: x[1])  # closest first

    for label, dist, direction in detections[:2]:  # only 2 closest objects
        if dist < 1:
            messages.append(f"{label} {direction}! Stop")
        elif dist < 3:
            messages.append(f"{label} {direction}. Slow")
        else:
            messages.append(f"{label} {direction}.")  # minimal

    return " ".join(messages)


# ---------------- GUIDANCE GENERATION ----------------
def generate_guidance(detections, verbosity="standard"):
    if not detections:
        return "Clear. Move forward."

    messages = []
    detections.sort(key=lambda x: x[1])  # closest first

    for label, dist, direction in detections:
        dist = round(dist, 2)
        if dist < 0.8:
            msg = f"{label} {dist} meters to your {direction}. Stop!"
        elif dist < 3.0:
            msg = f"{label} {dist} meters to your {direction}. Slow down."
        else:
            msg = f"{label} {dist} meters ahead to your {direction}."

        if verbosity == "minimal":
            msg = f"{label} {direction}"
        elif verbosity == "detailed":
            msg = msg + " Please proceed carefully."

        messages.append(msg)

    return " ".join(messages[:3])  # max 3 messages

# ---------------- HAPTIC SIMULATION ----------------
def haptic_feedback(detections):
    """Simulate vibration for nearby obstacles."""
    for label, dist, direction in detections:
        if dist < 1.0:
            print(f"Haptic Alert: {label} {direction}!")  # replace with motor control in real device

# ---------------- MAIN LOOP ----------------
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Camera not detected.")
        return

    last_message = ""
    frame_count = 0

    # Open CSV log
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

            # Haptic feedback
            if ENABLE_HAPTIC:
                haptic_feedback(detections)

            # Speak guidance if changed
            if message != last_message:
                print("Guidance:", message)
                speak_async(message)
                last_message = message

            # Compute latency
            latency = round((time.time() - start_time) * 1000, 2)

            # Log data
            csv_writer.writerow([time.time(), frame_count, detections, message, latency])

            # Display camera feed
            cv2.imshow("Navigation Assistant (Press Q to Quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

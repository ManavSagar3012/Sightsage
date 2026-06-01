import cv2
import pyttsx3
from ultralytics import YOLO

# ---------------- SETUP ----------------
YOLO_MODEL = YOLO("yolov8n.pt")
engine = pyttsx3.init()
engine.setProperty("rate", 170)  # faster speech

# ---------------- ASYNC SPEECH ----------------
def speak_async(text):
    import threading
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
            
            bbox_h = max(1.0, y2 - y1)
            dist = int(max(0.3, (1.0 - (bbox_h / h)) * 5))  # crude int distance

            # Determine direction
            cx = (x1 + x2) / 2
            if cx < w / 3:
                direction = "left"
            elif cx > 2 * w / 3:
                direction = "right"
            else:
                direction = "center"

            detections.append((label, dist, direction))
    return detections

# ---------------- GUIDANCE ----------------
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
            messages.append(f"{label} {direction}.")
    return " ".join(messages)

# ---------------- MAIN ----------------
def main():
    image_path = r"C:\Users\HP\OneDrive\Pictures\Screenshots\Screenshot 2025-09-21 120153.png"
    frame = cv2.imread(image_path)
    if frame is None:
        print("Error: Image not found.")
        return

    detections = detect_objects(frame)
    guidance = generate_guidance(detections)
    print("Guidance:", guidance)
    speak_async(guidance)

    # Optional: draw bounding boxes
    for label, dist, direction in detections:
        cv2.putText(frame, f"{label} {dist}m {direction}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

    cv2.imshow("Image Detection", frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

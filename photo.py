# app.py
import os
import io
import time
import base64
import torch
import numpy as np
from PIL import Image
import cv2
import streamlit as st
from gtts import gTTS
from ultralytics import YOLO
from segment_anything import sam_model_registry, SamPredictor
from transformers import CLIPProcessor, CLIPModel, BlipProcessor, BlipForConditionalGeneration
import pytesseract
import google.generativeai as genai
import urllib.request

# ------------------ CONFIGURATION ------------------
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
device = "cuda" if torch.cuda.is_available() else "cpu"

# GEMINI API key
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "AIzaSyCza6dAJf2sSG5p5me1hdOyC95j2xreWxM")
genai.configure(api_key=GEMINI_API_KEY)
gemini_model = genai.GenerativeModel("gemini-2.0-flash")

# YOLO model
YOLO_MODEL = YOLO("yolov10n.pt")

# ------------------ SAM MODEL ------------------
SAM_PATH = r"C:\models\sam_vit_h_4b8939.pth"
if not os.path.exists(SAM_PATH):
    os.makedirs(os.path.dirname(SAM_PATH), exist_ok=True)
    st.warning("Downloading SAM checkpoint (~67MB)... Please wait.")
    urllib.request.urlretrieve(
        "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth",
        SAM_PATH
    )
    st.success("✅ SAM checkpoint downloaded successfully.")

sam = sam_model_registry["vit_h"](checkpoint=SAM_PATH).to(device)
predictor = SamPredictor(sam)

# CLIP
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# BLIP
blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
blip_model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base"
).to(device)

# ------------------ FUNCTIONS ------------------
def detect_objects_with_distance(image):
    """YOLO detection + approximate distance estimation."""
    img = np.array(image)
    results = YOLO_MODEL(img)
    detections = []
    img_h, img_w = img.shape[:2]

    for box in results[0].boxes:
        xyxy = box.xyxy[0].cpu().numpy()
        x1, y1, x2, y2 = map(float, xyxy)
        conf = float(box.conf[0])
        clsid = int(box.cls[0])
        label = results[0].names[clsid]

        bbox_h = max(1.0, (y2 - y1))
        rel = bbox_h / img_h
        # crude mapping from relative size to distance (m)
        approx_dist_m = round(max(0.2, (1.0 - rel) * 5.0), 2)

        detections.append({
            "label": label,
            "conf": conf,
            "bbox": (x1, y1, x2, y2),
            "dist_m": approx_dist_m
        })

    return detections

def extract_text(image):
    gray = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
    return pytesseract.image_to_string(gray).strip()

def segment_image(image):
    img = np.array(image)
    predictor.set_image(img)
    masks, _, _ = predictor.predict(point_coords=None, point_labels=None, box=None, multimask_output=True)
    return len(masks)

def generate_clip_probs(image):
    inputs = clip_processor(text=["a photo of"], images=image, return_tensors="pt", padding=True)
    outputs = clip_model(**inputs)
    return outputs.logits_per_image.softmax(dim=1).tolist()

def generate_blip_caption(image):
    inputs = blip_processor(images=image, return_tensors="pt").to(device)
    output = blip_model.generate(**inputs)
    return blip_processor.decode(output[0], skip_special_tokens=True).strip()

def speak_text(text):
    tts = gTTS(text)
    buf = io.BytesIO()
    tts.write_to_fp(buf)
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode()
    return f'<audio controls src="data:audio/mp3;base64,{b64}"></audio>'

def build_context(image, detections):
    text = extract_text(image)
    segments = segment_image(image)
    clip_probs = generate_clip_probs(image)
    blip_caption = generate_blip_caption(image)

    context = ""
    if detections:
        context += "Detected Objects with distance: "
        context += ", ".join([f"{d['label']} ({d['dist_m']} m)" for d in detections]) + ". "
    else:
        context += "No objects detected. "

    context += f"Extracted Text: {text}. " if text else "No text extracted. "
    context += f"Number of segments: {segments}. "
    context += f"CLIP Probabilities: {clip_probs}. "
    context += f"BLIP Caption: {blip_caption}. "
    return context

def ask_gemini(query, context, image):
    system_prompt = """
    You are a visual reasoning assistant.
    You are provided an image and detailed pre-analyzed context (object detection, OCR, segmentation, etc.).
    PRIORITIZE the given context over your own interpretation of the image. Only use the image if needed.
    Respond accurately, clearly, and concisely.
    """
    response = gemini_model.generate_content([
        system_prompt,
        f"Image Context: {context}",
        f"User Query: {query}",
        image
    ])
    return response.text.strip() if response else "No response."

def navigation_guidance(detections):
    """Simple rule-based navigation guidance."""
    if not detections:
        return "No obstacles detected. You can move freely."

    nearest = min([d['dist_m'] for d in detections])
    if nearest < 0.8:
        return "Stop, obstacle very close."
    elif nearest < 1.8:
        return "Turn left."
    elif nearest < 3.0:
        return "Slow down and proceed."
    else:
        return "Go straight."

# ------------------ STREAMLIT APP ------------------
st.title("🧠 Visual Scene Assistant with Navigation Guidance")
uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    with st.spinner("Analyzing Image..."):
        detections = detect_objects_with_distance(image)
        context = build_context(image, detections)
        nav_cmd = navigation_guidance(detections)

    st.subheader("🧾 Generated Context")
    st.text(context)

    if detections:
        st.subheader("📏 Object Distances")
        for d in detections:
            st.write(f"- {d['label']} at {d['dist_m']} m (conf {d['conf']:.2f})")

    st.subheader("🧭 Navigation Command")
    st.success(nav_cmd)
    st.markdown(speak_text(nav_cmd), unsafe_allow_html=True)

    user_query = st.text_input("Ask a question about the image:")
    if user_query:
        with st.spinner("Thinking..."):
            response = ask_gemini(user_query, context, image)
        st.success("Response:")
        st.write(response)
        st.markdown(speak_text(response), unsafe_allow_html=True)

# ------------------ END OF APP ------------------

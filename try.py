import torch
import cv2
import numpy as np
from transformers import DPTFeatureExtractor, DPTForDepthEstimation

# Load depth model
extractor = DPTFeatureExtractor.from_pretrained("Intel/dpt-hybrid-midas")
model = DPTForDepthEstimation.from_pretrained("Intel/dpt-hybrid-midas")

# Load image and detection
image = cv2.imread("image.jpg")
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Get depth map
inputs = extractor(images=image_rgb, return_tensors="pt")
with torch.no_grad():
    outputs = model(**inputs)
    depth = outputs.predicted_depth.squeeze().cpu().numpy()

# Suppose YOLO detection bbox = (x1, y1, x2, y2)
bbox = (100, 150, 300, 400)
x1, y1, x2, y2 = bbox
object_depth = np.mean(depth[y1:y2, x1:x2])

print(f"Estimated relative distance: {object_depth:.2f} (depth units)")

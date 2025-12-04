import streamlit as st
import cv2
import numpy as np
import base64
from ultralytics import YOLO

# Load the YOLO model
model = YOLO('best.pt')

def process_image(image_bytes):
    # Convert uploaded image bytes to a format usable by YOLO
    image_array = np.frombuffer(image_bytes, np.uint8)
    image_bgr = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    if image_bgr is None:
        return "Invalid image", None

    # Run YOLO segmentation
    results = model(image_bgr)

    # Extract predicted disease name
    if results[0].boxes.cls.shape[0] > 0:
        disease_name = results[0].names[int(results[0].boxes.cls[0])]
    else:
        disease_name = "No disease detected"

    # Convert YOLO output to RGB for proper display
    labeled_image_rgb = cv2.cvtColor(results[0].plot(), cv2.COLOR_BGR2RGB)

    return disease_name, labeled_image_rgb

# Streamlit interface
st.title("YOLO Disease Detection App")

# File uploader for the user to upload an image
uploaded_file = st.file_uploader("Upload a test image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Read image bytes
    image_bytes = uploaded_file.read()

    # Display the uploaded image
    st.image(image_bytes, caption="Uploaded Image", use_container_width=True)

    # Process the image using YOLO
    st.write("Processing the image...")
    disease_name, labeled_image = process_image(image_bytes)

    # Display the detected disease name and labeled image
    st.write(f"**Detected Disease:** {disease_name}")
    if labeled_image is not None:
        st.image(labeled_image, caption="Labeled Image with Predictions", use_container_width=True)
    else:
        st.write("Could not process the image.")
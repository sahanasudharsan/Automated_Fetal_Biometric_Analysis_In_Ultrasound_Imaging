from flask import Flask, request, jsonify
import cv2
import numpy as np
import base64
from ultralytics import YOLO
import io

app = Flask(__name__)
model = YOLO('best.pt')

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400
    
    file = request.files['image']
    file.seek(0)  # Ensure pointer is at start
    
    # Convert image to a format usable by YOLO
    image_array = np.frombuffer(file.read(), np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    
    if image is None:
        return jsonify({'error': 'Invalid image format'}), 400

    # Run YOLO segmentation
    results = model(image)
    
    # Extract predicted disease name
    if results[0].boxes.cls.shape[0] > 0:
        disease_name = results[0].names[int(results[0].boxes.cls[0])]
    else:
        disease_name = "Unknown"

    # Convert labeled image to Base64
    labeled_img = results[0].plot()
    _, buffer = cv2.imencode('.jpg', labeled_img)
    image_base64 = base64.b64encode(buffer).decode('utf-8')

    return jsonify({'disease_name': disease_name, 'labeled_image': image_base64})

if __name__ == '__main__':
    app.run(debug=True)
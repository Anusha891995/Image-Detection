import os
import base64
import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify
from ultralytics import YOLO
from PIL import Image
import io

app = Flask(__name__)

# Load YOLOv8 Model (Automatically downloads on first run)
# 'yolov8n.pt' is the Nano version: Fast and very accurate for Person/Dog/Cat
model = YOLO('yolov8n.pt') 

def process_prediction(img_bytes):
    # Convert bytes to OpenCV format
    nparr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    # Run YOLO inference
    results = model(img)[0]
    
    detections = []
    for box in results.boxes:
        # Get class ID and Name
        class_id = int(box.cls[0])
        label = results.names[class_id]
        conf = float(box.conf[0])
        
        # Only include high-confidence detections (> 40%)
        if conf > 0.4:
            detections.append({
                "label": label,
                "confidence": round(conf, 2)
            })
            
    return detections

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    if not data or 'image' not in data:
        return jsonify({"error": "No image"}), 400
    
    # Decode image
    encoded = data['image'].split(",", 1)[1]
    img_bytes = base64.b64decode(encoded)
    
    detections = process_prediction(img_bytes)
    
    # If nothing is found
    if not detections:
        return jsonify([{"label": "Nothing detected", "confidence": 0}])
        
    return jsonify(detections)

if __name__ == '__main__':
    app.run(debug=True, port=5000)